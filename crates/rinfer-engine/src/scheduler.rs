use crate::distributed::ModelExecutor;
use crate::guided::GuidedState;
use crate::sampler::{SamplerState, SamplingParams, StopStringMatcher, TokenLogprob};
use rinfer_core::Result;
use rinfer_kv::KvCacheManager;
use rinfer_models::ForwardBatch;
use std::collections::VecDeque;
use std::sync::Arc;
use tokio::sync::mpsc;

#[derive(Debug, Clone)]
pub struct StreamDelta {
    pub text: String,
    pub token_id: Option<u32>,
    pub finish_reason: Option<String>,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub ttft_ms: Option<f64>,
    pub logprob: Option<TokenLogprob>,
}

/// Optional multimodal prefill data (for VLM prompts).
#[derive(Debug, Clone)]
pub struct MultimodalData {
    /// Merged `[prompt_len, hidden_size]` embeddings replacing `<image>` placeholders.
    pub prompt_embeds_f32: Vec<f32>,
    /// Optional 3D M-RoPE positions `[3 * prompt_len]`.
    pub positions_3d: Option<Vec<i32>>,
    /// Per-block multimodal content hashes for APC.
    pub block_mm_hashes: Vec<Option<u128>>,
}

pub struct ActiveSequence {
    pub seq_id: u64,
    pub prompt_tokens: Vec<u32>,
    pub generated_tokens: Vec<u32>,
    pub num_computed_tokens: usize,
    pub multimodal: Option<Arc<MultimodalData>>,
    pub params: SamplingParams,
    pub sampler: SamplerState,
    pub stop_matcher: StopStringMatcher,
    pub guided: Option<GuidedState>,
    pub pending_forced_tokens: Vec<u32>,
    pub lora_id: Option<u32>,
    pub tx: mpsc::UnboundedSender<StreamDelta>,
    pub admitted_at: std::time::Instant,
    pub first_token_at: Option<std::time::Instant>,
}

impl ActiveSequence {
    #[inline]
    pub fn total_len(&self) -> usize {
        self.prompt_tokens.len() + self.generated_tokens.len()
    }

    #[inline]
    pub fn is_prefilling(&self) -> bool {
        self.num_computed_tokens < self.prompt_tokens.len()
    }
}

pub struct StepSchedule {
    pub batch: ForwardBatch,
    /// Ordered list of `(seq_id, is_prefill_final)` matching `batch.last_token_indices`.
    pub output_seq_ids: Vec<u64>,
    /// Number of prompt tokens advanced for each prefill seq `(seq_id, new_num_computed)`.
    pub prefill_progress: Vec<(u64, usize)>,
    /// Literal jump-forward tokens `(seq_id, forced_tokens)` popped & processed in KV this step.
    pub forced_emitted: Vec<(u64, Vec<u32>)>,
}

/// Iteration-level Continuous Batching + Chunked Prefill Scheduler.
pub struct ContinuousScheduler {
    pub max_num_seqs: usize,
    pub max_num_batched_tokens: usize,
    pub kv_mgr: KvCacheManager,
    pub waiting: VecDeque<ActiveSequence>,
    pub running: Vec<ActiveSequence>,
    pub swapped: VecDeque<ActiveSequence>,
}

impl ContinuousScheduler {
    pub fn new(
        max_num_seqs: usize,
        max_num_batched_tokens: usize,
        num_kv_blocks: usize,
        block_size: usize,
        enable_prefix_cache: bool,
    ) -> Self {
        Self {
            max_num_seqs,
            max_num_batched_tokens,
            kv_mgr: KvCacheManager::new(num_kv_blocks, block_size, enable_prefix_cache),
            waiting: VecDeque::new(),
            running: Vec::new(),
            swapped: VecDeque::new(),
        }
    }

    pub fn enqueue(&mut self, seq: ActiveSequence) {
        self.waiting.push_back(seq);
    }

    pub fn is_idle(&self) -> bool {
        self.waiting.is_empty() && self.running.is_empty() && self.swapped.is_empty()
    }

    /// Schedules the next ragged forward batch:
    /// 1. Try swapping in preempted sequences if KV blocks allow.
    /// 2. Schedule decode slots for running decode sequences (preempting newest if blocks exhausted).
    /// 3. Fill remaining token budget from running chunked-prefill & waiting sequences (with APC hits).
    pub fn schedule_step(&mut self, executor: &mut dyn ModelExecutor) -> Result<Option<StepSchedule>> {
        self.schedule_step_inner(executor, true)
    }

    fn schedule_step_inner(
        &mut self,
        executor: &mut dyn ModelExecutor,
        allow_swap_in: bool,
    ) -> Result<Option<StepSchedule>> {
        // 1. Restore swapped sequences if blocks are free (skip if we already preempted this step)
        if allow_swap_in {
            while let Some(sw) = self.swapped.front() {
                if self.running.len() >= self.max_num_seqs {
                    break;
                }
                let seq_id = sw.seq_id;
                if let Some(new_blocks) = self.kv_mgr.begin_swap_in_meta(seq_id)? {
                    executor.swap_in_seq(seq_id, &new_blocks)?;
                    let restored = self.swapped.pop_front().unwrap();
                    self.running.push(restored);
                } else {
                    break;
                }
            }
        }

        // 2. Admit waiting sequences sorted by highest priority (FIFO on ties)
        while allow_swap_in && self.running.len() < self.max_num_seqs {
            if self.waiting.is_empty() {
                break;
            }
            let best_idx = self
                .waiting
                .iter()
                .enumerate()
                .max_by(|(ia, a), (ib, b)| {
                    a.params.priority.cmp(&b.params.priority).then_with(|| ib.cmp(ia))
                })
                .map(|(i, _)| i)
                .unwrap();
            let next_len = self.waiting[best_idx].prompt_tokens.len();
            if !self.kv_mgr.can_allocate(next_len) {
                break;
            }
            let mut seq = self.waiting.remove(best_idx).unwrap();
            if seq.lora_id.is_none() {
                if let Some(ref lname) = seq.params.lora_name {
                    seq.lora_id = executor.resolve_lora_id(lname);
                }
            }
            let lora_salted_hashes: Option<Vec<Option<u128>>> = if let Some(ref lname) = seq.params.lora_name {
                // FNV-1a 128-bit salt so each LoRA adapter gets an isolated APC namespace
                let mut h: u128 = 0x6c62272e07bb0142_62b821756295c58d;
                for &b in lname.as_bytes() {
                    h ^= b as u128;
                    h = h.wrapping_mul(0x0000000001000000_000000000000013b);
                }
                let nblks = seq.prompt_tokens.len().div_ceil(self.kv_mgr.block_size).max(1);
                let mut v = vec![Some(h); nblks];
                if let Some(mm) = &seq.multimodal {
                    for (i, &mh) in mm.block_mm_hashes.iter().enumerate() {
                        if i < v.len() {
                            v[i] = Some(mh.map_or(h, |x| x ^ h.rotate_left(13)));
                        }
                    }
                }
                Some(v)
            } else {
                None
            };
            let mm_h = if let Some(ref v) = lora_salted_hashes {
                Some(v.as_slice())
            } else {
                seq.multimodal
                    .as_ref()
                    .map(|m| m.block_mm_hashes.as_slice())
            };
            let cached_prefix = executor.allocate_kv_seq(
                &mut self.kv_mgr,
                seq.seq_id,
                &seq.prompt_tokens,
                mm_h,
            )?;
            seq.num_computed_tokens = cached_prefix;
            self.running.push(seq);
        }

        if self.running.is_empty() {
            return Ok(None);
        }

        // Partition running into decode sequences and prefill sequences
        let mut token_budget = self.max_num_batched_tokens;
        let mut decode_indices = Vec::new();
        let mut prefill_indices = Vec::new();
        for (i, seq) in self.running.iter().enumerate() {
            if seq.is_prefilling() {
                prefill_indices.push(i);
            } else {
                decode_indices.push(i);
            }
        }

        // Reserve decode slots first (or multi-token forced jump-forward chunks); preempt if OOM
        let mut cow_copies = Vec::new();
        let mut scheduled_decodes = Vec::new();
        let mut scheduled_forced: Vec<(usize, usize, Vec<u32>, Vec<i32>, bool)> = Vec::new();
        for &idx in &decode_indices {
            if token_budget == 0 {
                break;
            }
            let seq_id = self.running[idx].seq_id;
            if !self.running[idx].pending_forced_tokens.is_empty() {
                if token_budget < 2 {
                    break;
                }
                let take_k = self.running[idx]
                    .pending_forced_tokens
                    .len()
                    .min(token_budget - 1);
                let total_slots_needed = 1 + take_k;
                let mut oom = false;
                for _ in 0..total_slots_needed {
                    if !self.kv_mgr.can_append_slot(seq_id) {
                        oom = true;
                        break;
                    }
                    // Check sequentially after reserving won't work without checking total free blocks:
                    break;
                }
                let need_blks = {
                    let st = self.kv_mgr.get_sequence(seq_id).unwrap();
                    let bs = self.kv_mgr.block_size.max(1);
                    let cur_cap = st.block_table.len() * bs;
                    let after = st.context_len + total_slots_needed;
                    after.saturating_sub(cur_cap).div_ceil(bs)
                };
                if oom || self.kv_mgr.stats().available_blocks < need_blks {
                    if let Some(victim_pos) = (0..self.running.len()).rev().find(|&p| p != idx) {
                        let victim = self.running.remove(victim_pos);
                        let evicted_blocks = self.kv_mgr.begin_swap_out_meta(victim.seq_id)?;
                        executor.swap_out_seq(victim.seq_id, &evicted_blocks)?;
                        self.swapped.push_back(victim);
                        return self.schedule_step_inner(executor, false);
                    } else {
                        break;
                    }
                }
                let forced: Vec<u32> = self.running[idx]
                    .pending_forced_tokens
                    .drain(..take_k)
                    .collect();
                let is_final = self.running[idx].pending_forced_tokens.is_empty();
                let start_pos = self.running[idx].total_len() - 1;
                let mut all_toks: Vec<u32> = self.running[idx]
                    .prompt_tokens
                    .iter()
                    .chain(&self.running[idx].generated_tokens)
                    .copied()
                    .collect();
                let mut slots = Vec::with_capacity(total_slots_needed);
                let (sl0, cow0) = self.kv_mgr.append_slot(seq_id, Some(&all_toks))?;
                if let Some(pair) = cow0 {
                    cow_copies.push(pair);
                }
                slots.push(sl0);
                for &ft in &forced {
                    all_toks.push(ft);
                    let (sl, cow) = self.kv_mgr.append_slot(seq_id, Some(&all_toks))?;
                    if let Some(pair) = cow {
                        cow_copies.push(pair);
                    }
                    slots.push(sl);
                }
                scheduled_forced.push((idx, start_pos, forced, slots, is_final));
                token_budget -= total_slots_needed;
                continue;
            }
            while !self.kv_mgr.can_append_slot(seq_id) {
                // Preempt another running sequence (prefer latest in running list != idx)
                if let Some(victim_pos) = (0..self.running.len()).rev().find(|&p| p != idx) {
                    let victim = self.running.remove(victim_pos);
                    let evicted_blocks = self.kv_mgr.begin_swap_out_meta(victim.seq_id)?;
                    executor.swap_out_seq(victim.seq_id, &evicted_blocks)?;
                    self.swapped.push_back(victim);
                    // Indices shifted; restart scheduling without re-admitting swapped/waiting seqs
                    return self.schedule_step_inner(executor, false);
                } else {
                    // Only 1 running sequence and KV blocks are genuinely exhausted: finish it cleanly.
                    let victim = self.running.remove(idx);
                    let _ = victim.tx.send(StreamDelta {
                        text: String::new(),
                        token_id: None,
                        finish_reason: Some("length".into()),
                        prompt_tokens: victim.prompt_tokens.len(),
                        completion_tokens: victim.generated_tokens.len(),
                        ttft_ms: None,
                        logprob: None,
                    });
                    self.kv_mgr.free_sequence(victim.seq_id);
                    executor.free_seq_state(victim.seq_id);
                    return self.schedule_step_inner(executor, false);
                }
            }
            let all_toks: Vec<u32> = self.running[idx]
                .prompt_tokens
                .iter()
                .chain(&self.running[idx].generated_tokens)
                .copied()
                .collect();
            let (slot, cow) = self.kv_mgr.append_slot(seq_id, Some(&all_toks))?;
            if let Some(pair) = cow {
                cow_copies.push(pair);
            }
            scheduled_decodes.push((idx, slot));
            token_budget -= 1;
        }

        // Schedule prefill chunks from remaining token budget
        let mut scheduled_prefills = Vec::new();
        for &idx in &prefill_indices {
            if token_budget == 0 {
                break;
            }
            let seq = &self.running[idx];
            let remaining = seq.prompt_tokens.len() - seq.num_computed_tokens;
            let chunk = remaining.min(token_budget);
            if chunk == 0 {
                continue;
            }
            scheduled_prefills.push((idx, seq.num_computed_tokens, chunk));
            token_budget -= chunk;
        }

        if scheduled_prefills.is_empty() && scheduled_decodes.is_empty() && scheduled_forced.is_empty() {
            return Ok(None);
        }

        // Pack Prefill & forced multi-token chunks first, then single-token Decode tokens
        let mut input_ids = Vec::new();
        let mut positions = Vec::new();
        let mut slot_mapping = Vec::new();
        let mut any_embeds = false;
        let mut any_3d_pos = false;
        let mut any_lora = false;
        for &(idx, _, _, _, _) in &scheduled_forced {
            if self.running[idx].lora_id.is_some() {
                any_lora = true;
            }
        }
        for &(idx, _, _) in &scheduled_prefills {
            if self.running[idx].lora_id.is_some() {
                any_lora = true;
            }
            if let Some(mm) = &self.running[idx].multimodal {
                any_embeds = true;
                if mm.positions_3d.is_some() {
                    any_3d_pos = true;
                }
            }
        }
        for &(idx, _) in &scheduled_decodes {
            if self.running[idx].lora_id.is_some() {
                any_lora = true;
            }
        }
        let mut lora_ids_vec: Option<Vec<Option<u32>>> = if any_lora { Some(Vec::new()) } else { None };
        let mut embeds_f32 = if any_embeds { Some(Vec::new()) } else { None };
        let mut pos_3d_t = Vec::new();
        let mut pos_3d_h = Vec::new();
        let mut pos_3d_w = Vec::new();

        let mut prefill_seq_ids = Vec::new();
        let mut prefill_query_start_loc = vec![0i32];
        let mut prefill_seq_lens = Vec::new();
        let mut prefill_max_blocks = 0usize;
        let mut prefill_bt_rows: Vec<Vec<i32>> = Vec::new();
        let mut last_token_indices = Vec::new();
        let mut output_seq_ids = Vec::new();
        let mut prefill_progress = Vec::new();

        let mut num_prefill_tokens = 0usize;
        for &(idx, start_pos, chunk) in &scheduled_prefills {
            let seq = &self.running[idx];
            prefill_seq_ids.push(seq.seq_id);
            let end_pos = start_pos + chunk;
            for p in start_pos..end_pos {
                let tid = seq.prompt_tokens[p];
                input_ids.push(tid);
                positions.push(p as i32);
                slot_mapping.push(self.kv_mgr.physical_slot(seq.seq_id, p)?);
                if let Some(ref mut lv) = lora_ids_vec {
                    lv.push(seq.lora_id);
                }
                if let Some(ref mut emb_vec) = embeds_f32 {
                    if let Some(mm) = &seq.multimodal {
                        let h = mm.prompt_embeds_f32.len() / seq.prompt_tokens.len();
                        emb_vec.extend_from_slice(&mm.prompt_embeds_f32[p * h..(p + 1) * h]);
                    }
                }
                if any_3d_pos {
                    if let Some(p3d) = seq.multimodal.as_ref().and_then(|m| m.positions_3d.as_ref()) {
                        let plen = seq.prompt_tokens.len();
                        pos_3d_t.push(p3d[p]);
                        pos_3d_h.push(p3d[plen + p]);
                        pos_3d_w.push(p3d[2 * plen + p]);
                    } else {
                        pos_3d_t.push(p as i32);
                        pos_3d_h.push(p as i32);
                        pos_3d_w.push(p as i32);
                    }
                }
            }
            num_prefill_tokens += chunk;
            prefill_query_start_loc.push(num_prefill_tokens as i32);
            prefill_seq_lens.push(end_pos as i32);

            let bt = &self.kv_mgr.get_sequence(seq.seq_id).unwrap().block_table;
            let row: Vec<i32> = bt.iter().map(|&b| b as i32).collect();
            prefill_max_blocks = prefill_max_blocks.max(row.len());
            prefill_bt_rows.push(row);

            prefill_progress.push((seq.seq_id, end_pos));
            if end_pos == seq.prompt_tokens.len() {
                last_token_indices.push(num_prefill_tokens - 1);
                output_seq_ids.push(seq.seq_id);
            }
        }

        let mut forced_emitted = Vec::with_capacity(scheduled_forced.len());
        for (idx, start_pos, forced, slots, is_final) in scheduled_forced {
            let seq = &self.running[idx];
            prefill_seq_ids.push(seq.seq_id);
            let last_tok = *seq
                .generated_tokens
                .last()
                .unwrap_or_else(|| seq.prompt_tokens.last().unwrap());
            let total_c = slots.len();
            for ci in 0..total_c {
                let tid = if ci == 0 { last_tok } else { forced[ci - 1] };
                let p = start_pos + ci;
                input_ids.push(tid);
                positions.push(p as i32);
                slot_mapping.push(slots[ci]);
                if let Some(ref mut lv) = lora_ids_vec {
                    lv.push(seq.lora_id);
                }
                if any_3d_pos {
                    pos_3d_t.push(p as i32);
                    pos_3d_h.push(p as i32);
                    pos_3d_w.push(p as i32);
                }
            }
            num_prefill_tokens += total_c;
            prefill_query_start_loc.push(num_prefill_tokens as i32);
            prefill_seq_lens.push((start_pos + total_c) as i32);

            let bt = &self.kv_mgr.get_sequence(seq.seq_id).unwrap().block_table;
            let row: Vec<i32> = bt.iter().map(|&b| b as i32).collect();
            prefill_max_blocks = prefill_max_blocks.max(row.len());
            prefill_bt_rows.push(row);

            if is_final {
                last_token_indices.push(num_prefill_tokens - 1);
                output_seq_ids.push(seq.seq_id);
            }
            forced_emitted.push((seq.seq_id, forced));
        }

        let mut prefill_block_tables = Vec::with_capacity(prefill_bt_rows.len() * prefill_max_blocks);
        for mut row in prefill_bt_rows {
            row.resize(prefill_max_blocks, 0);
            prefill_block_tables.extend_from_slice(&row);
        }

        // Pack Decode tokens
        let mut decode_seq_ids = Vec::new();
        let mut decode_context_lens = Vec::new();
        let mut decode_max_blocks = 0usize;
        let mut decode_bt_rows = Vec::new();
        for &(idx, slot) in &scheduled_decodes {
            let seq = &self.running[idx];
            decode_seq_ids.push(seq.seq_id);
            let pos = seq.total_len() - 1;
            let last_tok = *seq
                .generated_tokens
                .last()
                .unwrap_or_else(|| seq.prompt_tokens.last().unwrap());
            let cur_tok_idx = input_ids.len();
            input_ids.push(last_tok);
            positions.push(pos as i32);
            slot_mapping.push(slot);
            if let Some(ref mut lv) = lora_ids_vec {
                lv.push(seq.lora_id);
            }

            if any_3d_pos {
                let p = pos as i32;
                pos_3d_t.push(p);
                pos_3d_h.push(p);
                pos_3d_w.push(p);
            }

            let kv_st = self.kv_mgr.get_sequence(seq.seq_id).unwrap();
            decode_context_lens.push(kv_st.context_len as i32);
            let row: Vec<i32> = kv_st.block_table.iter().map(|&b| b as i32).collect();
            decode_max_blocks = decode_max_blocks.max(row.len());
            decode_bt_rows.push(row);

            last_token_indices.push(cur_tok_idx);
            output_seq_ids.push(seq.seq_id);
        }

        let decode_shared_prefix_len =
            compute_shared_prefix_len(&decode_bt_rows, &decode_context_lens, self.kv_mgr.block_size);

        let mut decode_block_tables = Vec::with_capacity(decode_bt_rows.len() * decode_max_blocks);
        for mut row in decode_bt_rows {
            row.resize(decode_max_blocks, 0);
            decode_block_tables.extend_from_slice(&row);
        }

        let total_tokens = input_ids.len();
        let positions_3d = if any_3d_pos {
            let mut combined = Vec::with_capacity(3 * total_tokens);
            combined.extend_from_slice(&pos_3d_t);
            combined.extend_from_slice(&pos_3d_h);
            combined.extend_from_slice(&pos_3d_w);
            Some(combined)
        } else {
            None
        };

        Ok(Some(StepSchedule {
            batch: ForwardBatch {
                total_tokens,
                input_ids,
                device_input_ids: None,
                input_embeds_f32: embeds_f32,
                positions,
                positions_3d,
                slot_mapping,
                num_prefill_tokens,
                prefill_seq_ids,
                prefill_query_start_loc,
                prefill_seq_lens,
                prefill_block_tables,
                prefill_max_blocks,
                num_decode_seqs: scheduled_decodes.len(),
                decode_seq_ids,
                decode_context_lens,
                decode_block_tables,
                decode_max_blocks,
                last_token_indices,
                cow_copies,
                lora_ids: lora_ids_vec,
                tree_attn_mask: None,
                tree_mask_words: 0,
                decode_shared_prefix_len,
            },
            output_seq_ids,
            prefill_progress,
            forced_emitted,
        }))
    }

    /// Optimistically schedules a 1-step overlapped pure-decode batch using `prev_out_ids`
    /// already residing on device from the in-flight step covering `prev_seq_ids`.
    pub fn schedule_overlap_decode_step(
        &mut self,
        prev_seq_ids: &[u64],
        prev_out_ids: rinfer_core::Tensor,
    ) -> Result<Option<StepSchedule>> {
        let n = self.running.len();
        if !self.waiting.is_empty()
            || !self.swapped.is_empty()
            || prev_seq_ids.is_empty()
            || n != prev_seq_ids.len()
            || self.max_num_batched_tokens < n
        {
            return Ok(None);
        }
        for (i, seq) in self.running.iter().enumerate() {
            if seq.seq_id != prev_seq_ids[i]
                || seq.is_prefilling()
                || !seq.pending_forced_tokens.is_empty()
                || seq.generated_tokens.len() + 1 >= seq.params.max_tokens
                || seq.guided.is_some()
                || !seq.params.is_gpu_sampleable()
                || (seq.params.repetition_penalty - 1.0).abs() >= 1e-6
                || seq.params.frequency_penalty != 0.0
                || seq.params.presence_penalty != 0.0
                || !self.kv_mgr.can_append_slot(seq.seq_id)
            {
                return Ok(None);
            }
        }

        let any_lora = self.running.iter().any(|s| s.lora_id.is_some());
        let any_3d_pos = self
            .running
            .iter()
            .any(|s| s.multimodal.as_ref().is_some_and(|m| m.positions_3d.is_some()));
        let mut lora_ids_vec: Option<Vec<Option<u32>>> = if any_lora {
            Some(Vec::with_capacity(n))
        } else {
            None
        };
        let mut pos_3d_flat: Option<Vec<i32>> = if any_3d_pos {
            Some(Vec::with_capacity(3 * n))
        } else {
            None
        };

        let mut positions = Vec::with_capacity(n);
        let mut slot_mapping = Vec::with_capacity(n);
        let mut cow_copies = Vec::new();
        let mut decode_seq_ids = Vec::with_capacity(n);
        let mut decode_context_lens = Vec::with_capacity(n);
        let mut decode_bt_rows = Vec::with_capacity(n);
        let mut decode_max_blocks = 0usize;

        for seq in &self.running {
            let sid = seq.seq_id;
            let (slot, cow) = self.kv_mgr.append_slot(sid, None)?;
            if let Some(pair) = cow {
                cow_copies.push(pair);
            }
            // Prior async step's token is not pushed to `generated_tokens` yet, so its
            // token position in the KV cache is `seq.total_len()`.
            let pos = seq.total_len() as i32;
            positions.push(pos);
            slot_mapping.push(slot);
            decode_seq_ids.push(sid);
            if let Some(ref mut lv) = lora_ids_vec {
                lv.push(seq.lora_id);
            }
            if let Some(ref mut p3d) = pos_3d_flat {
                p3d.push(pos);
            }
            let kv_st = self.kv_mgr.get_sequence(sid).unwrap();
            decode_context_lens.push(kv_st.context_len as i32);
            let row: Vec<i32> = kv_st.block_table.iter().map(|&b| b as i32).collect();
            decode_max_blocks = decode_max_blocks.max(row.len());
            decode_bt_rows.push(row);
        }

        let positions_3d = pos_3d_flat.map(|one_axis| {
            let mut combined = Vec::with_capacity(3 * n);
            combined.extend_from_slice(&one_axis);
            combined.extend_from_slice(&one_axis);
            combined.extend_from_slice(&one_axis);
            combined
        });

        let decode_shared_prefix_len =
            compute_shared_prefix_len(&decode_bt_rows, &decode_context_lens, self.kv_mgr.block_size);

        let mut decode_block_tables = Vec::with_capacity(n * decode_max_blocks);
        for mut row in decode_bt_rows {
            row.resize(decode_max_blocks, 0);
            decode_block_tables.extend_from_slice(&row);
        }

        Ok(Some(StepSchedule {
            batch: ForwardBatch {
                total_tokens: n,
                input_ids: vec![0u32; n],
                device_input_ids: Some(prev_out_ids),
                input_embeds_f32: None,
                positions,
                positions_3d,
                slot_mapping,
                num_prefill_tokens: 0,
                prefill_seq_ids: Vec::new(),
                prefill_query_start_loc: vec![0],
                prefill_seq_lens: Vec::new(),
                prefill_block_tables: Vec::new(),
                prefill_max_blocks: 0,
                num_decode_seqs: n,
                decode_seq_ids: decode_seq_ids.clone(),
                decode_context_lens,
                decode_block_tables,
                decode_max_blocks,
                last_token_indices: (0..n).collect(),
                cow_copies,
                lora_ids: lora_ids_vec,
                tree_attn_mask: None,
                tree_mask_words: 0,
                decode_shared_prefix_len,
            },
            output_seq_ids: decode_seq_ids,
            prefill_progress: Vec::new(),
            forced_emitted: Vec::new(),
        }))
    }
}

fn compute_shared_prefix_len(
    decode_bt_rows: &[Vec<i32>],
    decode_context_lens: &[i32],
    block_size: usize,
) -> usize {
    if decode_bt_rows.len() < 2 || decode_context_lens.len() != decode_bt_rows.len() || block_size == 0
    {
        return 0;
    }
    let min_ctx = decode_context_lens
        .iter()
        .copied()
        .min()
        .unwrap_or(0)
        .max(0) as usize;
    let max_shared_blks = min_ctx.saturating_sub(1) / block_size;
    if max_shared_blks == 0 {
        return 0;
    }
    let mut common = 0usize;
    for b in 0..max_shared_blks {
        let Some(&blk0) = decode_bt_rows[0].get(b) else {
            break;
        };
        if decode_bt_rows[1..].iter().all(|r| r.get(b).copied() == Some(blk0)) {
            common += 1;
        } else {
            break;
        }
    }
    common * block_size
}
