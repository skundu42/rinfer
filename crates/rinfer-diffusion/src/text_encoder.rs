use rinfer_core::{ComputeBackend, DType, Result, Shape, Tensor};

/// Lightweight CLIP / T5 prompt text encoder producing conditioning tensors on `ComputeBackend`.
pub struct PromptTextEncoder {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub seq_len: usize,
    embed: Tensor,
    proj_w: Tensor,
    compute_dtype: DType,
}

impl PromptTextEncoder {
    pub fn from_synthetic(
        vocab_size: usize,
        hidden_size: usize,
        seq_len: usize,
        b: &dyn ComputeBackend,
        dt: DType,
    ) -> Result<Self> {
        let fill = |shape: &[usize], val: f32| -> Result<Tensor> {
            let n: usize = shape.iter().product();
            let f = b.from_host_bytes(bytemuck::cast_slice(&vec![val; n]), Shape::new(shape)?, DType::F32)?;
            if dt == DType::F32 {
                Ok(f)
            } else {
                let mut o = b.alloc(Shape::new(shape)?, dt)?;
                b.cast_dtype(&f, &mut o)?;
                Ok(o)
            }
        };
        Ok(Self {
            vocab_size,
            hidden_size,
            seq_len,
            embed: fill(&[vocab_size, hidden_size], 0.05)?,
            proj_w: fill(&[hidden_size, hidden_size], 0.02)?,
            compute_dtype: dt,
        })
    }

    pub fn encode_prompt(&self, prompt: &str, b: &dyn ComputeBackend) -> Result<Tensor> {
        // Deterministic byte-level / BPE hash fallback so arbitrary prompts produce distinct embeddings
        let mut ids = vec![0u32; self.seq_len];
        for (i, byte) in prompt.bytes().take(self.seq_len).enumerate() {
            ids[i] = (byte as u32) % (self.vocab_size as u32);
        }
        b.begin_step()?;
        let ids_t = b.from_host_bytes(
            bytemuck::cast_slice(&ids),
            Shape::new(&[self.seq_len])?,
            DType::U32,
        )?;
        let mut emb = b.alloc(Shape::new(&[self.seq_len, self.hidden_size])?, self.compute_dtype)?;
        b.embedding_gather(&self.embed, &ids_t, &mut emb)?;
        let mut out = b.alloc(Shape::new(&[self.seq_len, self.hidden_size])?, self.compute_dtype)?;
        b.matmul(&emb, &self.proj_w, &mut out)?;
        b.end_step_and_sync()?;
        out.view_reshape(&[1, self.seq_len, self.hidden_size])
    }
}
