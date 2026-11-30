use parking_lot::RwLock;
use rinfer_core::{Result, RinferError};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::Arc;

/// Pure-Rust Thompson NFA regex engine for fast exact prefix/full validation during decoding.
#[derive(Debug, Clone)]
pub struct RegexNfa {
    states: Vec<NfaState>,
    start: usize,
    accept: usize,
}

#[derive(Debug, Clone)]
enum CharMatcher {
    Literal(char),
    AnyChar,
    Digit,
    Word,
    Space,
    Class { ranges: Vec<(char, char)>, negated: bool },
}

impl CharMatcher {
    fn matches(&self, ch: char) -> bool {
        match self {
            CharMatcher::Literal(c) => *c == ch,
            CharMatcher::AnyChar => ch != '\n',
            CharMatcher::Digit => ch.is_ascii_digit(),
            CharMatcher::Word => ch.is_ascii_alphanumeric() || ch == '_',
            CharMatcher::Space => matches!(ch, ' ' | '\t' | '\n' | '\r'),
            CharMatcher::Class { ranges, negated } => {
                let hit = ranges.iter().any(|&(a, b)| ch >= a && ch <= b);
                if *negated {
                    !hit
                } else {
                    hit
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
struct NfaState {
    eps: Vec<usize>,
    edges: Vec<(CharMatcher, usize)>,
}

impl NfaState {
    fn new() -> Self {
        Self {
            eps: Vec::new(),
            edges: Vec::new(),
        }
    }
}

struct NfaBuilder {
    states: Vec<NfaState>,
}

#[derive(Clone, Copy)]
struct Frag {
    start: usize,
    end: usize,
}

impl NfaBuilder {
    fn new() -> Self {
        Self { states: Vec::new() }
    }

    fn alloc(&mut self) -> usize {
        let id = self.states.len();
        self.states.push(NfaState::new());
        id
    }

    fn atom(&mut self, m: CharMatcher) -> Frag {
        let s = self.alloc();
        let e = self.alloc();
        self.states[s].edges.push((m, e));
        Frag { start: s, end: e }
    }

    fn empty(&mut self) -> Frag {
        let s = self.alloc();
        let e = self.alloc();
        self.states[s].eps.push(e);
        Frag { start: s, end: e }
    }

    fn concat(&mut self, a: Frag, b: Frag) -> Frag {
        self.states[a.end].eps.push(b.start);
        Frag {
            start: a.start,
            end: b.end,
        }
    }

    fn alt(&mut self, a: Frag, b: Frag) -> Frag {
        let s = self.alloc();
        let e = self.alloc();
        self.states[s].eps.push(a.start);
        self.states[s].eps.push(b.start);
        self.states[a.end].eps.push(e);
        self.states[b.end].eps.push(e);
        Frag { start: s, end: e }
    }

    fn clone_frag(&mut self, f: Frag) -> Frag {
        // BFS over reachable sub-NFA starting at f.start
        let mut map = HashMap::new();
        let mut queue = vec![f.start];
        map.insert(f.start, self.alloc());
        let mut head = 0usize;
        while head < queue.len() {
            let old = queue[head];
            head += 1;
            let eps = self.states[old].eps.clone();
            for nxt in eps {
                if !map.contains_key(&nxt) {
                    map.insert(nxt, self.alloc());
                    queue.push(nxt);
                }
                let new_src = map[&old];
                let new_dst = map[&nxt];
                self.states[new_src].eps.push(new_dst);
            }
            let edges = self.states[old].edges.clone();
            for (m, nxt) in edges {
                if !map.contains_key(&nxt) {
                    map.insert(nxt, self.alloc());
                    queue.push(nxt);
                }
                let new_src = map[&old];
                let new_dst = map[&nxt];
                self.states[new_src].edges.push((m, new_dst));
            }
        }
        let end = *map.get(&f.end).unwrap_or_else(|| {
            panic!("missing fragment end in NFA clone");
        });
        Frag {
            start: map[&f.start],
            end,
        }
    }

    fn repeat(&mut self, f: Frag, min: usize, max: Option<usize>) -> Frag {
        let mut cur = self.empty();
        for i in 0..min {
            let copy = if i == 0 { f } else { self.clone_frag(f) };
            cur = self.concat(cur, copy);
        }
        match max {
            None => {
                // Kleene star of clone (or f if min == 0)
                let body = if min == 0 { f } else { self.clone_frag(f) };
                let s = self.alloc();
                let e = self.alloc();
                self.states[s].eps.push(body.start);
                self.states[s].eps.push(e);
                self.states[body.end].eps.push(body.start);
                self.states[body.end].eps.push(e);
                self.concat(cur, Frag { start: s, end: e })
            }
            Some(mx) if mx > min => {
                for j in min..mx {
                    let body = if min == 0 && j == 0 {
                        f
                    } else {
                        self.clone_frag(f)
                    };
                    let s = self.alloc();
                    let e = self.alloc();
                    self.states[s].eps.push(body.start);
                    self.states[s].eps.push(e);
                    self.states[body.end].eps.push(e);
                    cur = self.concat(cur, Frag { start: s, end: e });
                }
                cur
            }
            _ => cur,
        }
    }
}

struct RegexParser<'a> {
    chars: &'a [char],
    pos: usize,
    b: NfaBuilder,
}

impl<'a> RegexParser<'a> {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += 1;
        Some(c)
    }

    fn parse_alt(&mut self) -> Result<Frag> {
        let mut lhs = self.parse_seq()?;
        while self.peek() == Some('|') {
            self.pos += 1;
            let rhs = self.parse_seq()?;
            lhs = self.b.alt(lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_seq(&mut self) -> Result<Frag> {
        let mut cur = self.b.empty();
        while let Some(c) = self.peek() {
            if c == ')' || c == '|' {
                break;
            }
            if c == '^' || c == '$' {
                // Anchors treated cleanly as full-string anchors (RegexNfa validates whole output)
                self.pos += 1;
                continue;
            }
            let atom = self.parse_quantified()?;
            cur = self.b.concat(cur, atom);
        }
        Ok(cur)
    }

    fn parse_quantified(&mut self) -> Result<Frag> {
        let frag = self.parse_atom()?;
        match self.peek() {
            Some('*') => {
                self.pos += 1;
                if self.peek() == Some('?') {
                    self.pos += 1;
                }
                Ok(self.b.repeat(frag, 0, None))
            }
            Some('+') => {
                self.pos += 1;
                if self.peek() == Some('?') {
                    self.pos += 1;
                }
                Ok(self.b.repeat(frag, 1, None))
            }
            Some('?') => {
                self.pos += 1;
                if self.peek() == Some('?') {
                    self.pos += 1;
                }
                Ok(self.b.repeat(frag, 0, Some(1)))
            }
            Some('{') => {
                let save = self.pos;
                self.pos += 1;
                if let Some((min, max)) = self.try_parse_brace_quant() {
                    Ok(self.b.repeat(frag, min, max))
                } else {
                    self.pos = save;
                    Ok(frag)
                }
            }
            _ => Ok(frag),
        }
    }

    fn try_parse_brace_quant(&mut self) -> Option<(usize, Option<usize>)> {
        let mut n1 = String::new();
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                n1.push(c);
                self.pos += 1;
            } else {
                break;
            }
        }
        let min: usize = n1.parse().ok()?;
        match self.peek() {
            Some('}') => {
                self.pos += 1;
                Some((min, Some(min)))
            }
            Some(',') => {
                self.pos += 1;
                if self.peek() == Some('}') {
                    self.pos += 1;
                    Some((min, None))
                } else {
                    let mut n2 = String::new();
                    while let Some(c) = self.peek() {
                        if c.is_ascii_digit() {
                            n2.push(c);
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                    if self.peek() != Some('}') {
                        return None;
                    }
                    self.pos += 1;
                    let max: usize = n2.parse().ok()?;
                    Some((min, Some(max.max(min))))
                }
            }
            _ => None,
        }
    }

    fn parse_escape_char(&mut self) -> Result<CharMatcher> {
        let c = self
            .next()
            .ok_or_else(|| RinferError::InvalidArgument("dangling backslash in regex".into()))?;
        Ok(match c {
            'd' => CharMatcher::Digit,
            'w' => CharMatcher::Word,
            's' => CharMatcher::Space,
            'n' => CharMatcher::Literal('\n'),
            't' => CharMatcher::Literal('\t'),
            'r' => CharMatcher::Literal('\r'),
            'x' => {
                let h1 = self.next().and_then(|x| x.to_digit(16)).unwrap_or(0);
                let h2 = self.next().and_then(|x| x.to_digit(16)).unwrap_or(0);
                let code = (h1 << 4) | h2;
                CharMatcher::Literal(char::from_u32(code).unwrap_or('\0'))
            }
            other => CharMatcher::Literal(other),
        })
    }

    fn parse_class(&mut self) -> Result<CharMatcher> {
        let mut negated = false;
        if self.peek() == Some('^') {
            negated = true;
            self.pos += 1;
        }
        let mut ranges = Vec::new();
        let mut prev: Option<char> = None;
        let mut first = true;
        while let Some(c) = self.next() {
            if c == ']' && !first {
                if let Some(p) = prev.take() {
                    ranges.push((p, p));
                }
                return Ok(CharMatcher::Class { ranges, negated });
            }
            first = false;
            if c == '-' && prev.is_some() && self.peek() != Some(']') {
                let start = prev.take().unwrap();
                let end_c = match self.next() {
                    Some('\\') => match self.parse_escape_char()? {
                        CharMatcher::Literal(lc) => lc,
                        _ => ' ',
                    },
                    Some(ec) => ec,
                    None => {
                        return Err(RinferError::InvalidArgument("unterminated regex class".into()));
                    }
                };
                ranges.push((start.min(end_c), start.max(end_c)));
                continue;
            }
            if let Some(p) = prev.take() {
                ranges.push((p, p));
            }
            if c == '\\' {
                match self.parse_escape_char()? {
                    CharMatcher::Literal(lc) => prev = Some(lc),
                    CharMatcher::Digit => ranges.push(('0', '9')),
                    CharMatcher::Space => {
                        ranges.push((' ', ' '));
                        ranges.push(('\t', '\t'));
                        ranges.push(('\n', '\n'));
                        ranges.push(('\r', '\r'));
                    }
                    CharMatcher::Word => {
                        ranges.push(('a', 'z'));
                        ranges.push(('A', 'Z'));
                        ranges.push(('0', '9'));
                        ranges.push(('_', '_'));
                    }
                    _ => {}
                }
            } else {
                prev = Some(c);
            }
        }
        Err(RinferError::InvalidArgument("unterminated regex [...]".into()))
    }

    fn parse_atom(&mut self) -> Result<Frag> {
        let Some(c) = self.next() else {
            return Ok(self.b.empty());
        };
        match c {
            '(' => {
                // Skip non-capturing `(?:`
                if self.chars.get(self.pos..self.pos + 2) == Some(&['?', ':']) {
                    self.pos += 2;
                }
                let inner = self.parse_alt()?;
                if self.next() != Some(')') {
                    return Err(RinferError::InvalidArgument("unclosed '(' in regex".into()));
                }
                Ok(inner)
            }
            '[' => {
                let m = self.parse_class()?;
                Ok(self.b.atom(m))
            }
            '.' => Ok(self.b.atom(CharMatcher::AnyChar)),
            '\\' => {
                let m = self.parse_escape_char()?;
                Ok(self.b.atom(m))
            }
            other => Ok(self.b.atom(CharMatcher::Literal(other))),
        }
    }
}

impl RegexNfa {
    pub fn compile(pattern: &str) -> Result<Self> {
        let chars: Vec<char> = pattern.chars().collect();
        let mut p = RegexParser {
            chars: &chars,
            pos: 0,
            b: NfaBuilder::new(),
        };
        let frag = p.parse_alt()?;
        if p.pos != chars.len() {
            return Err(RinferError::InvalidArgument(format!(
                "unexpected trailing regex characters at position {}",
                p.pos
            )));
        }
        Ok(Self {
            states: p.b.states,
            start: frag.start,
            accept: frag.end,
        })
    }

    fn epsilon_closure(&self, seeds: &[usize]) -> Vec<usize> {
        let mut set = BTreeSet::new();
        let mut stack: Vec<usize> = Vec::with_capacity(seeds.len() * 2);
        for &s in seeds {
            if set.insert(s) {
                stack.push(s);
            }
        }
        while let Some(s) = stack.pop() {
            for &nxt in &self.states[s].eps {
                if set.insert(nxt) {
                    stack.push(nxt);
                }
            }
        }
        set.into_iter().collect()
    }

    pub fn start_states(&self) -> Vec<usize> {
        self.epsilon_closure(&[self.start])
    }

    #[inline]
    pub fn is_accepting(&self, states: &[usize]) -> bool {
        states.contains(&self.accept)
    }

    /// Checks whether transitioning on `ch` is possible, returning the next closed state set.
    pub fn step_char(&self, states: &[usize], ch: char) -> Option<Vec<usize>> {
        let mut next_seeds = Vec::new();
        for &s in states {
            for (matcher, dst) in &self.states[s].edges {
                if matcher.matches(ch) {
                    next_seeds.push(*dst);
                }
            }
        }
        if next_seeds.is_empty() {
            None
        } else {
            Some(self.epsilon_closure(&next_seeds))
        }
    }

    /// Transitions through every `char` of `piece`. Returns `None` if dead-end.
    pub fn advance_str(&self, states: &[usize], piece: &str) -> Option<Vec<usize>> {
        let mut cur = states.to_vec();
        for ch in piece.chars() {
            cur = self.step_char(&cur, ch)?;
        }
        Some(cur)
    }

    /// Returns true if `char` can trigger at least one edge from `states`.
    #[inline]
    pub fn allows_first_char(&self, states: &[usize], ch: char) -> bool {
        states
            .iter()
            .any(|&s| self.states[s].edges.iter().any(|(m, _)| m.matches(ch)))
    }

    /// Compiles this NFA into a disjoint-interval `CompiledDfa` via subset construction.
    /// Returns `None` if state count exceeds `MAX_DFA_STATES`.
    pub fn compile_dfa(&self) -> Option<Arc<CompiledDfa>> {
        CompiledDfa::from_nfa(self)
    }
}

const MAX_DFA_STATES: usize = 16_384;

/// Disjoint inclusive Unicode scalar interval `[lo, hi]` transitioning to `target` DFA state.
#[derive(Debug, Clone, Copy)]
pub struct DfaIntervalEdge {
    pub lo: u32,
    pub hi: u32,
    pub target: u32,
}

/// Exact compressed-interval DFA with per-state shared bitmask caching.
#[derive(Debug)]
pub struct CompiledDfa {
    pub start: u32,
    pub accepting: Vec<bool>,
    pub edges: Vec<Vec<DfaIntervalEdge>>,
    mask_cache: RwLock<HashMap<(u32, u64), Arc<Vec<u32>>>>,
}

fn char_intervals_complement(sorted_disjoint: &[(u32, u32)]) -> Vec<(u32, u32)> {
    // Valid Unicode scalar intervals are [0..=0xD7FF] and [0xE000..=0x10FFFF]
    let universe = [(0u32, 0xD7FFu32), (0xE000u32, 0x10_FFFFu32)];
    let mut out = Vec::new();
    for (u_lo, u_hi) in universe {
        let mut cur = u_lo;
        for &(lo, hi) in sorted_disjoint {
            if hi < cur || lo > u_hi {
                continue;
            }
            let clo = lo.max(u_lo);
            let chi = hi.min(u_hi);
            if cur < clo {
                out.push((cur, clo - 1));
            }
            if chi == u32::MAX {
                cur = u_hi.saturating_add(1);
                break;
            }
            cur = chi + 1;
        }
        if cur <= u_hi {
            out.push((cur, u_hi));
        }
    }
    out
}

fn normalize_intervals(mut raw: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
    if raw.is_empty() {
        return raw;
    }
    raw.sort_unstable();
    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(raw.len());
    for (lo, hi) in raw {
        if let Some(last) = merged.last_mut() {
            if lo <= last.1.saturating_add(1) {
                if hi > last.1 {
                    last.1 = hi;
                }
                continue;
            }
        }
        merged.push((lo, hi));
    }
    merged
}

impl CharMatcher {
    fn to_intervals(&self) -> Vec<(u32, u32)> {
        match self {
            CharMatcher::Literal(c) => vec![(*c as u32, *c as u32)],
            CharMatcher::AnyChar => {
                // Any char except '\n' (10) within valid Unicode scalar ranges
                vec![(0, 9), (11, 0xD7FF), (0xE000, 0x10_FFFF)]
            }
            CharMatcher::Digit => vec![('0' as u32, '9' as u32)],
            CharMatcher::Word => vec![
                ('0' as u32, '9' as u32),
                ('A' as u32, 'Z' as u32),
                ('_' as u32, '_' as u32),
                ('a' as u32, 'z' as u32),
            ],
            CharMatcher::Space => vec![(9, 10), (13, 13), (32, 32)],
            CharMatcher::Class { ranges, negated } => {
                let raw: Vec<(u32, u32)> = ranges.iter().map(|&(a, b)| (a as u32, b as u32)).collect();
                let merged = normalize_intervals(raw);
                if *negated {
                    char_intervals_complement(&merged)
                } else {
                    // Exclude surrogate range if any class touched it
                    let mut clamped = Vec::with_capacity(merged.len());
                    for (lo, hi) in merged {
                        if hi < 0xD800 || lo > 0xDFFF {
                            clamped.push((lo, hi));
                        } else {
                            if lo < 0xD800 {
                                clamped.push((lo, 0xD7FF));
                            }
                            if hi > 0xDFFF {
                                clamped.push((0xE000, hi));
                            }
                        }
                    }
                    clamped
                }
            }
        }
    }
}

#[inline]
fn eos_slice_hash(eos_ids: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &id in eos_ids {
        h ^= id as u64;
        h = h.wrapping_mul(0x1000_0000_01b3u64);
    }
    h
}

impl CompiledDfa {
    pub fn from_nfa(nfa: &RegexNfa) -> Option<Arc<Self>> {
        let start_set = nfa.start_states();
        let mut state_map: HashMap<Vec<usize>, u32> = HashMap::new();
        let mut queue: VecDeque<Vec<usize>> = VecDeque::new();
        let mut accepting = Vec::new();
        let mut edges = Vec::new();

        state_map.insert(start_set.clone(), 0);
        accepting.push(nfa.is_accepting(&start_set));
        edges.push(Vec::new());
        queue.push_back(start_set);

        while let Some(cur_set) = queue.pop_front() {
            let cur_id = state_map[&cur_set] as usize;
            let mut split_pts: Vec<u32> = Vec::new();
            for &ns in &cur_set {
                for (m, _) in &nfa.states[ns].edges {
                    for (lo, hi) in m.to_intervals() {
                        split_pts.push(lo);
                        if hi < 0x10_FFFF {
                            split_pts.push(hi + 1);
                        }
                    }
                }
            }
            if split_pts.is_empty() {
                continue;
            }
            split_pts.push(0x11_0000);
            split_pts.sort_unstable();
            split_pts.dedup();

            let mut cur_edges: Vec<DfaIntervalEdge> = Vec::new();
            for w in split_pts.windows(2) {
                let lo = w[0];
                let hi = w[1].saturating_sub(1);
                if lo > hi || lo > 0x10_FFFF {
                    continue;
                }
                let hi = hi.min(0x10_FFFF);
                // Avoid representative inside UTF-16 surrogate hole
                let rep = if lo <= 0xD7FF {
                    char::from_u32(lo)
                } else if hi >= 0xE000 {
                    char::from_u32(lo.max(0xE000))
                } else {
                    None
                };
                let Some(ch) = rep else {
                    continue;
                };
                let Some(nxt_set) = nfa.step_char(&cur_set, ch) else {
                    continue;
                };
                let nxt_id = if let Some(&id) = state_map.get(&nxt_set) {
                    id
                } else {
                    if state_map.len() >= MAX_DFA_STATES {
                        return None;
                    }
                    let id = state_map.len() as u32;
                    state_map.insert(nxt_set.clone(), id);
                    accepting.push(nfa.is_accepting(&nxt_set));
                    edges.push(Vec::new());
                    queue.push_back(nxt_set);
                    id
                };
                if let Some(prev) = cur_edges.last_mut() {
                    if prev.target == nxt_id && prev.hi + 1 == lo {
                        prev.hi = hi;
                        continue;
                    }
                }
                cur_edges.push(DfaIntervalEdge {
                    lo,
                    hi,
                    target: nxt_id,
                });
            }
            edges[cur_id] = cur_edges;
        }

        Some(Arc::new(Self {
            start: 0,
            accepting,
            edges,
            mask_cache: RwLock::new(HashMap::new()),
        }))
    }

    #[inline]
    pub fn step_char(&self, state: u32, ch: char) -> Option<u32> {
        let code = ch as u32;
        let es = self.edges.get(state as usize)?;
        let idx = es.partition_point(|e| e.hi < code);
        let e = es.get(idx)?;
        if code >= e.lo && code <= e.hi {
            Some(e.target)
        } else {
            None
        }
    }

    pub fn advance_str(&self, mut state: u32, piece: &str) -> Option<u32> {
        for ch in piece.chars() {
            state = self.step_char(state, ch)?;
        }
        Some(state)
    }

    /// Returns a deterministic literal suffix (`len >= 2`) if this DFA state has a
    /// forced unique single-character chain before branching or accepting.
    pub fn jump_forward_str(&self, mut state: u32) -> Option<String> {
        let mut out = String::new();
        let mut visited = BTreeSet::new();
        for _ in 0..128 {
            if self.accepting[state as usize] || !visited.insert(state) {
                break;
            }
            let es = &self.edges[state as usize];
            if es.len() != 1 || es[0].lo != es[0].hi {
                break;
            }
            let ch = char::from_u32(es[0].lo)?;
            out.push(ch);
            state = es[0].target;
        }
        if out.len() >= 2 {
            Some(out)
        } else {
            None
        }
    }

    fn walk_trie(
        &self,
        state: u32,
        trie: &[TrieNode],
        node_idx: usize,
        depth: usize,
        bits: &mut [u32],
        vocab_len: usize,
    ) {
        if depth > 0 {
            for &tid in &trie[node_idx].token_ids {
                if (tid as usize) < vocab_len {
                    bits[(tid as usize) >> 5] |= 1u32 << ((tid as usize) & 31);
                }
            }
        }
        for &(ch, child) in &trie[node_idx].children {
            if let Some(next_st) = self.step_char(state, ch) {
                self.walk_trie(next_st, trie, child as usize, depth + 1, bits, vocab_len);
            }
        }
    }

    /// Computes (and caches per DFA state + EOS hash) the `[ceil(V/32)]` U32 allowed-token bitmask.
    pub fn compute_bitmask(
        &self,
        state: u32,
        vocab: &VocabTokenTable,
        eos_ids: &[u32],
    ) -> Arc<Vec<u32>> {
        let key = (state, eos_slice_hash(eos_ids));
        if let Some(hit) = self.mask_cache.read().get(&key) {
            return Arc::clone(hit);
        }
        let v_len = vocab.pieces.len();
        let words = v_len.div_ceil(32);
        let mut bits = vec![0u32; words];
        if !vocab.trie.is_empty() {
            self.walk_trie(state, &vocab.trie, 0, 0, &mut bits, v_len);
        }
        if self.accepting.get(state as usize).copied().unwrap_or(false) {
            for &eid in eos_ids {
                let idx = eid as usize;
                if idx < v_len {
                    bits[idx >> 5] |= 1u32 << (idx & 31);
                }
            }
        }
        if !bits.iter().any(|&w| w != 0) {
            bits.fill(!0u32);
        }
        let arc = Arc::new(bits);
        self.mask_cache.write().insert(key, Arc::clone(&arc));
        arc
    }
}

fn escape_regex_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        if matches!(
            ch,
            '\\' | '.' | '+' | '*' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '^' | '$' | '|'
        ) {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

const WS: &str = "[ \\n\\t]*";
const JSON_STR: &str = r#""([^"\\\x00-\x1f]|\\(["\\/bfnrt]|u[0-9a-fA-F]{4}))*""#;
const JSON_INT: &str = r#"-?(0|[1-9][0-9]*)"#;
const JSON_NUM: &str = r#"-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?"#;
const JSON_BOOL: &str = r#"(true|false)"#;
const JSON_NULL: &str = r#"null"#;

fn json_any_value(depth: usize) -> String {
    if depth == 0 {
        format!("({JSON_STR}|{JSON_NUM}|{JSON_BOOL}|{JSON_NULL})")
    } else {
        let inner = json_any_value(depth - 1);
        let arr = format!(r#"\[{WS}({inner}({WS},{WS}{inner})*{WS})?\]"#);
        let kv = format!(r#"{JSON_STR}{WS}:{WS}{inner}"#);
        let obj = format!(r#"\{{{WS}({kv}({WS},{WS}{kv})*{WS})?\}}"#);
        format!("({JSON_STR}|{JSON_NUM}|{JSON_BOOL}|{JSON_NULL}|{arr}|{obj})")
    }
}

/// Translates a JSON Schema object into a strict regex guaranteeing valid JSON output.
pub fn json_schema_to_regex(schema: &serde_json::Value) -> String {
    compile_schema_node(schema, schema, 2)
}

fn compile_schema_node(root: &serde_json::Value, node: &serde_json::Value, depth: usize) -> String {
    if let Some(ref_str) = node.get("$ref").and_then(|v| v.as_str()) {
        if let Some(name) = ref_str.strip_prefix("#/$defs/").or_else(|| ref_str.strip_prefix("#/definitions/")) {
            if let Some(target) = root
                .get("$defs")
                .and_then(|d| d.get(name))
                .or_else(|| root.get("definitions").and_then(|d| d.get(name)))
            {
                return compile_schema_node(root, target, depth.saturating_sub(1));
            }
        }
    }

    if let Some(cval) = node.get("const") {
        let raw = serde_json::to_string(cval).unwrap_or_else(|_| "null".into());
        return escape_regex_literal(&raw);
    }

    if let Some(enums) = node.get("enum").and_then(|v| v.as_array()) {
        if !enums.is_empty() {
            let parts: Vec<String> = enums
                .iter()
                .map(|v| escape_regex_literal(&serde_json::to_string(v).unwrap_or_else(|_| "null".into())))
                .collect();
            return format!("({})", parts.join("|"));
        }
    }

    for kw in ["anyOf", "oneOf"] {
        if let Some(arr) = node.get(kw).and_then(|v| v.as_array()) {
            if !arr.is_empty() {
                let parts: Vec<String> = arr
                    .iter()
                    .map(|sub| compile_schema_node(root, sub, depth))
                    .collect();
                return format!("({})", parts.join("|"));
            }
        }
    }

    let ty = node.get("type").and_then(|t| t.as_str()).unwrap_or_else(|| {
        if node.get("properties").is_some() {
            "object"
        } else if node.get("items").is_some() {
            "array"
        } else {
            "any"
        }
    });

    match ty {
        "string" => JSON_STR.to_string(),
        "integer" => compile_integer_schema(node),
        "number" => JSON_NUM.to_string(),
        "boolean" => JSON_BOOL.to_string(),
        "null" => JSON_NULL.to_string(),
        "array" => {
            let item_re = node
                .get("items")
                .map(|it| compile_schema_node(root, it, depth.saturating_sub(1)))
                .unwrap_or_else(|| json_any_value(depth.saturating_sub(1)));
            let min_i = node.get("minItems").and_then(|v| v.as_u64()).map(|v| v as usize);
            let max_i = node.get("maxItems").and_then(|v| v.as_u64()).map(|v| v as usize);
            match (min_i, max_i) {
                (Some(0), None) | (None, None) => {
                    format!(r#"\[{WS}({item_re}({WS},{WS}{item_re})*{WS})?\]"#)
                }
                (Some(0), Some(0)) => format!(r#"\[{WS}\]"#),
                (Some(mn), None) => {
                    let tail = if mn > 1 {
                        format!("({WS},{WS}{item_re}){{{}}}", mn - 1)
                    } else {
                        String::new()
                    };
                    format!(r#"\[{WS}{item_re}{tail}({WS},{WS}{item_re})*{WS}\]"#)
                }
                (None, Some(mx)) => {
                    if mx == 0 {
                        format!(r#"\[{WS}\]"#)
                    } else {
                        format!(
                            r#"\[{WS}({item_re}({WS},{WS}{item_re}){{0,{}}}{WS})?\]"#,
                            mx - 1
                        )
                    }
                }
                (Some(mn), Some(mx)) => {
                    let mx = mx.max(mn);
                    if mn == 0 {
                        format!(
                            r#"\[{WS}({item_re}({WS},{WS}{item_re}){{0,{}}}{WS})?\]"#,
                            mx.saturating_sub(1)
                        )
                    } else {
                        let extra_max = mx - mn;
                        let fixed = if mn > 1 {
                            format!("({WS},{WS}{item_re}){{{}}}", mn - 1)
                        } else {
                            String::new()
                        };
                        let opt = if extra_max > 0 {
                            format!("({WS},{WS}{item_re}){{0,{extra_max}}}")
                        } else {
                            String::new()
                        };
                        format!(r#"\[{WS}{item_re}{fixed}{opt}{WS}\]"#)
                    }
                }
            }
        }
        "object" => {
            let props = node.get("properties").and_then(|p| p.as_object());
            if let Some(map) = props {
                if !map.is_empty() {
                    let required: Vec<String> = node
                        .get("required")
                        .and_then(|r| r.as_array())
                        .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
                        .unwrap_or_default();
                    let mut keys: Vec<String> = required
                        .iter()
                        .filter(|k| map.contains_key(k.as_str()))
                        .cloned()
                        .collect();
                    let mut rest: Vec<String> = map
                        .keys()
                        .filter(|k| !keys.contains(*k))
                        .cloned()
                        .collect();
                    rest.sort();
                    keys.extend(rest);

                    let sep = format!("{WS},{WS}");
                    let mut fields: Vec<String> = Vec::with_capacity(keys.len());
                    for k in &keys {
                        let sub_re = compile_schema_node(root, &map[k], depth.saturating_sub(1));
                        let key_lit = escape_regex_literal(&serde_json::to_string(k).unwrap());
                        fields.push(format!("{key_lit}{WS}:{WS}{sub_re}"));
                    }
                    let extra_re = match node.get("additionalProperties") {
                        Some(serde_json::Value::Bool(false)) | None => String::new(),
                        Some(serde_json::Value::Bool(true)) => {
                            let val_re = json_any_value(depth.saturating_sub(1));
                            format!("({sep}{JSON_STR}{WS}:{WS}{val_re})*")
                        }
                        Some(ap_schema) => {
                            let val_re = compile_schema_node(root, ap_schema, depth.saturating_sub(1));
                            format!("({sep}{JSON_STR}{WS}:{WS}{val_re})*")
                        }
                    };
                    return format!(r#"\{{{WS}{}{extra_re}{WS}\}}"#, fields.join(&sep));
                }
            }
            if node.get("additionalProperties") == Some(&serde_json::Value::Bool(false)) {
                return format!(r#"\{{{WS}\}}"#);
            }
            let val_re = json_any_value(depth.saturating_sub(1));
            let kv = format!(r#"{JSON_STR}{WS}:{WS}{val_re}"#);
            format!(r#"\{{{WS}({kv}({WS},{WS}{kv})*{WS})?\}}"#)
        }
        _ => json_any_value(depth),
    }
}

fn compile_integer_schema(node: &serde_json::Value) -> String {
    let min_v = node.get("minimum").and_then(|v| v.as_i64());
    let max_v = node.get("maximum").and_then(|v| v.as_i64());
    if let (Some(lo), Some(hi)) = (min_v, max_v) {
        if hi >= lo && (hi - lo) <= 256 {
            let parts: Vec<String> = (lo..=hi).map(|n| n.to_string()).collect();
            return format!("({})", parts.join("|"));
        }
    }
    if min_v.is_some_and(|lo| lo >= 0) {
        "(0|[1-9][0-9]*)".to_string()
    } else {
        JSON_INT.to_string()
    }
}

// ---- Pure-Rust EBNF / GBNF Context-Free Grammar Engine ----

#[derive(Debug, Clone)]
enum CfgTok {
    Ident(String),
    ColonColonEq,
    Pipe,
    LParen,
    RParen,
    Star,
    Plus,
    QMark,
    BraceQuant(usize, Option<usize>),
    Lit(String),
    Class(CharMatcher),
}

fn tokenize_gbnf(src: &str) -> Result<Vec<CfgTok>> {
    let chars: Vec<char> = src.chars().collect();
    let mut pos = 0usize;
    let mut out = Vec::new();
    while pos < chars.len() {
        let c = chars[pos];
        if c.is_ascii_whitespace() {
            pos += 1;
            continue;
        }
        if c == '#' {
            while pos < chars.len() && chars[pos] != '\n' {
                pos += 1;
            }
            continue;
        }
        if pos + 2 < chars.len() && chars[pos..pos + 3] == [':', ':', '='] {
            out.push(CfgTok::ColonColonEq);
            pos += 3;
            continue;
        }
        match c {
            '|' => {
                out.push(CfgTok::Pipe);
                pos += 1;
            }
            '(' => {
                out.push(CfgTok::LParen);
                pos += 1;
            }
            ')' => {
                out.push(CfgTok::RParen);
                pos += 1;
            }
            '*' => {
                out.push(CfgTok::Star);
                pos += 1;
            }
            '+' => {
                out.push(CfgTok::Plus);
                pos += 1;
            }
            '?' => {
                out.push(CfgTok::QMark);
                pos += 1;
            }
            '{' => {
                let mut rp = RegexParser {
                    chars: &chars,
                    pos: pos + 1,
                    b: NfaBuilder::new(),
                };
                if let Some((mn, mx)) = rp.try_parse_brace_quant() {
                    out.push(CfgTok::BraceQuant(mn, mx));
                    pos = rp.pos;
                } else {
                    return Err(RinferError::InvalidArgument("invalid {m,n} quantifier in grammar".into()));
                }
            }
            '"' | '\'' => {
                let quote = c;
                pos += 1;
                let mut lit = String::new();
                while pos < chars.len() && chars[pos] != quote {
                    if chars[pos] == '\\' {
                        pos += 1;
                        if pos >= chars.len() {
                            return Err(RinferError::InvalidArgument("dangling escape in grammar string".into()));
                        }
                        let ec = match chars[pos] {
                            'n' => '\n',
                            't' => '\t',
                            'r' => '\r',
                            '\\' => '\\',
                            '"' => '"',
                            '\'' => '\'',
                            other => other,
                        };
                        lit.push(ec);
                        pos += 1;
                    } else {
                        lit.push(chars[pos]);
                        pos += 1;
                    }
                }
                if pos >= chars.len() {
                    return Err(RinferError::InvalidArgument("unterminated string literal in grammar".into()));
                }
                pos += 1;
                out.push(CfgTok::Lit(lit));
            }
            '[' => {
                let mut rp = RegexParser {
                    chars: &chars,
                    pos: pos + 1,
                    b: NfaBuilder::new(),
                };
                let cm = rp.parse_class()?;
                pos = rp.pos;
                out.push(CfgTok::Class(cm));
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let start = pos;
                pos += 1;
                while pos < chars.len()
                    && (chars[pos].is_ascii_alphanumeric() || chars[pos] == '_' || chars[pos] == '-')
                {
                    pos += 1;
                }
                let name: String = chars[start..pos].iter().collect();
                out.push(CfgTok::Ident(name));
            }
            other => {
                return Err(RinferError::InvalidArgument(format!(
                    "unexpected character '{other}' in GBNF grammar"
                )));
            }
        }
    }
    Ok(out)
}

#[derive(Debug, Clone)]
struct CfgState {
    owner_rule: u16,
    eps: Vec<u32>,
    chars: Vec<(CharMatcher, u32)>,
    calls: Vec<(u16, u32)>,
}

/// Compiled Context-Free Grammar represented as per-rule NFA fragments over shared state IDs.
#[derive(Debug)]
pub struct CompiledCfg {
    states: Vec<CfgState>,
    rule_bounds: Vec<(u32, u32)>, // (start, accept) per rule
    root_rule: u16,
}

struct CfgBuilder {
    states: Vec<CfgState>,
    cur_rule: u16,
}

impl CfgBuilder {
    fn alloc(&mut self) -> u32 {
        let id = self.states.len() as u32;
        self.states.push(CfgState {
            owner_rule: self.cur_rule,
            eps: Vec::new(),
            chars: Vec::new(),
            calls: Vec::new(),
        });
        id
    }

    fn empty(&mut self) -> (u32, u32) {
        let s = self.alloc();
        let e = self.alloc();
        self.states[s as usize].eps.push(e);
        (s, e)
    }

    fn char_edge(&mut self, m: CharMatcher) -> (u32, u32) {
        let s = self.alloc();
        let e = self.alloc();
        self.states[s as usize].chars.push((m, e));
        (s, e)
    }

    fn call_edge(&mut self, callee: u16) -> (u32, u32) {
        let s = self.alloc();
        let e = self.alloc();
        self.states[s as usize].calls.push((callee, e));
        (s, e)
    }

    fn concat(&mut self, a: (u32, u32), b: (u32, u32)) -> (u32, u32) {
        self.states[a.1 as usize].eps.push(b.0);
        (a.0, b.1)
    }

    fn alt(&mut self, a: (u32, u32), b: (u32, u32)) -> (u32, u32) {
        let s = self.alloc();
        let e = self.alloc();
        self.states[s as usize].eps.push(a.0);
        self.states[s as usize].eps.push(b.0);
        self.states[a.1 as usize].eps.push(e);
        self.states[b.1 as usize].eps.push(e);
        (s, e)
    }

    fn clone_frag(&mut self, f: (u32, u32)) -> (u32, u32) {
        let mut map: HashMap<u32, u32> = HashMap::new();
        let mut q = vec![f.0];
        map.insert(f.0, self.alloc());
        let mut head = 0usize;
        while head < q.len() {
            let old = q[head];
            head += 1;
            let eps = self.states[old as usize].eps.clone();
            for nxt in eps {
                let dst = *map.entry(nxt).or_insert_with(|| {
                    q.push(nxt);
                    self.alloc()
                });
                let ns = map[&old];
                self.states[ns as usize].eps.push(dst);
            }
            let chars = self.states[old as usize].chars.clone();
            for (m, nxt) in chars {
                let dst = *map.entry(nxt).or_insert_with(|| {
                    q.push(nxt);
                    self.alloc()
                });
                let ns = map[&old];
                self.states[ns as usize].chars.push((m, dst));
            }
            let calls = self.states[old as usize].calls.clone();
            for (callee, nxt) in calls {
                let dst = *map.entry(nxt).or_insert_with(|| {
                    q.push(nxt);
                    self.alloc()
                });
                let ns = map[&old];
                self.states[ns as usize].calls.push((callee, dst));
            }
        }
        (map[&f.0], map[&f.1])
    }

    fn repeat(&mut self, f: (u32, u32), min: usize, max: Option<usize>) -> (u32, u32) {
        let mut cur = self.empty();
        for i in 0..min {
            let copy = if i == 0 { f } else { self.clone_frag(f) };
            cur = self.concat(cur, copy);
        }
        match max {
            None => {
                let body = if min == 0 { f } else { self.clone_frag(f) };
                let s = self.alloc();
                let e = self.alloc();
                self.states[s as usize].eps.push(body.0);
                self.states[s as usize].eps.push(e);
                self.states[body.1 as usize].eps.push(body.0);
                self.states[body.1 as usize].eps.push(e);
                self.concat(cur, (s, e))
            }
            Some(mx) => {
                for _ in min..mx {
                    let body = self.clone_frag(f);
                    let opt = self.empty();
                    let s = self.alloc();
                    let e = self.alloc();
                    self.states[s as usize].eps.push(body.0);
                    self.states[s as usize].eps.push(opt.0);
                    self.states[body.1 as usize].eps.push(e);
                    self.states[opt.1 as usize].eps.push(e);
                    cur = self.concat(cur, (s, e));
                }
                cur
            }
        }
    }
}

struct GbnfParser<'a> {
    toks: &'a [CfgTok],
    pos: usize,
    rule_ids: &'a HashMap<String, u16>,
    b: &'a mut CfgBuilder,
}

impl<'a> GbnfParser<'a> {
    fn at_rule_start(&self) -> bool {
        matches!(
            (self.toks.get(self.pos), self.toks.get(self.pos + 1)),
            (Some(CfgTok::Ident(_)), Some(CfgTok::ColonColonEq))
        )
    }

    fn parse_alt(&mut self) -> Result<(u32, u32)> {
        let mut lhs = self.parse_seq()?;
        while matches!(self.toks.get(self.pos), Some(CfgTok::Pipe)) {
            self.pos += 1;
            let rhs = self.parse_seq()?;
            lhs = self.b.alt(lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_seq(&mut self) -> Result<(u32, u32)> {
        let mut cur = self.b.empty();
        while self.pos < self.toks.len() {
            if matches!(
                self.toks.get(self.pos),
                Some(CfgTok::Pipe | CfgTok::RParen)
            ) || self.at_rule_start()
            {
                break;
            }
            let item = self.parse_quantified()?;
            cur = self.b.concat(cur, item);
        }
        Ok(cur)
    }

    fn parse_quantified(&mut self) -> Result<(u32, u32)> {
        let frag = self.parse_atom()?;
        match self.toks.get(self.pos) {
            Some(CfgTok::Star) => {
                self.pos += 1;
                Ok(self.b.repeat(frag, 0, None))
            }
            Some(CfgTok::Plus) => {
                self.pos += 1;
                Ok(self.b.repeat(frag, 1, None))
            }
            Some(CfgTok::QMark) => {
                self.pos += 1;
                Ok(self.b.repeat(frag, 0, Some(1)))
            }
            Some(CfgTok::BraceQuant(mn, mx)) => {
                let (mn, mx) = (*mn, *mx);
                self.pos += 1;
                Ok(self.b.repeat(frag, mn, mx))
            }
            _ => Ok(frag),
        }
    }

    fn parse_atom(&mut self) -> Result<(u32, u32)> {
        match self.toks.get(self.pos).cloned() {
            Some(CfgTok::LParen) => {
                self.pos += 1;
                let inner = self.parse_alt()?;
                if !matches!(self.toks.get(self.pos), Some(CfgTok::RParen)) {
                    return Err(RinferError::InvalidArgument("unclosed '(' in GBNF grammar".into()));
                }
                self.pos += 1;
                Ok(inner)
            }
            Some(CfgTok::Lit(s)) => {
                self.pos += 1;
                if s.is_empty() {
                    Ok(self.b.empty())
                } else {
                    let mut cur = self.b.empty();
                    for ch in s.chars() {
                        let e = self.b.char_edge(CharMatcher::Literal(ch));
                        cur = self.b.concat(cur, e);
                    }
                    Ok(cur)
                }
            }
            Some(CfgTok::Class(cm)) => {
                self.pos += 1;
                Ok(self.b.char_edge(cm))
            }
            Some(CfgTok::Ident(name)) => {
                self.pos += 1;
                let &rid = self.rule_ids.get(&name).ok_or_else(|| {
                    RinferError::InvalidArgument(format!("undefined GBNF rule '{name}'"))
                })?;
                Ok(self.b.call_edge(rid))
            }
            _ => Err(RinferError::InvalidArgument("unexpected token in GBNF grammar".into())),
        }
    }
}

impl CompiledCfg {
    pub fn compile(src: &str) -> Result<Arc<Self>> {
        let toks = tokenize_gbnf(src)?;
        let mut rule_names: Vec<String> = Vec::new();
        let mut rule_ids: HashMap<String, u16> = HashMap::new();
        for i in 0..toks.len().saturating_sub(1) {
            if let (CfgTok::Ident(name), CfgTok::ColonColonEq) = (&toks[i], &toks[i + 1]) {
                if !rule_ids.contains_key(name) {
                    let id = rule_names.len() as u16;
                    rule_names.push(name.clone());
                    rule_ids.insert(name.clone(), id);
                }
            }
        }
        if rule_names.is_empty() {
            return Err(RinferError::InvalidArgument(
                "GBNF grammar must define at least one `rule ::= ...`".into(),
            ));
        }
        let root_rule = *rule_ids.get("root").unwrap_or(&0);
        let mut builder = CfgBuilder {
            states: Vec::new(),
            cur_rule: 0,
        };
        let mut rule_acc: Vec<Option<(u32, u32)>> = vec![None; rule_names.len()];
        let mut pos = 0usize;
        while pos < toks.len() {
            let (name, rid) = match (toks.get(pos), toks.get(pos + 1)) {
                (Some(CfgTok::Ident(n)), Some(CfgTok::ColonColonEq)) => (n.clone(), rule_ids[n]),
                _ => {
                    return Err(RinferError::InvalidArgument(
                        "expected `rule_name ::= expr` in GBNF grammar".into(),
                    ));
                }
            };
            pos += 2;
            builder.cur_rule = rid;
            let mut parser = GbnfParser {
                toks: &toks,
                pos,
                rule_ids: &rule_ids,
                b: &mut builder,
            };
            let frag = parser.parse_alt()?;
            pos = parser.pos;
            rule_acc[rid as usize] = Some(match rule_acc[rid as usize] {
                Some(prev) => builder.alt(prev, frag),
                None => frag,
            });
            let _ = name;
        }
        let rule_bounds = rule_acc
            .into_iter()
            .map(|r| r.unwrap_or_else(|| builder.empty()))
            .collect();
        Ok(Arc::new(Self {
            states: builder.states,
            rule_bounds,
            root_rule,
        }))
    }

    fn close_chart(&self, chart_idx: usize, charts: &[Vec<(u32, u32)>], seed: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
        let mut set: BTreeSet<(u32, u32)> = BTreeSet::new();
        let mut stack: Vec<(u32, u32)> = Vec::with_capacity(seed.len() * 2);
        for item in seed {
            if set.insert(item) {
                stack.push(item);
            }
        }
        let cur_u32 = chart_idx as u32;
        while let Some((st, origin)) = stack.pop() {
            let cs = &self.states[st as usize];
            for &nxt in &cs.eps {
                if set.insert((nxt, origin)) {
                    stack.push((nxt, origin));
                }
            }
            for &(callee, ret_st) in &cs.calls {
                let (c_start, c_acc) = self.rule_bounds[callee as usize];
                if set.insert((c_start, cur_u32)) {
                    stack.push((c_start, cur_u32));
                }
                if set.contains(&(c_acc, cur_u32)) && set.insert((ret_st, origin)) {
                    stack.push((ret_st, origin));
                }
            }
            let owner = cs.owner_rule;
            if st == self.rule_bounds[owner as usize].1 {
                let caller_chart: &[(u32, u32)] = if origin == cur_u32 {
                    // May reference already-discovered callers at same position
                    let cur_items: Vec<(u32, u32)> = set.iter().copied().collect();
                    for (cst, corig) in cur_items {
                        for &(callee, ret_st) in &self.states[cst as usize].calls {
                            if callee == owner && set.insert((ret_st, corig)) {
                                stack.push((ret_st, corig));
                            }
                        }
                    }
                    continue;
                } else {
                    &charts[origin as usize]
                };
                for &(cst, corig) in caller_chart {
                    for &(callee, ret_st) in &self.states[cst as usize].calls {
                        if callee == owner && set.insert((ret_st, corig)) {
                            stack.push((ret_st, corig));
                        }
                    }
                }
            }
        }
        set.into_iter().collect()
    }
}

#[derive(Debug, Clone)]
pub struct GrammarState {
    cfg: Arc<CompiledCfg>,
    charts: Vec<Vec<(u32, u32)>>,
}

impl GrammarState {
    pub fn new(cfg: Arc<CompiledCfg>) -> Self {
        let root_start = cfg.rule_bounds[cfg.root_rule as usize].0;
        let chart0 = cfg.close_chart(0, &[], vec![(root_start, 0)]);
        Self {
            cfg,
            charts: vec![chart0],
        }
    }

    pub fn is_complete(&self) -> bool {
        let root_acc = self.cfg.rule_bounds[self.cfg.root_rule as usize].1;
        self.charts
            .last()
            .is_some_and(|c| c.binary_search(&(root_acc, 0)).is_ok())
    }

    fn step_chart(&self, charts: &[Vec<(u32, u32)>], ch: char) -> Option<Vec<(u32, u32)>> {
        let last = charts.last()?;
        let mut seed = Vec::new();
        for &(st, origin) in last {
            for (m, dst) in &self.cfg.states[st as usize].chars {
                if m.matches(ch) {
                    seed.push((*dst, origin));
                }
            }
        }
        if seed.is_empty() {
            None
        } else {
            Some(self.cfg.close_chart(charts.len(), charts, seed))
        }
    }

    pub fn can_append(&self, piece: &str) -> bool {
        let mut temp = self.charts.clone();
        for ch in piece.chars() {
            let Some(next) = self.step_chart(&temp, ch) else {
                return false;
            };
            temp.push(next);
        }
        true
    }

    pub fn advance(&mut self, piece: &str) {
        for ch in piece.chars() {
            if let Some(next) = self.step_chart(&self.charts, ch) {
                self.charts.push(next);
            } else {
                break;
            }
        }
    }

    fn walk_trie(
        &self,
        charts: &mut Vec<Vec<(u32, u32)>>,
        trie: &[TrieNode],
        node_idx: usize,
        depth: usize,
        bits: &mut [u32],
        vocab_len: usize,
    ) {
        if depth > 0 {
            for &tid in &trie[node_idx].token_ids {
                if (tid as usize) < vocab_len {
                    bits[(tid as usize) >> 5] |= 1u32 << ((tid as usize) & 31);
                }
            }
        }
        for &(ch, child) in &trie[node_idx].children {
            if let Some(next_c) = self.step_chart(charts, ch) {
                charts.push(next_c);
                self.walk_trie(charts, trie, child as usize, depth + 1, bits, vocab_len);
                charts.pop();
            }
        }
    }

    pub fn compute_bitmask(&self, vocab: &VocabTokenTable, eos_ids: &[u32]) -> Vec<u32> {
        let v_len = vocab.pieces.len();
        let words = v_len.div_ceil(32);
        let mut bits = vec![0u32; words];
        if !vocab.trie.is_empty() {
            let mut work = self.charts.clone();
            self.walk_trie(&mut work, &vocab.trie, 0, 0, &mut bits, v_len);
        }
        if self.is_complete() {
            for &eid in eos_ids {
                let idx = eid as usize;
                if idx < v_len {
                    bits[idx >> 5] |= 1u32 << (idx & 31);
                }
            }
        }
        if !bits.iter().any(|&w| w != 0) {
            bits.fill(!0u32);
        }
        bits
    }

    pub fn jump_forward_str(&self) -> Option<String> {
        let mut temp = self.charts.clone();
        let mut out = String::new();
        let root_acc = self.cfg.rule_bounds[self.cfg.root_rule as usize].1;
        for _ in 0..64 {
            let last = temp.last()?;
            if last.binary_search(&(root_acc, 0)).is_ok() {
                break;
            }
            let mut forced_char: Option<char> = None;
            let mut ambiguous = false;
            for &(st, _) in last {
                for (m, _) in &self.cfg.states[st as usize].chars {
                    match m {
                        CharMatcher::Literal(c) => match forced_char {
                            None => forced_char = Some(*c),
                            Some(prev) if prev == *c => {}
                            _ => {
                                ambiguous = true;
                                break;
                            }
                        },
                        _ => {
                            ambiguous = true;
                            break;
                        }
                    }
                }
                if ambiguous {
                    break;
                }
            }
            if ambiguous {
                break;
            }
            let Some(ch) = forced_char else {
                break;
            };
            let Some(nxt) = self.step_chart(&temp, ch) else {
                break;
            };
            out.push(ch);
            temp.push(nxt);
        }
        if out.len() >= 2 {
            Some(out)
        } else {
            None
        }
    }
}

/// Choice constraint matching one exact string from `choices`.
#[derive(Debug, Clone)]
pub struct ChoiceConstraint {
    choices: Vec<String>,
}

impl ChoiceConstraint {
    pub fn new(choices: Vec<String>) -> Self {
        Self { choices }
    }
}

#[derive(Debug, Clone)]
pub enum GuidedConstraint {
    Dfa(Arc<CompiledDfa>),
    Regex(RegexNfa),
    Choice(ChoiceConstraint),
    Grammar(Arc<CompiledCfg>),
}

impl GuidedConstraint {
    pub fn from_json_schema(schema: Option<&serde_json::Value>) -> Result<Self> {
        let re = match schema {
            Some(s) if s.is_object() && !s.as_object().unwrap().is_empty() => {
                json_schema_to_regex(s)
            }
            _ => json_schema_to_regex(&serde_json::json!({ "type": "object" })),
        };
        Self::from_regex(&re)
    }

    pub fn from_regex(pattern: &str) -> Result<Self> {
        let nfa = RegexNfa::compile(pattern)?;
        if let Some(dfa) = nfa.compile_dfa() {
            Ok(Self::Dfa(dfa))
        } else {
            Ok(Self::Regex(nfa))
        }
    }

    pub fn from_choices(choices: Vec<String>) -> Result<Self> {
        if choices.is_empty() {
            return Err(RinferError::InvalidArgument(
                "guided_choice must be non-empty".into(),
            ));
        }
        Ok(Self::Choice(ChoiceConstraint::new(choices)))
    }

    pub fn from_grammar(grammar: &str) -> Result<Self> {
        Ok(Self::Grammar(CompiledCfg::compile(grammar)?))
    }
}

/// Active decoding state for a guided request.
#[derive(Debug, Clone)]
pub enum GuidedState {
    Dfa {
        dfa: Arc<CompiledDfa>,
        state: u32,
    },
    Regex {
        nfa: RegexNfa,
        active: Vec<usize>,
    },
    Choice {
        choices: Vec<String>,
        accumulated: String,
    },
    Grammar(GrammarState),
}

impl GuidedState {
    pub fn new(c: &GuidedConstraint) -> Self {
        match c {
            GuidedConstraint::Dfa(dfa) => Self::Dfa {
                dfa: Arc::clone(dfa),
                state: dfa.start,
            },
            GuidedConstraint::Regex(nfa) => Self::Regex {
                nfa: nfa.clone(),
                active: nfa.start_states(),
            },
            GuidedConstraint::Choice(ch) => Self::Choice {
                choices: ch.choices.clone(),
                accumulated: String::new(),
            },
            GuidedConstraint::Grammar(cfg) => Self::Grammar(GrammarState::new(Arc::clone(cfg))),
        }
    }

    pub fn is_complete(&self) -> bool {
        match self {
            GuidedState::Dfa { dfa, state } => dfa.accepting[*state as usize],
            GuidedState::Regex { nfa, active } => nfa.is_accepting(active),
            GuidedState::Choice {
                choices,
                accumulated,
            } => choices.iter().any(|c| c == accumulated),
            GuidedState::Grammar(g) => g.is_complete(),
        }
    }

    pub fn can_append(&self, piece: &str) -> bool {
        if piece.is_empty() {
            return self.is_complete();
        }
        match self {
            GuidedState::Dfa { dfa, state } => dfa.advance_str(*state, piece).is_some(),
            GuidedState::Regex { nfa, active } => nfa.advance_str(active, piece).is_some(),
            GuidedState::Choice {
                choices,
                accumulated,
            } => {
                let mut cand = String::with_capacity(accumulated.len() + piece.len());
                cand.push_str(accumulated);
                cand.push_str(piece);
                choices.iter().any(|c| c.starts_with(&cand))
            }
            GuidedState::Grammar(g) => g.can_append(piece),
        }
    }

    pub fn advance(&mut self, piece: &str) {
        match self {
            GuidedState::Dfa { dfa, state } => {
                if let Some(next) = dfa.advance_str(*state, piece) {
                    *state = next;
                }
            }
            GuidedState::Regex { nfa, active } => {
                if let Some(next) = nfa.advance_str(active, piece) {
                    *active = next;
                }
            }
            GuidedState::Choice { accumulated, .. } => {
                accumulated.push_str(piece);
            }
            GuidedState::Grammar(g) => g.advance(piece),
        }
    }

    /// Returns a forced deterministic literal suffix (`len >= 2`) if only one character
    /// continuation exists before branching or completion.
    pub fn jump_forward_str(&self) -> Option<String> {
        match self {
            GuidedState::Dfa { dfa, state } => dfa.jump_forward_str(*state),
            GuidedState::Regex { .. } => None,
            GuidedState::Choice {
                choices,
                accumulated,
            } => {
                let matches: Vec<&str> = choices
                    .iter()
                    .filter_map(|c| c.strip_prefix(accumulated.as_str()))
                    .collect();
                if matches.is_empty() || matches.iter().any(|r| r.is_empty()) {
                    return None;
                }
                let mut out = String::new();
                let mut offset = 0usize;
                loop {
                    let mut ch_opt: Option<char> = None;
                    let mut same = true;
                    for &m in &matches {
                        let Some(c) = m[offset..].chars().next() else {
                            same = false;
                            break;
                        };
                        match ch_opt {
                            None => ch_opt = Some(c),
                            Some(prev) if prev == c => {}
                            _ => {
                                same = false;
                                break;
                            }
                        }
                    }
                    if !same {
                        break;
                    }
                    let c = ch_opt?;
                    out.push(c);
                    offset += c.len_utf8();
                    if matches.iter().any(|m| m.len() == offset) {
                        break;
                    }
                }
                if out.len() >= 2 {
                    Some(out)
                } else {
                    None
                }
            }
            GuidedState::Grammar(g) => g.jump_forward_str(),
        }
    }

    /// Computes packed `[ceil(V / 32)]` U32 allowed-token bitmask (bit `v` = 1 iff token `v` valid).
    pub fn compute_bitmask(&self, vocab: &VocabTokenTable, eos_ids: &[u32]) -> Vec<u32> {
        match self {
            GuidedState::Dfa { dfa, state } => {
                let cached = dfa.compute_bitmask(*state, vocab, eos_ids);
                (*cached).clone()
            }
            GuidedState::Grammar(g) => g.compute_bitmask(vocab, eos_ids),
            GuidedState::Regex { .. } | GuidedState::Choice { .. } => {
                let v_len = vocab.pieces.len();
                let words = v_len.div_ceil(32);
                let mut bits = vec![0u32; words];
                let mut any = false;
                match self {
                    GuidedState::Regex { nfa, active } => {
                        for (&ch, ids) in &vocab.by_first_char {
                            if nfa.allows_first_char(active, ch) {
                                for &tid in ids {
                                    let idx = tid as usize;
                                    if idx < v_len && nfa.advance_str(active, &vocab.pieces[idx]).is_some() {
                                        bits[idx >> 5] |= 1u32 << (idx & 31);
                                        any = true;
                                    }
                                }
                            }
                        }
                    }
                    GuidedState::Choice { choices, accumulated } => {
                        let mut valid_next: Vec<char> = Vec::new();
                        for ch in choices {
                            if let Some(rest) = ch.strip_prefix(accumulated.as_str()) {
                                if let Some(nc) = rest.chars().next() {
                                    if !valid_next.contains(&nc) {
                                        valid_next.push(nc);
                                    }
                                }
                            }
                        }
                        for nc in valid_next {
                            if let Some(ids) = vocab.by_first_char.get(&nc) {
                                for &tid in ids {
                                    let idx = tid as usize;
                                    if idx < v_len && self.can_append(&vocab.pieces[idx]) {
                                        bits[idx >> 5] |= 1u32 << (idx & 31);
                                        any = true;
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
                if self.is_complete() {
                    for &eid in eos_ids {
                        let idx = eid as usize;
                        if idx < v_len {
                            bits[idx >> 5] |= 1u32 << (idx & 31);
                            any = true;
                        }
                    }
                }
                if !any {
                    bits.fill(!0u32);
                }
                bits
            }
        }
    }

    /// Masks logits in place so only grammar-valid tokens (and EOS if complete) remain finite.
    pub fn mask_logits(&self, logits: &mut [f32], vocab: &VocabTokenTable, eos_ids: &[u32]) {
        let mask = self.compute_bitmask(vocab, eos_ids);
        let n = logits.len().min(vocab.pieces.len());
        for (i, slot) in logits[..n].iter_mut().enumerate() {
            if ((mask[i >> 5] >> (i & 31)) & 1) == 0 {
                *slot = f32::NEG_INFINITY;
            }
        }
    }
}

/// Prefix-trie node over decoded vocabulary pieces for O(reachable prefix) bitmask construction.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TrieNode {
    pub children: Vec<(char, u32)>,
    pub token_ids: Vec<u32>,
}

/// Precomputed `token_id -> decoded piece` lookup, `first_char` index, and `VocabTrie`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VocabTokenTable {
    pub pieces: Vec<String>,
    pub by_first_char: HashMap<char, Vec<u32>>,
    pub trie: Vec<TrieNode>,
}

impl VocabTokenTable {
    pub fn build(vocab_size: usize, decode_one: impl Fn(u32) -> String) -> Self {
        let mut pieces = Vec::with_capacity(vocab_size);
        let mut by_first_char: HashMap<char, Vec<u32>> = HashMap::new();
        let mut trie = vec![TrieNode::default()];
        for id in 0..vocab_size {
            let s = decode_one(id as u32);
            if let Some(first) = s.chars().next() {
                by_first_char.entry(first).or_default().push(id as u32);
            }
            let mut node = 0usize;
            for ch in s.chars() {
                let next_idx = if let Some(&(_, ci)) = trie[node].children.iter().find(|&&(c, _)| c == ch) {
                    ci as usize
                } else {
                    let ci = trie.len() as u32;
                    trie.push(TrieNode::default());
                    trie[node].children.push((ch, ci));
                    ci as usize
                };
                node = next_idx;
            }
            trie[node].token_ids.push(id as u32);
            pieces.push(s);
        }
        Self {
            pieces,
            by_first_char,
            trie,
        }
    }
}
