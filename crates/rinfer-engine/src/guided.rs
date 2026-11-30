use rinfer_core::{Result, RinferError};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};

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
        "integer" => JSON_INT.to_string(),
        "number" => JSON_NUM.to_string(),
        "boolean" => JSON_BOOL.to_string(),
        "null" => JSON_NULL.to_string(),
        "array" => {
            let item_re = node
                .get("items")
                .map(|it| compile_schema_node(root, it, depth.saturating_sub(1)))
                .unwrap_or_else(|| json_any_value(depth.saturating_sub(1)));
            format!(r#"\[{WS}({item_re}({WS},{WS}{item_re})*{WS})?\]"#)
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
                    let mut fields: Vec<String> = Vec::with_capacity(map.len());
                    // Deterministic field ordering: required first (as listed), then remaining alphabetically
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

                    for k in keys {
                        let sub_re = compile_schema_node(root, &map[&k], depth.saturating_sub(1));
                        let key_lit = escape_regex_literal(&serde_json::to_string(&k).unwrap());
                        fields.push(format!("{key_lit}{WS}:{WS}{sub_re}"));
                    }
                    let sep = format!("{WS},{WS}");
                    return format!(r#"\{{{WS}{}{WS}\}}"#, fields.join(&sep));
                }
            }
            let val_re = json_any_value(depth.saturating_sub(1));
            let kv = format!(r#"{JSON_STR}{WS}:{WS}{val_re}"#);
            format!(r#"\{{{WS}({kv}({WS},{WS}{kv})*{WS})?\}}"#)
        }
        _ => json_any_value(depth),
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
    Regex(RegexNfa),
    Choice(ChoiceConstraint),
}

impl GuidedConstraint {
    pub fn from_json_schema(schema: Option<&serde_json::Value>) -> Result<Self> {
        let re = match schema {
            Some(s) if s.is_object() && !s.as_object().unwrap().is_empty() => {
                json_schema_to_regex(s)
            }
            _ => json_schema_to_regex(&serde_json::json!({ "type": "object" })),
        };
        Ok(Self::Regex(RegexNfa::compile(&re)?))
    }

    pub fn from_regex(pattern: &str) -> Result<Self> {
        Ok(Self::Regex(RegexNfa::compile(pattern)?))
    }

    pub fn from_choices(choices: Vec<String>) -> Result<Self> {
        if choices.is_empty() {
            return Err(RinferError::InvalidArgument(
                "guided_choice must be non-empty".into(),
            ));
        }
        Ok(Self::Choice(ChoiceConstraint::new(choices)))
    }
}

/// Active decoding state for a guided request.
#[derive(Debug, Clone)]
pub enum GuidedState {
    Regex {
        nfa: RegexNfa,
        active: Vec<usize>,
    },
    Choice {
        choices: Vec<String>,
        accumulated: String,
    },
}

impl GuidedState {
    pub fn new(c: &GuidedConstraint) -> Self {
        match c {
            GuidedConstraint::Regex(nfa) => Self::Regex {
                nfa: nfa.clone(),
                active: nfa.start_states(),
            },
            GuidedConstraint::Choice(ch) => Self::Choice {
                choices: ch.choices.clone(),
                accumulated: String::new(),
            },
        }
    }

    pub fn is_complete(&self) -> bool {
        match self {
            GuidedState::Regex { nfa, active } => nfa.is_accepting(active),
            GuidedState::Choice {
                choices,
                accumulated,
            } => choices.iter().any(|c| c == accumulated),
        }
    }

    pub fn can_append(&self, piece: &str) -> bool {
        if piece.is_empty() {
            return self.is_complete();
        }
        match self {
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
        }
    }

    pub fn advance(&mut self, piece: &str) {
        match self {
            GuidedState::Regex { nfa, active } => {
                if let Some(next) = nfa.advance_str(active, piece) {
                    *active = next;
                }
            }
            GuidedState::Choice { accumulated, .. } => {
                accumulated.push_str(piece);
            }
        }
    }

    /// Masks logits in place so only grammar-valid tokens (and EOS if complete) remain finite.
    pub fn mask_logits(&self, logits: &mut [f32], vocab: &VocabTokenTable, eos_ids: &[u32]) {
        let complete = self.is_complete();
        let mut allowed_ids: Vec<u32> = Vec::new();

        match self {
            GuidedState::Regex { nfa, active } => {
                for (&ch, ids) in &vocab.by_first_char {
                    if nfa.allows_first_char(active, ch) {
                        for &tid in ids {
                            if (tid as usize) < logits.len() {
                                let piece = &vocab.pieces[tid as usize];
                                if nfa.advance_str(active, piece).is_some() {
                                    allowed_ids.push(tid);
                                }
                            }
                        }
                    }
                }
            }
            GuidedState::Choice {
                choices,
                accumulated,
            } => {
                let mut valid_next_chars: Vec<char> = Vec::new();
                for ch in choices {
                    if let Some(rest) = ch.strip_prefix(accumulated.as_str()) {
                        if let Some(nc) = rest.chars().next() {
                            if !valid_next_chars.contains(&nc) {
                                valid_next_chars.push(nc);
                            }
                        }
                    }
                }
                for nc in valid_next_chars {
                    if let Some(ids) = vocab.by_first_char.get(&nc) {
                        for &tid in ids {
                            if (tid as usize) < logits.len() {
                                let piece = &vocab.pieces[tid as usize];
                                if self.can_append(piece) {
                                    allowed_ids.push(tid);
                                }
                            }
                        }
                    }
                }
            }
        }

        if complete {
            for &eid in eos_ids {
                if (eid as usize) < logits.len() {
                    allowed_ids.push(eid);
                }
            }
        }

        if allowed_ids.is_empty() {
            // Preserve EOS or highest logit rather than producing NaN
            return;
        }

        let mut masked = vec![f32::NEG_INFINITY; logits.len()];
        for &id in &allowed_ids {
            masked[id as usize] = logits[id as usize];
        }
        logits.copy_from_slice(&masked);
    }
}

/// Precomputed `token_id -> decoded piece` lookup + `first_char` index for fast exact logit masking.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VocabTokenTable {
    pub pieces: Vec<String>,
    pub by_first_char: HashMap<char, Vec<u32>>,
}

impl VocabTokenTable {
    pub fn build(vocab_size: usize, decode_one: impl Fn(u32) -> String) -> Self {
        let mut pieces = Vec::with_capacity(vocab_size);
        let mut by_first_char: HashMap<char, Vec<u32>> = HashMap::new();
        for id in 0..vocab_size {
            let s = decode_one(id as u32);
            if let Some(first) = s.chars().next() {
                by_first_char.entry(first).or_default().push(id as u32);
            }
            pieces.push(s);
        }
        Self {
            pieces,
            by_first_char,
        }
    }
}
