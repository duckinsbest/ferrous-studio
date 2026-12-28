//! safetensors inspection for the Demucs checkpoint.
//!
//! `fs-demucs` needs exactly one thing from this crate: a way to look at a
//! `.safetensors` file *before* it is mapped, and answer "is this actually an
//! HTDemucs state dict, or is it a truncated download / a renamed file / a
//! hostile blob with a header that claims a million tensors?".
//!
//! Nothing here depends on `fs-demucs`, and nothing here parses tensor data.
//! The file format is: an 8-byte little-endian header length, a JSON object
//! describing every tensor, then the raw buffers. Every field of that JSON is
//! bounds-checked against the real file size, the header length is capped, the
//! tensor count is capped, and the JSON parser refuses to recurse past
//! [`MAX_JSON_DEPTH`] so a crafted file cannot blow the stack.
//!
//! # The expected layout
//!
//! HTDemucs stores its weights under seven top-level groups:
//! `encoder`, `decoder`, `channel_attn`, `temporal`, `spectral`,
//! `channel_upsampler`, `channel_downsampler`. [`check_demucs_layout`] reports
//! a human-readable problem for each missing group, each unexpected dtype, and
//! any file size that cannot plausibly be a Demucs checkpoint.

use std::fs::File;
use std::io::Read;
use std::path::Path;

/// Largest JSON header this module will read, in bytes.
pub const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

/// Largest number of tensors accepted in one header.
pub const MAX_TENSORS: usize = 8192;

/// Largest nesting depth the JSON parser will follow.
pub const MAX_JSON_DEPTH: u32 = 32;

/// How many tensor names [`verify_safetensors`] keeps in the summary.
pub const MAX_SAMPLE_NAMES: usize = 10;

/// Below this much tensor data, a "Demucs checkpoint" is almost certainly a
/// stub, a failed download, or the wrong file.
pub const MIN_PLAUSIBLE_BYTES: u64 = 64 * 1024;

/// Above this much tensor data, the file is not a Demucs checkpoint.
pub const MAX_PLAUSIBLE_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// What a safetensors header says about the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightSummary {
    /// Number of tensors described by the header.
    pub tensors: usize,
    /// Size of the tensor data region in bytes (file length minus header).
    pub bytes: u64,
    /// dtype → tensor count, sorted by dtype name.
    pub dtypes: Vec<(String, usize)>,
    /// The first [`MAX_SAMPLE_NAMES`] tensors, as `(name, shape)`.
    pub sample_names: Vec<(String, Vec<usize>)>,
    /// Every tensor name, in header order.
    ///
    /// Kept in addition to [`WeightSummary::sample_names`] because the layout
    /// check has to see all seven Demucs groups, and those are spread over
    /// hundreds of tensors.
    pub names: Vec<String>,
}

/// Tensor groups an HTDemucs state dict must contain.
pub fn expected_demucs_tensors() -> Vec<&'static str> {
    vec![
        "encoder",
        "decoder",
        "channel_attn",
        "temporal",
        "spectral",
        "channel_upsampler",
        "channel_downsampler",
    ]
}

/// Parses a safetensors file and summarises its header.
///
/// Returns `Err` with a human-readable reason for every malformed, truncated,
/// or hostile file. No allocation happens before the corresponding bounds
/// check: a header that claims a 4 GiB JSON blob is rejected from the 8-byte
/// length alone.
pub fn verify_safetensors(path: &Path) -> Result<WeightSummary, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file_len = meta.len();
    if file_len < 8 {
        return Err(String::from(
            "file is shorter than the 8-byte header length",
        ));
    }

    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut len_bytes = [0u8; 8];
    file.read_exact(&mut len_bytes)
        .map_err(|e| format!("reading header length: {e}"))?;
    let header_len = u64::from_le_bytes(len_bytes);

    if header_len == 0 {
        return Err(String::from("header length is zero"));
    }
    if header_len > MAX_HEADER_BYTES {
        return Err(format!(
            "header length {header_len} exceeds the {MAX_HEADER_BYTES}-byte cap"
        ));
    }
    if header_len > file_len - 8 {
        return Err(format!(
            "header length {header_len} runs past the end of a {file_len}-byte file"
        ));
    }

    let mut header = vec![0u8; header_len as usize];
    file.read_exact(&mut header)
        .map_err(|e| format!("reading header: {e}"))?;
    let text =
        std::str::from_utf8(&header).map_err(|_| String::from("header is not valid UTF-8"))?;
    let json = parse_json(text)?;

    let entries = match json {
        Json::Object(entries) => entries,
        _ => return Err(String::from("header is not a JSON object")),
    };

    let data_bytes = file_len - 8 - header_len;
    let mut tensors = 0usize;
    let mut dtypes: Vec<(String, usize)> = Vec::new();
    let mut sample_names: Vec<(String, Vec<usize>)> = Vec::new();
    let mut names: Vec<String> = Vec::new();

    for (name, value) in entries {
        if name == "__metadata__" {
            continue;
        }
        tensors += 1;
        if tensors > MAX_TENSORS {
            return Err(format!(
                "tensor count exceeds the {MAX_TENSORS}-tensor cap (hostile or corrupt header)"
            ));
        }

        let fields = match value {
            Json::Object(f) => f,
            _ => return Err(format!("tensor `{name}` is not a JSON object")),
        };
        let dtype = fields
            .iter()
            .find(|(k, _)| k == "dtype")
            .and_then(|(_, v)| v.as_str())
            .ok_or_else(|| format!("tensor `{name}` has no string `dtype`"))?;
        let shape_json = fields
            .iter()
            .find(|(k, _)| k == "shape")
            .and_then(|(_, v)| v.as_array())
            .ok_or_else(|| format!("tensor `{name}` has no `shape` array"))?;
        let mut shape = Vec::with_capacity(shape_json.len());
        for dim in shape_json {
            let d = dim
                .as_f64()
                .ok_or_else(|| format!("tensor `{name}` has a non-numeric shape entry"))?;
            if !(0.0..=(u32::MAX as f64)).contains(&d) {
                return Err(format!("tensor `{name}` has an out-of-range dimension"));
            }
            shape.push(d as usize);
        }
        let offsets = fields
            .iter()
            .find(|(k, _)| k == "data_offsets")
            .and_then(|(_, v)| v.as_array())
            .ok_or_else(|| format!("tensor `{name}` has no `data_offsets` array"))?;
        if offsets.len() != 2 {
            return Err(format!("tensor `{name}` has a malformed `data_offsets`"));
        }
        let start = offsets[0]
            .as_f64()
            .ok_or_else(|| format!("tensor `{name}` has a non-numeric data offset"))?;
        let end = offsets[1]
            .as_f64()
            .ok_or_else(|| format!("tensor `{name}` has a non-numeric data offset"))?;
        if start < 0.0 || end < start || end > data_bytes as f64 {
            return Err(format!(
                "tensor `{name}` data offsets {start}..{end} fall outside the {data_bytes}-byte data region"
            ));
        }

        match dtypes.iter_mut().find(|(d, _)| d == dtype) {
            Some((_, count)) => *count += 1,
            None => dtypes.push((String::from(dtype), 1)),
        }
        if sample_names.len() < MAX_SAMPLE_NAMES {
            sample_names.push((name.clone(), shape));
        }
        names.push(name);
    }

    dtypes.sort_by(|a, b| a.0.cmp(&b.0));

    Ok(WeightSummary {
        tensors,
        bytes: data_bytes,
        dtypes,
        sample_names,
        names,
    })
}

/// Compares a summary against the shape of a real HTDemucs checkpoint.
///
/// Returns one human-readable problem per issue; an empty vector means the file
/// looks like a Demucs state dict.
pub fn check_demucs_layout(summary: &WeightSummary) -> Vec<String> {
    let mut problems = Vec::new();

    if summary.tensors == 0 {
        problems.push(String::from("checkpoint contains no tensors"));
    }

    for prefix in expected_demucs_tensors() {
        let dotted = format!("{prefix}.");
        let present = summary
            .names
            .iter()
            .any(|n| n == prefix || n.starts_with(&dotted));
        if !present {
            problems.push(format!("missing tensor group `{prefix}`"));
        }
    }

    let allowed = ["F32", "F16", "BF16"];
    for (dtype, count) in &summary.dtypes {
        if !allowed.contains(&dtype.as_str()) {
            problems.push(format!(
                "unexpected dtype `{dtype}` on {count} tensor(s); Demucs checkpoints are F32, F16 or BF16"
            ));
        }
    }

    if summary.bytes == 0 {
        problems.push(String::from("checkpoint carries no tensor data"));
    } else if summary.bytes < MIN_PLAUSIBLE_BYTES {
        problems.push(format!(
            "suspiciously small: only {} bytes of tensor data",
            summary.bytes
        ));
    } else if summary.bytes > MAX_PLAUSIBLE_BYTES {
        problems.push(format!(
            "suspiciously large: {} bytes of tensor data",
            summary.bytes
        ));
    }

    problems
}

/* ─────────────────────────── minimal JSON ─────────────────────────── */

#[derive(Debug, Clone, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Number(f64),
    Str(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[Json]> {
        match self {
            Json::Array(v) => Some(v),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Number(n) => Some(*n),
            _ => None,
        }
    }
}

fn parse_json(text: &str) -> Result<Json, String> {
    let mut p = Parser {
        bytes: text.as_bytes(),
        pos: 0,
    };
    let value = p.value(0)?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(format!("trailing bytes at offset {}", p.pos));
    }
    Ok(value)
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn expect(&mut self, want: u8) -> Result<(), String> {
        match self.bump() {
            Some(b) if b == want => Ok(()),
            Some(b) => Err(format!(
                "expected `{}` at offset {}, found 0x{b:02x}",
                want as char,
                self.pos - 1
            )),
            None => Err(String::from("unexpected end of JSON")),
        }
    }

    fn value(&mut self, depth: u32) -> Result<Json, String> {
        if depth > MAX_JSON_DEPTH {
            return Err(format!("JSON nesting deeper than {MAX_JSON_DEPTH}"));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b't') => {
                self.literal("true")?;
                Ok(Json::Bool(true))
            }
            Some(b'f') => {
                self.literal("false")?;
                Ok(Json::Bool(false))
            }
            Some(b'n') => {
                self.literal("null")?;
                Ok(Json::Null)
            }
            Some(b'-') | Some(b'0'..=b'9') => Ok(Json::Number(self.number()?)),
            Some(b) => Err(format!("unexpected byte 0x{b:02x} at offset {}", self.pos)),
            None => Err(String::from("unexpected end of JSON")),
        }
    }

    fn literal(&mut self, lit: &str) -> Result<(), String> {
        if self.bytes[self.pos..].starts_with(lit.as_bytes()) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!("expected `{lit}` at offset {}", self.pos))
        }
    }

    fn number(&mut self) -> Result<f64, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e') | Some(b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+') | Some(b'-')) {
                self.pos += 1;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| String::from("invalid number"))?;
        slice
            .parse::<f64>()
            .map_err(|_| format!("invalid number `{slice}` at offset {start}"))
    }

    fn string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out: Vec<u8> = Vec::new();
        loop {
            match self.bump() {
                None => return Err(String::from("unterminated JSON string")),
                Some(b'"') => break,
                Some(b'\\') => {
                    let esc = self
                        .bump()
                        .ok_or_else(|| String::from("unterminated escape"))?;
                    match esc {
                        b'"' => out.push(b'"'),
                        b'\\' => out.push(b'\\'),
                        b'/' => out.push(b'/'),
                        b'b' => out.push(0x08),
                        b'f' => out.push(0x0c),
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'u' => {
                            let hi = self.hex4()?;
                            let ch = if (0xd800..=0xdbff).contains(&hi) {
                                // High surrogate: expect a paired low surrogate.
                                if self.peek() == Some(b'\\') {
                                    let save = self.pos;
                                    self.pos += 1;
                                    if self.peek() == Some(b'u') {
                                        self.pos += 1;
                                        let lo = self.hex4()?;
                                        if (0xdc00..=0xdfff).contains(&lo) {
                                            let c =
                                                0x1_0000 + ((hi - 0xd800) << 10) + (lo - 0xdc00);
                                            char::from_u32(c).unwrap_or('\u{fffd}')
                                        } else {
                                            '\u{fffd}'
                                        }
                                    } else {
                                        self.pos = save;
                                        '\u{fffd}'
                                    }
                                } else {
                                    '\u{fffd}'
                                }
                            } else {
                                char::from_u32(hi).unwrap_or('\u{fffd}')
                            };
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                        other => {
                            return Err(format!("invalid escape `\\{}`", other as char));
                        }
                    }
                }
                Some(b) => out.push(b),
            }
        }
        String::from_utf8(out).map_err(|_| String::from("string is not valid UTF-8"))
    }

    fn hex4(&mut self) -> Result<u32, String> {
        let mut v = 0u32;
        for _ in 0..4 {
            let b = self
                .bump()
                .ok_or_else(|| String::from("truncated \\u escape"))?;
            let digit = match b {
                b'0'..=b'9' => (b - b'0') as u32,
                b'a'..=b'f' => (b - b'a' + 10) as u32,
                b'A'..=b'F' => (b - b'A' + 10) as u32,
                _ => return Err(String::from("invalid hex digit in \\u escape")),
            };
            v = v * 16 + digit;
        }
        Ok(v)
    }

    fn array(&mut self, depth: u32) -> Result<Json, String> {
        self.expect(b'[')?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Json::Array(items));
        }
        loop {
            items.push(self.value(depth + 1)?);
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b']') => break,
                _ => return Err(format!("expected `,` or `]` at offset {}", self.pos)),
            }
        }
        Ok(Json::Array(items))
    }

    fn object(&mut self, depth: u32) -> Result<Json, String> {
        self.expect(b'{')?;
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Json::Object(entries));
        }
        loop {
            self.skip_ws();
            let key = self.string()?;
            self.skip_ws();
            self.expect(b':')?;
            let value = self.value(depth + 1)?;
            entries.push((key, value));
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b'}') => break,
                _ => return Err(format!("expected `,` or `}}` at offset {}", self.pos)),
            }
        }
        Ok(Json::Object(entries))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn write_case(header: &str, data_len: usize) -> PathBuf {
        let dir = PathBuf::from("/tmp/opencode");
        let _ = std::fs::create_dir_all(&dir);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let path = dir.join(format!(
            "fs-sandbox-weights-{}-{n}.safetensors",
            std::process::id()
        ));
        let mut f = File::create(&path).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(header.as_bytes()).unwrap();
        f.write_all(&vec![0u8; data_len]).unwrap();
        f.flush().unwrap();
        path
    }

    fn tensor_entry(dtype: &str, shape: &[usize], start: usize, end: usize) -> String {
        let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        format!(
            "{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
            dims.join(",")
        )
    }

    /// Builds a plausible Demucs header: all seven groups, F32, valid offsets.
    fn demucs_header(data_len: usize, dtype: &str) -> String {
        let groups = expected_demucs_tensors();
        let mut parts: Vec<String> = Vec::new();
        let per_group = 4;
        let mut offset = 0usize;
        let step = data_len / (groups.len() * per_group);
        for group in &groups {
            for i in 0..per_group {
                let end = (offset + step).min(data_len);
                parts.push(format!(
                    "\"{group}.layer{i}.weight\":{}",
                    tensor_entry(dtype, &[8, 8], offset, end)
                ));
                offset = end;
            }
        }
        format!("{{{}}}", parts.join(","))
    }

    #[test]
    fn valid_demucs_header_has_no_problems() {
        let data_len = 128 * 1024;
        let header = demucs_header(data_len, "F32");
        let path = write_case(&header, data_len);
        let summary = verify_safetensors(&path).unwrap();
        assert_eq!(summary.tensors, 28);
        assert_eq!(summary.bytes, data_len as u64);
        assert_eq!(summary.dtypes, vec![(String::from("F32"), 28)]);
        assert_eq!(summary.sample_names.len(), MAX_SAMPLE_NAMES);
        assert_eq!(summary.names.len(), 28);
        assert_eq!(
            summary.sample_names[0].0,
            String::from("encoder.layer0.weight")
        );
        assert_eq!(summary.sample_names[0].1, vec![8, 8]);
        let problems = check_demucs_layout(&summary);
        assert!(problems.is_empty(), "unexpected problems: {problems:?}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn truncated_file_is_rejected() {
        let dir = PathBuf::from("/tmp/opencode");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join(format!("fs-sandbox-truncated-{}.st", std::process::id()));
        std::fs::write(&path, [0u8; 4]).unwrap();
        let err = verify_safetensors(&path).unwrap_err();
        assert!(err.contains("shorter than"), "got: {err}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn header_longer_than_file_is_rejected() {
        let dir = PathBuf::from("/tmp/opencode");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join(format!("fs-sandbox-pastend-{}.st", std::process::id()));
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&1000u64.to_le_bytes());
        bytes.extend_from_slice(&[b' '; 16]);
        std::fs::write(&path, bytes).unwrap();
        let err = verify_safetensors(&path).unwrap_err();
        assert!(err.contains("runs past the end"), "got: {err}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn hostile_header_length_is_rejected_without_allocating() {
        let dir = PathBuf::from("/tmp/opencode");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join(format!("fs-sandbox-hugehdr-{}.st", std::process::id()));
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&u64::MAX.to_le_bytes());
        bytes.extend_from_slice(&[0u8; 64]);
        std::fs::write(&path, bytes).unwrap();
        let err = verify_safetensors(&path).unwrap_err();
        assert!(err.contains("exceeds the"), "got: {err}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn zero_header_length_is_rejected() {
        let dir = PathBuf::from("/tmp/opencode");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join(format!("fs-sandbox-zerohdr-{}.st", std::process::id()));
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&[0u8; 8]);
        std::fs::write(&path, bytes).unwrap();
        let err = verify_safetensors(&path).unwrap_err();
        assert!(err.contains("zero"), "got: {err}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn hostile_tensor_count_is_rejected() {
        let mut parts: Vec<String> = Vec::new();
        for i in 0..(MAX_TENSORS + 8) {
            parts.push(format!("\"t{i}\":{}", tensor_entry("F32", &[1], 0, 0)));
        }
        let header = format!("{{{}}}", parts.join(","));
        let path = write_case(&header, 8);
        let err = verify_safetensors(&path).unwrap_err();
        assert!(err.contains("tensor count exceeds"), "got: {err}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn wrong_dtype_is_reported() {
        let data_len = 128 * 1024;
        let header = demucs_header(data_len, "F64");
        let path = write_case(&header, data_len);
        let summary = verify_safetensors(&path).unwrap();
        assert_eq!(summary.dtypes, vec![(String::from("F64"), 28)]);
        let problems = check_demucs_layout(&summary);
        assert!(
            problems.iter().any(|p| p.contains("F64")),
            "got: {problems:?}"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn missing_groups_are_reported() {
        let data_len = 64 * 1024;
        let header = format!(
            "{{\"encoder.0.weight\":{}}}",
            tensor_entry("F32", &[4], 0, data_len)
        );
        let path = write_case(&header, data_len);
        let summary = verify_safetensors(&path).unwrap();
        assert_eq!(summary.tensors, 1);
        let problems = check_demucs_layout(&summary);
        for group in expected_demucs_tensors() {
            if group == "encoder" {
                assert!(!problems.iter().any(|p| p.contains("`encoder`")));
            } else {
                assert!(
                    problems.iter().any(|p| p.contains(group)),
                    "missing report for {group}: {problems:?}"
                );
            }
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn offsets_outside_data_region_are_rejected() {
        let header = format!(
            "{{\"encoder.0.weight\":{}}}",
            tensor_entry("F32", &[4], 0, 4096)
        );
        let path = write_case(&header, 16);
        let err = verify_safetensors(&path).unwrap_err();
        assert!(err.contains("outside"), "got: {err}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn reversed_offsets_are_rejected() {
        let header = format!(
            "{{\"encoder.0.weight\":{}}}",
            tensor_entry("F32", &[4], 64, 32)
        );
        let path = write_case(&header, 128);
        assert!(verify_safetensors(&path).is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn non_json_header_is_rejected() {
        let path = write_case("not json at all", 16);
        assert!(verify_safetensors(&path).is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn json_array_header_is_rejected() {
        let path = write_case("[1,2,3]", 16);
        let err = verify_safetensors(&path).unwrap_err();
        assert!(err.contains("not a JSON object"), "got: {err}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn missing_fields_are_rejected() {
        let path = write_case("{\"encoder.0\":{\"dtype\":\"F32\"}}", 16);
        let err = verify_safetensors(&path).unwrap_err();
        assert!(err.contains("shape"), "got: {err}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn metadata_key_is_ignored() {
        let header = format!(
            "{{\"__metadata__\":{{\"format\":\"pt\"}},\"encoder.0.weight\":{}}}",
            tensor_entry("F32", &[2], 0, 8)
        );
        let path = write_case(&header, 8);
        let summary = verify_safetensors(&path).unwrap();
        assert_eq!(summary.tensors, 1);
        assert_eq!(summary.names, vec![String::from("encoder.0.weight")]);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn deep_nesting_is_rejected() {
        let header = format!("{}{}", "[".repeat(200), "]".repeat(200));
        let path = write_case(&header, 8);
        let err = verify_safetensors(&path).unwrap_err();
        assert!(err.contains("nesting"), "got: {err}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn tiny_checkpoint_is_flagged() {
        let data_len = 1024;
        let header = demucs_header(data_len, "F32");
        let path = write_case(&header, data_len);
        let summary = verify_safetensors(&path).unwrap();
        let problems = check_demucs_layout(&summary);
        assert!(
            problems.iter().any(|p| p.contains("small")),
            "got: {problems:?}"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn empty_checkpoint_is_flagged() {
        let path = write_case("{}", 128 * 1024);
        let summary = verify_safetensors(&path).unwrap();
        assert_eq!(summary.tensors, 0);
        let problems = check_demucs_layout(&summary);
        assert!(problems.iter().any(|p| p.contains("no tensors")));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn expected_groups_are_the_seven_demucs_prefixes() {
        let groups = expected_demucs_tensors();
        assert_eq!(groups.len(), 7);
        assert!(groups.contains(&"channel_attn"));
        assert!(groups.contains(&"channel_upsampler"));
        assert!(groups.contains(&"channel_downsampler"));
    }

    #[test]
    fn json_parser_handles_escapes_and_numbers() {
        let v = parse_json(r#"{"a":"x\"y\u00e9","b":-1.5e3,"c":[true,false,null]}"#).unwrap();
        match v {
            Json::Object(entries) => {
                assert_eq!(entries[0].0, "a");
                assert_eq!(entries[0].1.as_str().unwrap(), "x\"yé");
                assert_eq!(entries[1].1.as_f64().unwrap(), -1500.0);
                assert_eq!(entries[2].1.as_array().unwrap().len(), 3);
            }
            other => panic!("unexpected: {other:?}"),
        }
    }
}
