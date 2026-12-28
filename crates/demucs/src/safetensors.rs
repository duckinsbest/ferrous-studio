//! Reader for the `safetensors` weight format.
//!
//! The on-disk layout is:
//!
//! ```text
//! +---------------------+ 0
//! | u64 LE header length|
//! +---------------------+ 8
//! | JSON header         | (header_len bytes, UTF-8)
//! +---------------------+ 8 + header_len
//! | raw tensor data     |
//! +---------------------+
//! ```
//!
//! The JSON header maps a tensor name to `{dtype, shape, data_offsets}` where
//! `data_offsets` are `[begin, end)` byte offsets **relative to the start of
//! the data section**. One reserved key, `__metadata__`, holds a string map
//! and is skipped.
//!
//! Only `F32`, `F16` and `BF16` are accepted; the 16-bit types are widened to
//! `f32` on load because every kernel in this crate works in `f32`. Anything
//! else (integers, `F64`, `F8_*`) is rejected rather than silently reinterpreted.
//!
//! Every length, offset and element count is checked with saturating or
//! checked arithmetic before it is used, so a malformed file yields
//! [`LoadError`] and never a panic, an out-of-bounds read or a huge allocation.

use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::path::Path;

use fs_tensor::Tensor;

/// Number of bytes of the little-endian header-length prefix.
pub const HEADER_PREFIX: usize = 8;

/// Error produced while parsing a safetensors file.
///
/// Every variant carries enough context to point at the offending name or
/// offset; nothing is collapsed into a bare "parse error".
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadError {
    /// The file could not be read from disk.
    Io(String),
    /// The file is shorter than the 8-byte length prefix.
    TruncatedPrefix {
        /// Actual length of the input.
        len: usize,
    },
    /// The declared header length is impossible for the input.
    BadHeaderLength {
        /// Declared length.
        declared: usize,
        /// Bytes actually available after the prefix.
        available: usize,
    },
    /// The header bytes were not valid UTF-8.
    HeaderNotUtf8,
    /// The header was not the expected JSON object.
    HeaderSyntax(String),
    /// A tensor entry was missing a field or had the wrong JSON type.
    HeaderField {
        /// Tensor name the entry belongs to.
        name: String,
        /// Field that was wrong.
        field: &'static str,
    },
    /// The `dtype` string is not one this loader supports.
    UnsupportedDtype(String),
    /// A shape dimension or the element count overflowed `usize`.
    ShapeOverflow(String),
    /// The declared shape does not agree with the byte span it claims.
    SizeMismatch {
        /// Tensor name.
        name: String,
        /// Bytes implied by `shape * itemsize`.
        expected: usize,
        /// Bytes implied by `data_offsets`.
        got: usize,
    },
    /// `data_offsets` pointed outside the data section.
    OutOfBounds {
        /// Tensor name.
        name: String,
        /// Offset that was rejected.
        offset: usize,
        /// Length of the data section.
        data_len: usize,
    },
    /// `data_offsets` were not an ordered `[begin, end]` pair.
    BadOffsets(String),
    /// The same tensor name appeared twice.
    Duplicate(String),
    /// A tensor was requested that the file does not contain.
    Missing(String),
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::Io(e) => write!(f, "io error: {e}"),
            LoadError::TruncatedPrefix { len } => {
                write!(f, "file is {len} bytes, need at least {HEADER_PREFIX}")
            }
            LoadError::BadHeaderLength {
                declared,
                available,
            } => write!(
                f,
                "header length {declared} exceeds {available} bytes of remaining input"
            ),
            LoadError::HeaderNotUtf8 => write!(f, "header is not valid UTF-8"),
            LoadError::HeaderSyntax(m) => write!(f, "header JSON: {m}"),
            LoadError::HeaderField { name, field } => {
                write!(f, "tensor {name:?}: missing or malformed {field:?}")
            }
            LoadError::UnsupportedDtype(d) => write!(f, "unsupported dtype {d:?}"),
            LoadError::ShapeOverflow(n) => write!(f, "tensor {n:?}: shape overflows usize"),
            LoadError::SizeMismatch {
                name,
                expected,
                got,
            } => write!(
                f,
                "tensor {name:?}: shape needs {expected} bytes, data_offsets span {got}"
            ),
            LoadError::OutOfBounds {
                name,
                offset,
                data_len,
            } => write!(
                f,
                "tensor {name:?}: offset {offset} outside data section of {data_len} bytes"
            ),
            LoadError::BadOffsets(n) => write!(f, "tensor {n:?}: data_offsets not ordered"),
            LoadError::Duplicate(n) => write!(f, "tensor {n:?} appears twice"),
            LoadError::Missing(n) => write!(f, "no tensor named {n:?} in this checkpoint"),
        }
    }
}

impl std::error::Error for LoadError {}

/// A loaded checkpoint: tensor name to dense `f32` tensor.
///
/// Names are exactly the keys of the source state dict, so a PyTorch export
/// can be addressed without any renaming step. See
/// [`crate::htdemucs::expected_weight_names`] for the names the model asks for.
#[derive(Clone, Debug, Default)]
pub struct Weights {
    tensors: HashMap<String, Tensor>,
}

impl Weights {
    /// An empty checkpoint.
    pub fn new() -> Self {
        Self::default()
    }

    /// Read and parse a `.safetensors` file from disk.
    pub fn load(path: &Path) -> Result<Weights, LoadError> {
        let bytes =
            fs::read(path).map_err(|e| LoadError::Io(format!("{}: {e}", path.display())))?;
        Self::parse(&bytes)
    }

    /// Parse an in-memory `.safetensors` image.
    ///
    /// This is what [`Weights::load`] delegates to; it is public so callers can
    /// load from a memory-mapped buffer, a network response or a test fixture.
    pub fn parse(bytes: &[u8]) -> Result<Weights, LoadError> {
        if bytes.len() < HEADER_PREFIX {
            return Err(LoadError::TruncatedPrefix { len: bytes.len() });
        }
        let mut len_bytes = [0u8; 8];
        len_bytes.copy_from_slice(&bytes[..HEADER_PREFIX]);
        let header_len_u64 = u64::from_le_bytes(len_bytes);
        let available = bytes.len() - HEADER_PREFIX;
        // Reject absurd lengths before converting, so a 32-bit host cannot wrap.
        if header_len_u64 > available as u64 {
            return Err(LoadError::BadHeaderLength {
                declared: usize::try_from(header_len_u64).unwrap_or(usize::MAX),
                available,
            });
        }
        let header_len = header_len_u64 as usize;
        let header_bytes = &bytes[HEADER_PREFIX..HEADER_PREFIX + header_len];
        let header_str = std::str::from_utf8(header_bytes).map_err(|_| LoadError::HeaderNotUtf8)?;
        let data = &bytes[HEADER_PREFIX + header_len..];

        let json = json::parse(header_str).map_err(LoadError::HeaderSyntax)?;
        let entries = match json {
            json::Json::Obj(e) => e,
            _ => return Err(LoadError::HeaderSyntax("header is not an object".into())),
        };

        let mut tensors = HashMap::with_capacity(entries.len());
        for (name, value) in entries {
            if name == "__metadata__" {
                continue;
            }
            let t = decode_entry(&name, &value, data)?;
            if tensors.insert(name.clone(), t).is_some() {
                return Err(LoadError::Duplicate(name));
            }
        }
        Ok(Weights { tensors })
    }

    /// Build a checkpoint from an explicit list of `(name, tensor)` pairs.
    ///
    /// Later duplicates overwrite earlier ones, which makes it convenient to
    /// overlay a partial fine-tune on top of a base set.
    pub fn from_tensors<I>(items: I) -> Weights
    where
        I: IntoIterator<Item = (String, Tensor)>,
    {
        Weights {
            tensors: items.into_iter().collect(),
        }
    }

    /// Borrow a tensor by exact name.
    pub fn get(&self, name: &str) -> Option<&Tensor> {
        self.tensors.get(name)
    }

    /// Every tensor name, sorted, so output is deterministic.
    pub fn names(&self) -> Vec<&str> {
        let mut v: Vec<&str> = self.tensors.keys().map(String::as_str).collect();
        v.sort_unstable();
        v
    }

    /// Number of tensors held.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// True when no tensors are held.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Borrow a tensor, or fail with [`LoadError::Missing`] naming it.
    ///
    /// Model code uses this instead of `get(..).unwrap()` so a missing key is a
    /// typed error rather than a panic.
    pub fn require(&self, name: &str) -> Result<&Tensor, LoadError> {
        self.get(name)
            .ok_or_else(|| LoadError::Missing(name.to_string()))
    }

    /// Insert or replace a tensor.
    pub fn insert(&mut self, name: impl Into<String>, tensor: Tensor) {
        self.tensors.insert(name.into(), tensor);
    }
}

/// Number of bytes one element of `dtype` occupies, or `None` if unsupported.
fn itemsize(dtype: &str) -> Option<usize> {
    match dtype {
        "F32" => Some(4),
        "F16" | "BF16" => Some(2),
        _ => None,
    }
}

fn decode_entry(name: &str, value: &json::Json, data: &[u8]) -> Result<Tensor, LoadError> {
    let obj = match value {
        json::Json::Obj(o) => o,
        _ => {
            return Err(LoadError::HeaderField {
                name: name.to_string(),
                field: "entry",
            })
        }
    };
    let mut dtype: Option<&str> = None;
    let mut shape: Option<Vec<usize>> = None;
    let mut offsets: Option<(usize, usize)> = None;

    for (k, v) in obj {
        match k.as_str() {
            "dtype" => match v {
                json::Json::Str(s) => dtype = Some(s.as_str()),
                _ => {
                    return Err(LoadError::HeaderField {
                        name: name.to_string(),
                        field: "dtype",
                    })
                }
            },
            "shape" => {
                let arr = match v {
                    json::Json::Arr(a) => a,
                    _ => {
                        return Err(LoadError::HeaderField {
                            name: name.to_string(),
                            field: "shape",
                        })
                    }
                };
                let mut dims = Vec::with_capacity(arr.len());
                for d in arr {
                    let f = match d {
                        json::Json::Num(n) => *n,
                        _ => {
                            return Err(LoadError::HeaderField {
                                name: name.to_string(),
                                field: "shape",
                            })
                        }
                    };
                    if !(f.is_finite() && f >= 0.0 && f.fract() == 0.0 && f <= usize::MAX as f64) {
                        return Err(LoadError::ShapeOverflow(name.to_string()));
                    }
                    dims.push(f as usize);
                }
                shape = Some(dims);
            }
            "data_offsets" => {
                let arr = match v {
                    json::Json::Arr(a) => a,
                    _ => {
                        return Err(LoadError::HeaderField {
                            name: name.to_string(),
                            field: "data_offsets",
                        })
                    }
                };
                if arr.len() != 2 {
                    return Err(LoadError::HeaderField {
                        name: name.to_string(),
                        field: "data_offsets",
                    });
                }
                let mut pair = [0usize; 2];
                for (i, e) in arr.iter().enumerate() {
                    let f = match e {
                        json::Json::Num(n) => *n,
                        _ => {
                            return Err(LoadError::HeaderField {
                                name: name.to_string(),
                                field: "data_offsets",
                            })
                        }
                    };
                    if !(f.is_finite() && f >= 0.0 && f.fract() == 0.0 && f <= usize::MAX as f64) {
                        return Err(LoadError::ShapeOverflow(name.to_string()));
                    }
                    pair[i] = f as usize;
                }
                offsets = Some((pair[0], pair[1]));
            }
            _ => {}
        }
    }

    let dtype = dtype.ok_or_else(|| LoadError::HeaderField {
        name: name.to_string(),
        field: "dtype",
    })?;
    let shape = shape.ok_or_else(|| LoadError::HeaderField {
        name: name.to_string(),
        field: "shape",
    })?;
    let (begin, end) = offsets.ok_or_else(|| LoadError::HeaderField {
        name: name.to_string(),
        field: "data_offsets",
    })?;

    let size = itemsize(dtype).ok_or_else(|| LoadError::UnsupportedDtype(dtype.to_string()))?;

    if begin > end {
        return Err(LoadError::BadOffsets(name.to_string()));
    }
    if end > data.len() {
        return Err(LoadError::OutOfBounds {
            name: name.to_string(),
            offset: end,
            data_len: data.len(),
        });
    }

    let mut count = 1usize;
    for &d in &shape {
        count = count
            .checked_mul(d)
            .ok_or_else(|| LoadError::ShapeOverflow(name.to_string()))?;
    }
    let expected = count
        .checked_mul(size)
        .ok_or_else(|| LoadError::ShapeOverflow(name.to_string()))?;
    let got = end - begin;
    if expected != got {
        return Err(LoadError::SizeMismatch {
            name: name.to_string(),
            expected,
            got,
        });
    }

    let raw = &data[begin..end];
    let mut out = Vec::with_capacity(count);
    match dtype {
        "F32" => {
            for chunk in raw.chunks_exact(4) {
                let mut b = [0u8; 4];
                b.copy_from_slice(chunk);
                out.push(f32::from_bits(u32::from_le_bytes(b)));
            }
        }
        "F16" => {
            for chunk in raw.chunks_exact(2) {
                let mut b = [0u8; 2];
                b.copy_from_slice(chunk);
                out.push(f16_to_f32(u16::from_le_bytes(b)));
            }
        }
        "BF16" => {
            for chunk in raw.chunks_exact(2) {
                let mut b = [0u8; 2];
                b.copy_from_slice(chunk);
                out.push(bf16_to_f32(u16::from_le_bytes(b)));
            }
        }
        _ => unreachable!("dtype validated above"),
    }

    Ok(Tensor { data: out, shape })
}

/// Widen an IEEE-754 binary16 value to `f32`, exactly.
///
/// Subnormals, signed zero, infinities and NaN payloads all map to the nearest
/// `f32` representative.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = (h >> 15) & 1;
    let exp = (h >> 10) & 0x1f;
    let man = h & 0x03ff;
    let magnitude = if exp == 0 {
        if man == 0 {
            0.0
        } else {
            // 2^-14 * (man / 1024)
            (man as f32) * (1.0 / 16_777_216.0)
        }
    } else if exp == 0x1f {
        if man == 0 {
            f32::INFINITY
        } else {
            f32::from_bits(0x7fc0_0000 | ((man as u32) << 13))
        }
    } else {
        let e = exp as i32 - 15;
        let m = 1.0 + (man as f32) / 1024.0;
        m * exp2i(e)
    };
    if sign == 1 {
        -magnitude
    } else {
        magnitude
    }
}

/// `2^e` for a small integer exponent, without `powi`'s range checks.
fn exp2i(e: i32) -> f32 {
    if e >= -126 && e <= 127 {
        f32::from_bits(((e + 127) as u32) << 23)
    } else {
        2f32.powi(e)
    }
}

/// Widen a bfloat16 value to `f32`: bfloat16 is the top half of an `f32`.
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// Minimal JSON reader, just enough for the safetensors header.
///
/// Hand-rolled rather than pulled from a crate: the header is a single object
/// of objects of scalars, the grammar is small, and a hand-written reader keeps
/// the dependency list at exactly one entry.
pub(crate) mod json {
    /// A parsed JSON value.
    #[derive(Debug, Clone, PartialEq)]
    pub enum Json {
        /// `null`
        Null,
        /// `true` / `false`
        Bool(bool),
        /// Any number; safetensors headers only use non-negative integers.
        Num(f64),
        /// A string with escapes already resolved.
        Str(String),
        /// An array.
        Arr(Vec<Json>),
        /// An object, preserving key order and duplicate keys.
        Obj(Vec<(String, Json)>),
    }

    impl Json {
        /// Borrow the object entries, if this is an object.
        #[allow(dead_code)] // used by the header tests to walk nested objects
        pub fn as_obj(&self) -> Option<&Vec<(String, Json)>> {
            match self {
                Json::Obj(o) => Some(o),
                _ => None,
            }
        }
    }

    const MAX_DEPTH: usize = 64;

    struct Parser<'a> {
        bytes: &'a [u8],
        pos: usize,
    }

    /// Parse one complete JSON document. Trailing whitespace is allowed;
    /// trailing non-whitespace is an error.
    pub fn parse(src: &str) -> Result<Json, String> {
        let mut p = Parser {
            bytes: src.as_bytes(),
            pos: 0,
        };
        p.skip_ws();
        let v = p.value(0)?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(format!("trailing bytes at offset {}", p.pos));
        }
        Ok(v)
    }

    impl<'a> Parser<'a> {
        fn peek(&self) -> Option<u8> {
            self.bytes.get(self.pos).copied()
        }

        fn bump(&mut self) -> Option<u8> {
            let c = self.peek();
            if c.is_some() {
                self.pos += 1;
            }
            c
        }

        fn skip_ws(&mut self) {
            while let Some(c) = self.peek() {
                if c == b' ' || c == b'\t' || c == b'\n' || c == b'\r' {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }

        fn expect(&mut self, c: u8) -> Result<(), String> {
            match self.bump() {
                Some(x) if x == c => Ok(()),
                Some(x) => Err(format!(
                    "expected {:?} at {}, found {:?}",
                    c as char,
                    self.pos - 1,
                    x as char
                )),
                None => Err(format!("expected {:?} at end of input", c as char)),
            }
        }

        fn value(&mut self, depth: usize) -> Result<Json, String> {
            if depth > MAX_DEPTH {
                return Err("nesting too deep".into());
            }
            match self.peek() {
                Some(b'{') => self.object(depth),
                Some(b'[') => self.array(depth),
                Some(b'"') => Ok(Json::Str(self.string()?)),
                Some(b't') => self.literal("true", Json::Bool(true)),
                Some(b'f') => self.literal("false", Json::Bool(false)),
                Some(b'n') => self.literal("null", Json::Null),
                Some(c) if c == b'-' || c.is_ascii_digit() => Ok(Json::Num(self.number()?)),
                Some(c) => Err(format!("unexpected byte {:?} at {}", c as char, self.pos)),
                None => Err("unexpected end of input".into()),
            }
        }

        fn literal(&mut self, word: &str, val: Json) -> Result<Json, String> {
            if self.bytes.len() >= self.pos + word.len()
                && &self.bytes[self.pos..self.pos + word.len()] == word.as_bytes()
            {
                self.pos += word.len();
                Ok(val)
            } else {
                Err(format!("bad literal at {}", self.pos))
            }
        }

        fn object(&mut self, depth: usize) -> Result<Json, String> {
            self.expect(b'{')?;
            let mut out = Vec::new();
            self.skip_ws();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Ok(Json::Obj(out));
            }
            loop {
                self.skip_ws();
                let key = self.string()?;
                self.skip_ws();
                self.expect(b':')?;
                self.skip_ws();
                let val = self.value(depth + 1)?;
                out.push((key, val));
                self.skip_ws();
                match self.bump() {
                    Some(b',') => continue,
                    Some(b'}') => break,
                    _ => return Err(format!("expected ',' or '}}' at {}", self.pos)),
                }
            }
            Ok(Json::Obj(out))
        }

        fn array(&mut self, depth: usize) -> Result<Json, String> {
            self.expect(b'[')?;
            let mut out = Vec::new();
            self.skip_ws();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(Json::Arr(out));
            }
            loop {
                self.skip_ws();
                out.push(self.value(depth + 1)?);
                self.skip_ws();
                match self.bump() {
                    Some(b',') => continue,
                    Some(b']') => break,
                    _ => return Err(format!("expected ',' or ']' at {}", self.pos)),
                }
            }
            Ok(Json::Arr(out))
        }

        fn string(&mut self) -> Result<String, String> {
            self.expect(b'"')?;
            let mut out = String::new();
            loop {
                let c = self.bump().ok_or("unterminated string")?;
                match c {
                    b'"' => return Ok(out),
                    b'\\' => {
                        let e = self.bump().ok_or("unterminated escape")?;
                        match e {
                            b'"' => out.push('"'),
                            b'\\' => out.push('\\'),
                            b'/' => out.push('/'),
                            b'b' => out.push('\u{0008}'),
                            b'f' => out.push('\u{000c}'),
                            b'n' => out.push('\n'),
                            b'r' => out.push('\r'),
                            b't' => out.push('\t'),
                            b'u' => {
                                let hi = self.hex4()?;
                                let cp = if (0xd800..0xdc00).contains(&hi) {
                                    // Surrogate pair: a lone high surrogate is an error.
                                    if self.bump() != Some(b'\\') || self.bump() != Some(b'u') {
                                        return Err("unpaired high surrogate".into());
                                    }
                                    let lo = self.hex4()?;
                                    if !(0xdc00..0xe000).contains(&lo) {
                                        return Err("bad low surrogate".into());
                                    }
                                    0x1_0000 + (((hi - 0xd800) as u32) << 10) + (lo - 0xdc00) as u32
                                } else if (0xdc00..0xe000).contains(&hi) {
                                    return Err("unpaired low surrogate".into());
                                } else {
                                    hi as u32
                                };
                                out.push(char::from_u32(cp).ok_or("invalid code point")?);
                            }
                            other => {
                                return Err(format!("bad escape \\{}", other as char));
                            }
                        }
                    }
                    c if c < 0x20 => return Err("raw control byte in string".into()),
                    c if c < 0x80 => out.push(c as char),
                    _ => {
                        // Multi-byte UTF-8: rewind and decode the whole sequence.
                        self.pos -= 1;
                        let rest = &self.bytes[self.pos..];
                        let width = utf8_width(rest[0]).ok_or("invalid UTF-8 lead byte")?;
                        if rest.len() < width {
                            return Err("truncated UTF-8 sequence".into());
                        }
                        let s = std::str::from_utf8(&rest[..width])
                            .map_err(|_| "invalid UTF-8 sequence".to_string())?;
                        out.push_str(s);
                        self.pos += width;
                    }
                }
            }
        }

        fn hex4(&mut self) -> Result<u16, String> {
            let mut v = 0u16;
            for _ in 0..4 {
                let c = self.bump().ok_or("truncated \\u escape")?;
                let d = match c {
                    b'0'..=b'9' => c - b'0',
                    b'a'..=b'f' => c - b'a' + 10,
                    b'A'..=b'F' => c - b'A' + 10,
                    _ => return Err("bad hex digit".into()),
                };
                v = v * 16 + d as u16;
            }
            Ok(v)
        }

        fn number(&mut self) -> Result<f64, String> {
            let start = self.pos;
            if self.peek() == Some(b'-') {
                self.pos += 1;
            }
            while let Some(c) = self.peek() {
                match c {
                    b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-' => self.pos += 1,
                    _ => break,
                }
            }
            let slice = &self.bytes[start..self.pos];
            let s = std::str::from_utf8(slice).map_err(|_| "bad number bytes".to_string())?;
            s.parse::<f64>()
                .map_err(|_| format!("bad number {s:?} at {start}"))
        }
    }

    fn utf8_width(b: u8) -> Option<usize> {
        match b {
            0x00..=0x7f => Some(1),
            0xc2..=0xdf => Some(2),
            0xe0..=0xef => Some(3),
            0xf0..=0xf4 => Some(4),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a safetensors image from `(name, dtype, shape, bytes)` entries.
    fn build(entries: &[(&str, &str, &[usize], Vec<u8>)]) -> Vec<u8> {
        let mut header = String::from("{");
        let mut offset = 0usize;
        for (i, (name, dtype, shape, raw)) in entries.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                dims.join(","),
                offset,
                offset + raw.len()
            ));
            offset += raw.len();
        }
        header.push('}');

        let mut out = Vec::new();
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        for (_, _, _, raw) in entries {
            out.extend_from_slice(raw);
        }
        out
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn f16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter()
            .map(|x| {
                // Only values exactly representable in binary16 are used in tests.
                let bits = x.to_bits();
                let sign = ((bits >> 16) & 0x8000) as u16;
                let exp = ((bits >> 23) & 0xff) as i32 - 127;
                let man = ((bits >> 13) & 0x3ff) as u16;
                sign | (((exp + 15) as u16) << 10) | man
            })
            .flat_map(|h| h.to_le_bytes())
            .collect()
    }

    #[test]
    fn parses_f32_f16_bf16() {
        let bytes = build(&[
            ("a", "F32", &[2, 2], f32_bytes(&[1.0, -2.0, 3.5, 0.0])),
            ("b", "F16", &[3], f16_bytes(&[1.0, 2.0, -0.5])),
            (
                "c",
                "BF16",
                &[2],
                [0x3f80u16, 0xc000u16]
                    .iter()
                    .flat_map(|h| h.to_le_bytes())
                    .collect(),
            ),
        ]);
        let w = Weights::parse(&bytes).expect("valid file");
        assert_eq!(w.len(), 3);
        assert_eq!(w.names(), vec!["a", "b", "c"]);

        let a = w.get("a").unwrap();
        assert_eq!(a.shape, vec![2, 2]);
        assert_eq!(a.data, vec![1.0, -2.0, 3.5, 0.0]);

        let b = w.get("b").unwrap();
        assert_eq!(b.shape, vec![3]);
        assert_eq!(b.data, vec![1.0, 2.0, -0.5]);

        let c = w.get("c").unwrap();
        assert_eq!(c.data, vec![1.0, -2.0]);
    }

    #[test]
    fn scalar_and_empty_shapes() {
        let bytes = build(&[
            ("s", "F32", &[], f32_bytes(&[7.5])),
            ("e", "F32", &[0, 4], Vec::new()),
        ]);
        let w = Weights::parse(&bytes).unwrap();
        assert_eq!(w.get("s").unwrap().shape, Vec::<usize>::new());
        assert_eq!(w.get("s").unwrap().data, vec![7.5]);
        assert_eq!(w.get("e").unwrap().shape, vec![0, 4]);
        assert!(w.get("e").unwrap().data.is_empty());
    }

    #[test]
    fn metadata_key_is_skipped() {
        let mut header = String::from("{\"__metadata__\":{\"format\":\"pt\"},");
        header.push_str("\"x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&f32_bytes(&[2.5]));
        let w = Weights::parse(&bytes).unwrap();
        assert_eq!(w.names(), vec!["x"]);
    }

    #[test]
    fn truncated_and_corrupt_return_err() {
        let good = build(&[("a", "F32", &[2], f32_bytes(&[1.0, 2.0]))]);

        // Every truncation point must be an error, never a panic.
        for cut in 0..good.len() {
            let r = Weights::parse(&good[..cut]);
            assert!(r.is_err(), "prefix of {cut} bytes unexpectedly parsed");
        }

        // Declared header longer than the file.
        let mut bad = good.clone();
        bad[..8].copy_from_slice(&(u64::MAX).to_le_bytes());
        assert!(matches!(
            Weights::parse(&bad).unwrap_err(),
            LoadError::BadHeaderLength { .. }
        ));

        // Shape disagrees with the byte span.
        let mut h =
            String::from("{\"a\":{\"dtype\":\"F32\",\"shape\":[3],\"data_offsets\":[0,8]}}");
        let mut b = Vec::new();
        b.extend_from_slice(&(h.len() as u64).to_le_bytes());
        b.extend_from_slice(h.as_bytes());
        b.extend_from_slice(&[0u8; 8]);
        assert!(matches!(
            Weights::parse(&b).unwrap_err(),
            LoadError::SizeMismatch { .. }
        ));

        // Offsets past the end of the data section.
        h = String::from("{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,64]}}");
        let mut b = Vec::new();
        b.extend_from_slice(&(h.len() as u64).to_le_bytes());
        b.extend_from_slice(h.as_bytes());
        b.extend_from_slice(&[0u8; 8]);
        assert!(matches!(
            Weights::parse(&b).unwrap_err(),
            LoadError::OutOfBounds { .. }
        ));

        // Reversed offsets.
        h = String::from("{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,0]}}");
        let mut b = Vec::new();
        b.extend_from_slice(&(h.len() as u64).to_le_bytes());
        b.extend_from_slice(h.as_bytes());
        b.extend_from_slice(&[0u8; 8]);
        assert!(matches!(
            Weights::parse(&b).unwrap_err(),
            LoadError::BadOffsets(_)
        ));

        // Unsupported dtype.
        h = String::from("{\"a\":{\"dtype\":\"I64\",\"shape\":[1],\"data_offsets\":[0,8]}}");
        let mut b = Vec::new();
        b.extend_from_slice(&(h.len() as u64).to_le_bytes());
        b.extend_from_slice(h.as_bytes());
        b.extend_from_slice(&[0u8; 8]);
        assert!(matches!(
            Weights::parse(&b).unwrap_err(),
            LoadError::UnsupportedDtype(_)
        ));

        // Header that is not UTF-8.
        let mut b = Vec::new();
        b.extend_from_slice(&4u64.to_le_bytes());
        b.extend_from_slice(&[0xff, 0xfe, 0xfd, 0xfc]);
        assert!(matches!(
            Weights::parse(&b).unwrap_err(),
            LoadError::HeaderNotUtf8
        ));

        // Header that is not JSON.
        let mut h = "{not json";
        let mut b = Vec::new();
        b.extend_from_slice(&(h.len() as u64).to_le_bytes());
        b.extend_from_slice(h.as_bytes());
        assert!(matches!(
            Weights::parse(&b).unwrap_err(),
            LoadError::HeaderSyntax(_)
        ));

        // Missing field.
        h = "{\"a\":{\"dtype\":\"F32\",\"shape\":[1]}}";
        let mut b = Vec::new();
        b.extend_from_slice(&(h.len() as u64).to_le_bytes());
        b.extend_from_slice(h.as_bytes());
        assert!(matches!(
            Weights::parse(&b).unwrap_err(),
            LoadError::HeaderField { .. }
        ));
    }

    #[test]
    fn require_missing_is_err() {
        let w = Weights::parse(&build(&[("a", "F32", &[1], f32_bytes(&[1.0]))])).unwrap();
        assert!(w.require("a").is_ok());
        assert_eq!(
            w.require("nope").unwrap_err(),
            LoadError::Missing("nope".into())
        );
        assert!(w.get("nope").is_none());
    }

    #[test]
    fn fuzz_never_panics() {
        let base = build(&[
            (
                "a",
                "F32",
                &[2, 3],
                f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            ),
            ("b", "F16", &[2], f16_bytes(&[0.5, -0.25])),
        ]);

        // Deterministic xorshift so the corpus is reproducible.
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        for variant in 0..200usize {
            let mut bytes = base.clone();
            match variant % 4 {
                0 => {
                    // truncate
                    let cut = (next() as usize) % bytes.len();
                    bytes.truncate(cut);
                }
                1 => {
                    // single-byte flip
                    let at = (next() as usize) % bytes.len();
                    bytes[at] ^= 1u8 << ((next() % 8) as u32);
                }
                2 => {
                    // scramble a run of bytes in the header
                    let start = 8.min(bytes.len());
                    let span = bytes.len().saturating_sub(start);
                    if span > 0 {
                        let at = start + (next() as usize) % span;
                        let n = 1 + (next() as usize) % 16;
                        for i in 0..n {
                            if at + i < bytes.len() {
                                bytes[at + i] = next() as u8;
                            }
                        }
                    }
                }
                _ => {
                    // random garbage with a plausible prefix
                    let mut g = Vec::new();
                    g.extend_from_slice(&(next() % 256).to_le_bytes());
                    let n = (next() as usize) % 128;
                    for _ in 0..n {
                        g.push(next() as u8);
                    }
                    bytes = g;
                }
            }
            // The contract is "Err, never panic". Ok is fine for a lucky mutation.
            let _ = Weights::parse(&bytes);
        }
    }

    #[test]
    fn duplicate_name_rejected() {
        let h = "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\
                 \"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}";
        let mut b = Vec::new();
        b.extend_from_slice(&(h.len() as u64).to_le_bytes());
        b.extend_from_slice(h.as_bytes());
        b.extend_from_slice(&[0u8; 8]);
        assert!(matches!(
            Weights::parse(&b).unwrap_err(),
            LoadError::Duplicate(_)
        ));
    }

    #[test]
    fn f16_special_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!(f16_to_f32(0x8000).is_sign_negative());
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7c01).is_nan());
        // Smallest positive subnormal: 2^-24.
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        // Largest finite half: 65504.
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
    }

    #[test]
    fn json_handles_escapes_numbers_nesting() {
        let v = json::parse(
            r#"{"a":"q\"uote\\slash\/\n\t\u0041\ud83d\ude00","b":[1,-2,3.5,1e3,-0.25e-2],"c":{"d":{"e":true},"f":null}}"#,
        )
        .expect("parse");
        let obj = v.as_obj().unwrap();
        assert_eq!(obj.len(), 3);

        match &obj[0].1 {
            json::Json::Str(s) => {
                assert_eq!(s, "q\"uote\\slash/\n\tA\u{1f600}");
            }
            other => panic!("expected string, got {other:?}"),
        }
        match &obj[1].1 {
            json::Json::Arr(a) => {
                assert_eq!(a.len(), 5);
                assert_eq!(a[0], json::Json::Num(1.0));
                assert_eq!(a[1], json::Json::Num(-2.0));
                assert_eq!(a[2], json::Json::Num(3.5));
                assert_eq!(a[3], json::Json::Num(1000.0));
                assert_eq!(a[4], json::Json::Num(-0.0025));
            }
            other => panic!("expected array, got {other:?}"),
        }
        let nested = obj[2].1.as_obj().unwrap();
        assert_eq!(nested[0].1.as_obj().unwrap()[0].1, json::Json::Bool(true));
        assert_eq!(nested[1].1, json::Json::Null);
    }

    #[test]
    fn json_rejects_malformed() {
        for bad in [
            "",
            "{",
            "{\"a\"}",
            "{\"a\":}",
            "[1,]",
            "{\"a\":1}extra",
            "\"unterminated",
            "{\"a\":\"\\q\"}",
            "{\"a\":\"\\ud800\"}",
            "tru",
        ] {
            assert!(json::parse(bad).is_err(), "expected error for {bad:?}");
        }

        // Nesting beyond the depth limit is rejected instead of overflowing the stack.
        let deep = format!("{}{}", "[".repeat(200), "]".repeat(200));
        assert!(json::parse(&deep).is_err());
        // ...but nesting inside the limit still parses.
        let shallow = format!("{}{}", "[".repeat(20), "]".repeat(20));
        assert!(json::parse(&shallow).is_ok());
    }

    #[test]
    fn json_unicode_passthrough() {
        let v = json::parse("{\"k\":\"héllo—世界\"}").unwrap();
        match &v.as_obj().unwrap()[0].1 {
            json::Json::Str(s) => assert_eq!(s, "héllo—世界"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn from_tensors_and_insert() {
        let mut w = Weights::from_tensors(vec![(
            "x".to_string(),
            Tensor {
                data: vec![1.0],
                shape: vec![1],
            },
        )]);
        assert_eq!(w.len(), 1);
        w.insert(
            "y",
            Tensor {
                data: vec![2.0],
                shape: vec![1],
            },
        );
        assert_eq!(w.names(), vec!["x", "y"]);
        assert!(!w.is_empty());
        assert!(Weights::new().is_empty());
    }
}
