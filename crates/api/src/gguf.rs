//! Just enough GGUF header parsing to size a model's KV cache.
//!
//! `/config`'s Memory tab has to answer "does this combination fit?" *before*
//! a restart, and for the LLM the answer is not just the file size: the KV
//! cache is allocated up front for the full context window and is the term
//! that actually moves when you change `llm_n_ctx`. Guessing a fixed
//! bytes-per-token would make that slider look inert on a 2-KV-head model and
//! alarmist on a 32-head one — the real spread across the models sitting in
//! `models/llm/` here is over 10x.
//!
//! Only the metadata block is read; tensor data is never touched, so this is a
//! few KB of IO per model regardless of a file being multiple gigabytes.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

/// A GGUF metadata value, narrowed to the cases this module needs. Arrays are
/// skipped rather than represented: the fields used here are all scalars, and
/// a tokenizer's 256k-entry token list is precisely what we must not pull into
/// memory just to read a layer count.
#[derive(Debug, Clone)]
enum Value {
    UInt(u64),
    Int(i64),
    Str(String),
    Other,
}

impl Value {
    fn as_u64(&self) -> Option<u64> {
        match self {
            Value::UInt(v) => Some(*v),
            Value::Int(v) => u64::try_from(*v).ok(),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

/// What the Memory tab needs to size an LLM.
#[derive(Debug, Clone, Copy)]
pub struct KvGeometry {
    /// Bytes of KV cache per token of context, across all layers.
    pub bytes_per_token: u64,
    /// The model's own trained context length, so the UI can flag an
    /// `llm_n_ctx` above it as wasted allocation.
    pub train_context: u64,
}

struct Reader<R: Read> {
    inner: R,
}

impl<R: Read> Reader<R> {
    fn u8(&mut self) -> Option<u8> {
        let mut b = [0u8; 1];
        self.inner.read_exact(&mut b).ok()?;
        Some(b[0])
    }

    fn u32(&mut self) -> Option<u32> {
        let mut b = [0u8; 4];
        self.inner.read_exact(&mut b).ok()?;
        Some(u32::from_le_bytes(b))
    }

    fn u64(&mut self) -> Option<u64> {
        let mut b = [0u8; 8];
        self.inner.read_exact(&mut b).ok()?;
        Some(u64::from_le_bytes(b))
    }

    fn skip(&mut self, n: u64) -> Option<()> {
        // Copy to sink rather than seek: keeps this generic over `Read` and
        // the amounts skipped here are metadata-sized, not tensor-sized.
        std::io::copy(&mut self.inner.by_ref().take(n), &mut std::io::sink()).ok()?;
        Some(())
    }

    fn string(&mut self) -> Option<String> {
        let len = self.u64()?;
        // A malformed or non-GGUF file can produce an absurd length here;
        // refuse it rather than trying to allocate it.
        if len > 1 << 20 {
            return None;
        }
        let mut buf = vec![0u8; len as usize];
        self.inner.read_exact(&mut buf).ok()?;
        Some(String::from_utf8_lossy(&buf).into_owned())
    }

    /// Reads one value of GGUF type `ty`, returning [`Value::Other`] for the
    /// kinds this module doesn't need but still consuming exactly their bytes
    /// — the metadata block is a flat stream, so a mis-sized skip desynchronizes
    /// every subsequent key.
    fn value(&mut self, ty: u32) -> Option<Value> {
        Some(match ty {
            0 => Value::UInt(self.u8()? as u64),                       // uint8
            1 => Value::Int(self.u8()? as i8 as i64),                  // int8
            2 => {
                let mut b = [0u8; 2];
                self.inner.read_exact(&mut b).ok()?;
                Value::UInt(u16::from_le_bytes(b) as u64)
            }
            3 => {
                let mut b = [0u8; 2];
                self.inner.read_exact(&mut b).ok()?;
                Value::Int(i16::from_le_bytes(b) as i64)
            }
            4 => Value::UInt(self.u32()? as u64),                      // uint32
            5 => Value::Int(self.u32()? as i32 as i64),                // int32
            6 => {
                self.skip(4)?;
                Value::Other
            } // float32
            7 => Value::UInt(self.u8()? as u64),                       // bool
            8 => Value::Str(self.string()?),                           // string
            9 => {
                // Array: element type, count, then the elements.
                //
                // Skipped without materializing anything. Nothing here needs an
                // array's contents, and the arrays are not small — a Qwen GGUF
                // carries a 151k-entry `tokenizer.ggml.tokens` list, so
                // decoding each element into a `String` cost ~0.5s per
                // `/api/models` call across the models in this directory.
                // Fixed-width elements collapse to a single arithmetic skip;
                // strings still need their length read one at a time, but no
                // longer allocate or validate UTF-8.
                let elem_ty = self.u32()?;
                let count = self.u64()?;
                match elem_ty {
                    0 | 1 | 7 => self.skip(count)?,                 // u8 / i8 / bool
                    2 | 3 => self.skip(count.checked_mul(2)?)?,     // u16 / i16
                    4 | 5 | 6 => self.skip(count.checked_mul(4)?)?, // u32 / i32 / f32
                    10 | 11 | 12 => self.skip(count.checked_mul(8)?)?, // u64 / i64 / f64
                    8 => {
                        for _ in 0..count {
                            let len = self.u64()?;
                            self.skip(len)?;
                        }
                    }
                    // Nested arrays are not something GGUF emits in practice;
                    // fall back to the general path rather than guessing a size.
                    _ => {
                        for _ in 0..count {
                            self.value(elem_ty)?;
                        }
                    }
                }
                Value::Other
            }
            10 => Value::UInt(self.u64()?),                            // uint64
            11 => Value::Int(self.u64()? as i64),                      // int64
            12 => {
                self.skip(8)?;
                Value::Other
            } // float64
            _ => return None,
        })
    }
}

/// Reads `path`'s GGUF metadata and derives its KV-cache geometry.
///
/// Returns `None` for anything that isn't a readable GGUF with the attention
/// fields present — the caller treats that as "size unknown" and falls back to
/// a generic estimate rather than showing a wrong number.
pub fn kv_geometry(path: &Path) -> Option<KvGeometry> {
    let file = File::open(path).ok()?;
    let mut r = Reader {
        inner: BufReader::with_capacity(1 << 16, file),
    };

    let mut magic = [0u8; 4];
    r.inner.read_exact(&mut magic).ok()?;
    if &magic != b"GGUF" {
        return None;
    }
    let _version = r.u32()?;
    let _tensor_count = r.u64()?;
    let kv_count = r.u64()?;
    // Sanity bound: a real GGUF has tens to a few hundred metadata keys.
    if kv_count > 100_000 {
        return None;
    }

    let mut kv: HashMap<String, Value> = HashMap::new();
    for _ in 0..kv_count {
        let key = r.string()?;
        let ty = r.u32()?;
        let val = r.value(ty)?;
        kv.insert(key, val);
    }

    let arch = kv.get("general.architecture")?.as_str()?.to_string();
    let get = |suffix: &str| kv.get(&format!("{arch}.{suffix}")).and_then(Value::as_u64);

    let n_layer = get("block_count")?;
    let n_head_kv = get("attention.head_count_kv")?;
    let train_context = get("context_length").unwrap_or(0);

    // Prefer the explicit per-head key/value widths. Models that omit them
    // (most Llama-family exports) use a square head, so derive it from the
    // embedding width — getting this wrong is what makes an estimate land at
    // half or double the truth.
    let (key_len, value_len) = match (get("attention.key_length"), get("attention.value_length")) {
        (Some(k), Some(v)) => (k, v),
        _ => {
            let n_embd = get("embedding_length")?;
            let n_head = get("attention.head_count")?;
            if n_head == 0 {
                return None;
            }
            let head_dim = n_embd / n_head;
            (head_dim, head_dim)
        }
    };

    // f16 K and V, one entry per KV head per layer per token. This is the
    // allocation llama.cpp makes up front for the whole window.
    const F16_BYTES: u64 = 2;
    let bytes_per_token = n_layer
        .checked_mul(n_head_kv)?
        .checked_mul(key_len.checked_add(value_len)?)?
        .checked_mul(F16_BYTES)?;

    Some(KvGeometry {
        bytes_per_token,
        train_context,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_a_non_gguf_file() {
        let dir = std::env::temp_dir().join("robot-gguf-test");
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("not-a-model.gguf");
        std::fs::write(&path, b"this is not a gguf file at all").expect("write");
        assert!(kv_geometry(&path).is_none());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn rejects_a_missing_file() {
        assert!(kv_geometry(Path::new("/nonexistent/model.gguf")).is_none());
    }

    /// The arithmetic the estimate rests on, checked against Llama-3.2-3B's
    /// published geometry (28 layers, 8 KV heads, 128-wide heads): 28 * 8 *
    /// (128+128) * 2 = 114,688 bytes per token, so a 2048-token window costs
    /// 224 MiB of KV.
    #[test]
    fn kv_arithmetic_matches_a_known_model() {
        let (n_layer, n_head_kv, head_dim): (u64, u64, u64) = (28, 8, 128);
        let per_token = n_layer * n_head_kv * (head_dim + head_dim) * 2;
        assert_eq!(per_token, 114_688);
        assert_eq!(per_token * 2048 / (1024 * 1024), 224);
    }
}
