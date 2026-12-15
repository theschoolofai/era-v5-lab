use flate2::read::MultiGzDecoder;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{BufRead, BufReader, Read};

#[derive(Deserialize)]
struct SftRow {
    id: String,
    effort: String,
    text: String,
    train_spans: Vec<(i64, i64)>,
    input_ids: Vec<i64>,
    loss_mask: Vec<u8>,
}

#[pyclass(unsendable)]
pub struct PartStream {
    reader: BufReader<Box<dyn Read + Send>>,
    hasher: Sha256,
    plain_bytes: u64,
    eof: bool,
}

#[pymethods]
impl PartStream {
    #[new]
    fn new(path: String) -> PyResult<Self> {
        let file = File::open(&path)
            .map_err(|e| PyValueError::new_err(format!("cannot open {path}: {e}")))?;
        let inner: Box<dyn Read + Send> = if path.ends_with(".gz") {
            Box::new(MultiGzDecoder::new(file))
        } else {
            Box::new(file)
        };
        Ok(Self {
            reader: BufReader::with_capacity(256 * 1024, inner),
            hasher: Sha256::new(),
            plain_bytes: 0,
            eof: false,
        })
    }

    fn next_batch(
        &mut self,
        batch_size: usize,
    ) -> PyResult<Vec<(String, String, String, Vec<(i64, i64)>, Vec<i64>, Vec<u8>)>> {
        if self.eof {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(batch_size);
        let mut buf = Vec::new();
        while out.len() < batch_size {
            buf.clear();
            let n = self
                .reader
                .read_until(b'\n', &mut buf)
                .map_err(|e| PyValueError::new_err(format!("read error: {e}")))?;
            if n == 0 {
                self.eof = true;
                break;
            }
            self.hasher.update(&buf);
            self.plain_bytes += n as u64;
            let row: SftRow = serde_json::from_slice(&buf)
                .map_err(|e| PyValueError::new_err(format!("json parse error: {e}")))?;
            out.push((
                row.id,
                row.effort,
                row.text,
                row.train_spans,
                row.input_ids,
                row.loss_mask,
            ));
        }
        Ok(out)
    }

    fn digest_and_bytes(&self) -> (String, u64) {
        let digest = self.hasher.clone().finalize();
        let mut hex = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write;
            let _ = write!(&mut hex, "{b:02x}");
        }
        (hex, self.plain_bytes)
    }
}

/// Exact match to Python `_inside`: `searchsorted(rs, s, side="right") - 1`, then `e <= re[i]`.
#[inline]
fn is_inside(s: i64, e: i64, ranges: &[(i64, i64)]) -> bool {
    let idx = ranges.partition_point(|&(rs, _)| rs <= s);
    idx > 0 && e <= ranges[idx - 1].1
}

/// Exact match to Python `_overlaps`: `searchsorted(rs, e, side="left") - 1`, then `re[i] > s && s < e`.
#[inline]
fn is_overlapping(s: i64, e: i64, ranges: &[(i64, i64)]) -> bool {
    if s >= e {
        return false;
    }
    let idx = ranges.partition_point(|&(rs, _)| rs < e);
    idx > 0 && ranges[idx - 1].1 > s
}

#[pyfunction]
fn check_spans_rs(
    offsets: Vec<(i64, i64)>,
    mask: Vec<u8>,
    spans: Vec<(i64, i64)>,
    calls: Vec<(i64, i64)>,
    results: Vec<(i64, i64)>,
) -> PyResult<(usize, usize, bool, bool, usize)> {
    if offsets.len() != mask.len() {
        return Err(PyValueError::new_err(format!(
            "offsets length ({}) != mask length ({})",
            offsets.len(),
            mask.len()
        )));
    }
    let mut trained = 0usize;
    let mut shifted = 0usize;
    let mut trained_outside = false;
    let mut result_trained = false;
    let mut untrained_in_calls = 0usize;

    for (idx, (&(s, e), &m_byte)) in offsets.iter().zip(mask.iter()).enumerate() {
        let m = m_byte != 0;
        if m {
            trained += 1;
            if idx > 0 {
                shifted += 1;
            }
            if !trained_outside && !is_inside(s, e, &spans) {
                trained_outside = true;
            }
            if !result_trained && is_overlapping(s, e, &results) {
                result_trained = true;
            }
        } else if !calls.is_empty() && is_inside(s, e, &calls) {
            untrained_in_calls += 1;
        }
    }

    Ok((
        trained,
        shifted,
        trained_outside,
        result_trained,
        untrained_in_calls,
    ))
}

#[pymodule]
fn sft_records_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PartStream>()?;
    m.add_function(wrap_pyfunction!(check_spans_rs, m)?)?;
    Ok(())
}
