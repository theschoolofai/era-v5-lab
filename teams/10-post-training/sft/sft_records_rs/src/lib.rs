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

#[inline]
fn is_inside(s: i64, e: i64, ranges: &[(i64, i64)], ptr: &mut usize) -> bool {
    while *ptr < ranges.len() && ranges[*ptr].1 <= s {
        *ptr += 1;
    }
    if *ptr < ranges.len() {
        let (rs, re) = ranges[*ptr];
        s >= rs && e <= re
    } else {
        false
    }
}

#[inline]
fn is_overlapping(s: i64, e: i64, ranges: &[(i64, i64)], ptr: &mut usize) -> bool {
    if s >= e {
        return false;
    }
    while *ptr < ranges.len() && ranges[*ptr].1 <= s {
        *ptr += 1;
    }
    if *ptr < ranges.len() {
        ranges[*ptr].0 < e && ranges[*ptr].1 > s
    } else {
        false
    }
}

#[pyfunction]
fn check_spans_rs(
    offsets: Vec<(i64, i64)>,
    mask: Vec<u8>,
    spans: Vec<(i64, i64)>,
    calls: Vec<(i64, i64)>,
    results: Vec<(i64, i64)>,
) -> (usize, usize, bool, bool, usize) {
    let mut trained = 0usize;
    let mut shifted = 0usize;
    let mut trained_outside = false;
    let mut result_trained = false;
    let mut untrained_in_calls = 0usize;

    let mut sp_ptr = 0usize;
    let mut res_ptr = 0usize;
    let mut call_ptr = 0usize;

    for (idx, ((s, e), &m_byte)) in offsets.iter().zip(mask.iter()).enumerate() {
        let m = m_byte != 0;
        if m {
            trained += 1;
            if idx > 0 {
                shifted += 1;
            }
            if !trained_outside && !is_inside(*s, *e, &spans, &mut sp_ptr) {
                trained_outside = true;
            }
            if !result_trained && is_overlapping(*s, *e, &results, &mut res_ptr) {
                result_trained = true;
            }
        } else if !calls.is_empty() && is_inside(*s, *e, &calls, &mut call_ptr) {
            untrained_in_calls += 1;
        }
    }

    (
        trained,
        shifted,
        trained_outside,
        result_trained,
        untrained_in_calls,
    )
}

#[pymodule]
fn sft_records_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PartStream>()?;
    m.add_function(wrap_pyfunction!(check_spans_rs, m)?)?;
    Ok(())
}
