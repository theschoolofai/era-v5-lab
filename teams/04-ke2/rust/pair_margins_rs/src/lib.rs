use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

#[inline(always)]
fn count_eq(a: &[u8], b: &[u8]) -> i32 {
    let mut k = 0i32;
    let n = a.len().min(b.len());
    let a = &a[..n];
    let b = &b[..n];
    for i in 0..n {
        k += (a[i] == b[i]) as i32;
    }
    k
}

#[inline(always)]
fn eval_cos(
    k: f64,
    lq: f64,
    hq: f64,
    lq_low: f64,
    norm_q: f64,
    lc: f64,
    hc: f64,
    lc_low: f64,
    norm_c: f64,
    dim: f64,
) -> f64 {
    let denom = norm_q * norm_c;
    if denom <= 0.0 {
        return 0.0;
    }
    let query_sum = lq * hq + (dim - lq) * lq_low;
    let on_support = k * (hq - lq_low) + lc * lq_low;
    let dot = lc_low * query_sum + (hc - lc_low) * on_support;
    dot / denom
}

#[pyfunction]
fn overlap_counts_rs<'py>(
    py: Python<'py>,
    q_rows: PyReadonlyArray2<'py, u8>,
    q_lens: PyReadonlyArray1<'py, i64>,
    c_rows: PyReadonlyArray2<'py, u8>,
    c_lens: PyReadonlyArray1<'py, i64>,
) -> PyResult<Bound<'py, PyArray2<i16>>> {
    let q_shape = q_rows.shape();
    let c_shape = c_rows.shape();
    let n = q_shape[0];
    let v = c_shape[0];
    let qp = q_shape[1];
    let cp = c_shape[1];
    let p_max = qp.min(cp);

    let q_lens_s = q_lens.as_slice()?;
    let c_lens_s = c_lens.as_slice()?;
    if q_lens_s.len() != n || c_lens_s.len() != v {
        return Err(PyValueError::new_err("length array mismatch"));
    }

    let q_view = q_rows.as_array();
    let c_view = c_rows.as_array();
    let mut q_buf = vec![0u8; n * p_max];
    for i in 0..n {
        let len = (q_lens_s[i].max(0) as usize).min(p_max);
        for p in 0..len {
            q_buf[i * p_max + p] = q_view[[i, p]];
        }
    }
    let mut c_buf = vec![0u8; v * p_max];
    for j in 0..v {
        let len = (c_lens_s[j].max(0) as usize).min(p_max);
        for p in 0..len {
            c_buf[j * p_max + p] = c_view[[j, p]];
        }
    }

    let q_eff: Vec<usize> = q_lens_s
        .iter()
        .map(|&l| (l.max(0) as usize).min(p_max))
        .collect();
    let c_eff: Vec<usize> = c_lens_s
        .iter()
        .map(|&l| (l.max(0) as usize).min(p_max))
        .collect();

    let out = py.allow_threads(|| {
        let mut res = vec![0i16; n * v];
        res.par_chunks_mut(v).enumerate().for_each(|(i, row)| {
            let ql = q_eff[i];
            let qa = &q_buf[i * p_max..i * p_max + ql];
            for j in 0..v {
                let m = ql.min(c_eff[j]);
                let cb = &c_buf[j * p_max..j * p_max + m];
                row[j] = count_eq(&qa[..m], cb) as i16;
            }
        });
        res
    });

    PyArray1::from_vec(py, out)
        .reshape([n, v])
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn pair_cosines_rs<'py>(
    py: Python<'py>,
    query_ids: PyReadonlyArray1<'py, i64>,
    overlaps: PyReadonlyArray2<'py, i16>,
    lengths: PyReadonlyArray1<'py, i64>,
    high: PyReadonlyArray1<'py, f64>,
    low: PyReadonlyArray1<'py, f64>,
    norms: PyReadonlyArray1<'py, f64>,
    dim: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let q_ids = query_ids.as_slice()?;
    let o_shape = overlaps.shape();
    let n = q_ids.len();
    let v = lengths.len();
    if o_shape[0] != n || o_shape[1] != v {
        return Err(PyValueError::new_err("overlaps shape mismatch"));
    }
    for &id in q_ids {
        if id < 0 || (id as usize) >= v {
            return Err(PyValueError::new_err("query_id out of range"));
        }
    }
    let lengths_s = lengths.as_slice()?;
    let high_s = high.as_slice()?;
    let low_s = low.as_slice()?;
    let norms_s = norms.as_slice()?;

    let o_view = overlaps.as_array();
    let mut o_buf = vec![0i16; n * v];
    for i in 0..n {
        for j in 0..v {
            o_buf[i * v + j] = o_view[[i, j]];
        }
    }

    let out = py.allow_threads(|| {
        let mut res = vec![0.0f64; n * v];
        res.par_chunks_mut(v).enumerate().for_each(|(i, row)| {
            let q = q_ids[i] as usize;
            let lq = lengths_s[q] as f64;
            let hq = high_s[q];
            let lq_low = low_s[q];
            let nq = norms_s[q];
            let o_row = &o_buf[i * v..(i + 1) * v];
            for j in 0..v {
                row[j] = eval_cos(
                    o_row[j] as f64,
                    lq,
                    hq,
                    lq_low,
                    nq,
                    lengths_s[j] as f64,
                    high_s[j],
                    low_s[j],
                    norms_s[j],
                    dim,
                );
            }
        });
        res
    });

    PyArray1::from_vec(py, out)
        .reshape([n, v])
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn is_uniform_per_length(
    lengths: &[usize],
    high: &[f64],
    low: &[f64],
    norms: &[f64],
    p_dim: usize,
) -> bool {
    let mut seen = vec![false; p_dim + 1];
    let mut ref_h = vec![0u64; p_dim + 1];
    let mut ref_l = vec![0u64; p_dim + 1];
    for i in 0..lengths.len() {
        let l = lengths[i];
        if l > p_dim {
            return false;
        }
        if l > 0 && (high[i] <= low[i] || norms[i] <= 0.0) {
            return false;
        }
        if l == 0 && norms[i] != 0.0 {
            return false;
        }
        let hb = high[i].to_bits();
        let lb = low[i].to_bits();
        if !seen[l] {
            seen[l] = true;
            ref_h[l] = hb;
            ref_l[l] = lb;
        } else if ref_h[l] != hb || ref_l[l] != lb {
            return false;
        }
    }
    true
}

#[pyfunction]
fn self_margins_rs<'py>(
    py: Python<'py>,
    bytes: PyReadonlyArray2<'py, u8>,
    lengths: PyReadonlyArray1<'py, i64>,
    query_ids: PyReadonlyArray1<'py, i64>,
    pos_dim: usize,
    char_dim: usize,
    highs: Vec<PyReadonlyArray1<'py, f64>>,
    lows: Vec<PyReadonlyArray1<'py, f64>>,
) -> PyResult<
    Vec<(
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
    )>,
> {
    let shape = bytes.shape();
    let v = shape[0];
    let p_dim = shape[1];
    if p_dim != pos_dim {
        return Err(PyValueError::new_err("bytes.shape[1] != pos_dim"));
    }
    if v < 2 {
        return Err(PyValueError::new_err("a margin needs at least two tokens"));
    }
    let lengths_s = lengths.as_slice()?;
    if lengths_s.len() != v {
        return Err(PyValueError::new_err("lengths.len() != V"));
    }
    let q_ids_raw = query_ids.as_slice()?;
    for &id in q_ids_raw {
        if id < 0 || (id as usize) >= v {
            return Err(PyValueError::new_err("query_id out of range"));
        }
    }
    let q_ids: Vec<usize> = q_ids_raw.iter().map(|&id| id as usize).collect();
    let n = q_ids.len();
    let dim = (pos_dim * char_dim) as f64;

    let lengths_u: Vec<usize> = lengths_s.iter().map(|&l| l.max(0) as usize).collect();

    let b_view = bytes.as_array();
    let mut b_buf = vec![0u8; v * p_dim];
    for i in 0..v {
        let len = lengths_u[i].min(p_dim);
        for p in 0..len {
            b_buf[i * p_dim + p] = b_view[[i, p]];
        }
    }

    let n_prec = highs.len();
    if lows.len() != n_prec {
        return Err(PyValueError::new_err("highs/lows length mismatch"));
    }

    let mut high_vecs = Vec::with_capacity(n_prec);
    let mut low_vecs = Vec::with_capacity(n_prec);
    let mut norm_vecs = Vec::with_capacity(n_prec);
    let mut all_uniform = true;

    for idx in 0..n_prec {
        let hs = highs[idx].as_slice()?.to_vec();
        let ls = lows[idx].as_slice()?.to_vec();
        if hs.len() != v || ls.len() != v {
            return Err(PyValueError::new_err("high/low length != V"));
        }
        let norms: Vec<f64> = (0..v)
            .map(|i| {
                let l = lengths_u[i] as f64;
                (l * (hs[i] * hs[i]) + (dim - l) * (ls[i] * ls[i])).sqrt()
            })
            .collect();
        if !is_uniform_per_length(&lengths_u, &hs, &ls, &norms, p_dim) {
            all_uniform = false;
        }
        high_vecs.push(hs);
        low_vecs.push(ls);
        norm_vecs.push(norms);
    }

    let results = py.allow_threads(|| {
        if all_uniform {
            // Group candidate IDs by length in ascending ID order.
            let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); p_dim + 1];
            for c in 0..v {
                buckets[lengths_u[c]].push(c);
            }
            // Per-length representative (high, low, norm).
            let mut len_params: Vec<Vec<(f64, f64, f64)>> = vec![vec![(0.0, 0.0, 0.0); p_dim + 1]; n_prec];
            for p_idx in 0..n_prec {
                for l in 0..=p_dim {
                    if let Some(&rep) = buckets[l].first() {
                        len_params[p_idx][l] = (
                            high_vecs[p_idx][rep],
                            low_vecs[p_idx][rep],
                            norm_vecs[p_idx][rep],
                        );
                    }
                }
            }

            let mut out_self = vec![vec![0.0f64; n]; n_prec];
            let mut out_margin = vec![vec![0.0f64; n]; n_prec];
            let mut out_rival = vec![vec![0i64; n]; n_prec];
            let mut out_k = vec![vec![0i64; n]; n_prec];

            // Compute best (k, id) per length bucket for each query in parallel.
            let per_query: Vec<(Vec<(i32, usize)>,)> = q_ids
                .par_iter()
                .map(|&q| {
                    let lq = lengths_u[q];
                    let qa = &b_buf[q * p_dim..q * p_dim + lq];
                    let mut best_per_len = vec![(-1i32, usize::MAX); p_dim + 1];

                    if lq == 0 {
                        // Zero norm: all candidates give cos = 0.0; lowest c != q wins with k = 0.
                        for l in 0..=p_dim {
                            for &c in &buckets[l] {
                                if c != q {
                                    best_per_len[l] = (0, c);
                                    break;
                                }
                            }
                        }
                    } else {
                        // Length 0 bucket: norm == 0, cos == 0.0; lowest c != q wins with k = 0.
                        for &c in &buckets[0] {
                            if c != q {
                                best_per_len[0] = (0, c);
                                break;
                            }
                        }
                        for l in 1..=p_dim {
                            let bucket = &buckets[l];
                            if bucket.is_empty() {
                                continue;
                            }
                            let m = lq.min(l);
                            let mut best_k = -1i32;
                            let mut best_id = usize::MAX;
                            for &c in bucket {
                                if c == q {
                                    continue;
                                }
                                let cb = &b_buf[c * p_dim..c * p_dim + m];
                                let k = count_eq(&qa[..m], cb);
                                if k > best_k {
                                    best_k = k;
                                    best_id = c;
                                    if best_k == m as i32 {
                                        break;
                                    }
                                }
                            }
                            best_per_len[l] = (best_k, best_id);
                        }
                    }
                    (best_per_len,)
                })
                .collect();

            for (qi, (best_per_len,)) in per_query.into_iter().enumerate() {
                let q = q_ids[qi];
                let lq = lengths_u[q] as f64;
                for p_idx in 0..n_prec {
                    let hq = high_vecs[p_idx][q];
                    let lq_low = low_vecs[p_idx][q];
                    let nq = norm_vecs[p_idx][q];
                    let self_cos = eval_cos(lq, lq, hq, lq_low, nq, lq, hq, lq_low, nq, dim);

                    let mut best_cos = f64::NEG_INFINITY;
                    let mut best_id = usize::MAX;
                    let mut best_k = 0i64;

                    for l in 0..=p_dim {
                        let (bk, bid) = best_per_len[l];
                        if bid == usize::MAX {
                            continue;
                        }
                        let (hc, lc_low, nc) = len_params[p_idx][l];
                        let cos = eval_cos(
                            bk as f64,
                            lq,
                            hq,
                            lq_low,
                            nq,
                            l as f64,
                            hc,
                            lc_low,
                            nc,
                            dim,
                        );
                        if cos > best_cos || (cos == best_cos && bid < best_id) {
                            best_cos = cos;
                            best_id = bid;
                            best_k = bk as i64;
                        }
                    }

                    out_self[p_idx][qi] = self_cos;
                    out_margin[p_idx][qi] = self_cos - best_cos;
                    out_rival[p_idx][qi] = best_id as i64;
                    out_k[p_idx][qi] = best_k;
                }
            }

            (out_self, out_margin, out_rival, out_k)
        } else {
            // Exact general fallback when (high, low) varies within a length.
            let mut out_self = vec![vec![0.0f64; n]; n_prec];
            let mut out_margin = vec![vec![0.0f64; n]; n_prec];
            let mut out_rival = vec![vec![0i64; n]; n_prec];
            let mut out_k = vec![vec![0i64; n]; n_prec];

            let per_query: Vec<Vec<(f64, f64, i64, i64)>> = q_ids
                .par_iter()
                .map(|&q| {
                    let lq = lengths_u[q];
                    let qa = &b_buf[q * p_dim..q * p_dim + lq];
                    let mut res = Vec::with_capacity(n_prec);
                    for p_idx in 0..n_prec {
                        let hq = high_vecs[p_idx][q];
                        let lq_low = low_vecs[p_idx][q];
                        let nq = norm_vecs[p_idx][q];
                        let self_cos = eval_cos(
                            lq as f64,
                            lq as f64,
                            hq,
                            lq_low,
                            nq,
                            lq as f64,
                            hq,
                            lq_low,
                            nq,
                            dim,
                        );
                        let mut best_cos = f64::NEG_INFINITY;
                        let mut best_id = usize::MAX;
                        let mut best_k = 0i64;
                        for c in 0..v {
                            if c == q {
                                continue;
                            }
                            let lc = lengths_u[c];
                            let m = lq.min(lc).min(p_dim);
                            let k = count_eq(&qa[..m.min(qa.len())], &b_buf[c * p_dim..c * p_dim + m]);
                            let cos = eval_cos(
                                k as f64,
                                lq as f64,
                                hq,
                                lq_low,
                                nq,
                                lc as f64,
                                high_vecs[p_idx][c],
                                low_vecs[p_idx][c],
                                norm_vecs[p_idx][c],
                                dim,
                            );
                            if cos > best_cos || (cos == best_cos && c < best_id) {
                                best_cos = cos;
                                best_id = c;
                                best_k = k as i64;
                            }
                        }
                        res.push((self_cos, self_cos - best_cos, best_id as i64, best_k));
                    }
                    res
                })
                .collect();

            for (qi, row) in per_query.into_iter().enumerate() {
                for (p_idx, (sc, m, rid, bk)) in row.into_iter().enumerate() {
                    out_self[p_idx][qi] = sc;
                    out_margin[p_idx][qi] = m;
                    out_rival[p_idx][qi] = rid;
                    out_k[p_idx][qi] = bk;
                }
            }

            (out_self, out_margin, out_rival, out_k)
        }
    });

    let (out_self, out_margin, out_rival, out_k) = results;
    let mut py_out = Vec::with_capacity(n_prec);
    for p_idx in 0..n_prec {
        py_out.push((
            PyArray1::from_vec(py, out_self[p_idx].clone()),
            PyArray1::from_vec(py, out_margin[p_idx].clone()),
            PyArray1::from_vec(py, out_rival[p_idx].clone()),
            PyArray1::from_vec(py, out_k[p_idx].clone()),
        ));
    }
    Ok(py_out)
}

#[pymodule]
fn pair_margins_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(overlap_counts_rs, m)?)?;
    m.add_function(wrap_pyfunction!(pair_cosines_rs, m)?)?;
    m.add_function(wrap_pyfunction!(self_margins_rs, m)?)?;
    Ok(())
}
