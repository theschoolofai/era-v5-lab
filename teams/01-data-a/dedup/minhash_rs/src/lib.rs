use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

#[inline(always)]
fn splitmix64(mut z: u64) -> u64 {
    z ^= z >> 30;
    z = z.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z ^= z >> 27;
    z = z.wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[pyfunction]
fn signature_u64<'py>(
    py: Python<'py>,
    s: PyReadonlyArray1<'py, u64>,
    a: PyReadonlyArray1<'py, u64>,
    b: PyReadonlyArray1<'py, u64>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let s_slice = s.as_slice()?;
    let a_slice = a.as_slice()?;
    let b_slice = b.as_slice()?;
    let h_len = a_slice.len();
    let mut out = vec![u64::MAX; h_len];

    if !s_slice.is_empty() {
        for (h, out_val) in out.iter_mut().enumerate() {
            let ah = a_slice[h];
            let bh = b_slice[h];
            let mut m = u64::MAX;
            for &x in s_slice {
                let v = splitmix64(x.wrapping_mul(ah).wrapping_add(bh));
                if v < m {
                    m = v;
                }
            }
            *out_val = m;
        }
    }

    Ok(PyArray1::from_vec(py, out))
}

#[pymodule]
fn minhash_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(signature_u64, m)?)?;
    Ok(())
}
