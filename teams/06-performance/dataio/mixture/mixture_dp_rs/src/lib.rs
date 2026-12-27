use pyo3::prelude::*;

#[pyfunction]
fn subset_sum_dp_rs(sizes: Vec<usize>, cap: usize) -> Vec<usize> {
    let n = sizes.len();
    if cap == 0 || n == 0 {
        return Vec::new();
    }
    let words = (cap >> 6) + 1;
    let last_bit = cap & 63;
    let last_mask = if last_bit == 63 {
        u64::MAX
    } else {
        (1u64 << (last_bit + 1)) - 1
    };

    // Flat (n + 1) x words bitset table.
    let mut reach = vec![0u64; (n + 1) * words];
    reach[0] = 1u64;

    for (j, &s) in sizes.iter().enumerate() {
        let prev_off = j * words;
        let cur_off = (j + 1) * words;
        // Copy reach[j] into reach[j + 1]
        reach.copy_within(prev_off..prev_off + words, cur_off);

        if s <= cap {
            let word_shift = s >> 6;
            let bit_shift = s & 63;
            if bit_shift == 0 {
                for w in word_shift..words {
                    reach[cur_off + w] |= reach[prev_off + w - word_shift];
                }
            } else {
                let rshift = 64 - bit_shift;
                for w in word_shift..words {
                    let lo = reach[prev_off + w - word_shift] << bit_shift;
                    let hi = if w > word_shift {
                        reach[prev_off + w - word_shift - 1] >> rshift
                    } else {
                        0
                    };
                    reach[cur_off + w] |= lo | hi;
                }
            }
            reach[cur_off + words - 1] &= last_mask;
        }
    }

    // Find highest reachable sum t <= cap.
    let mut t = 0usize;
    let final_off = n * words;
    for w in (0..words).rev() {
        let val = reach[final_off + w];
        if val != 0 {
            t = (w << 6) + (63 - val.leading_zeros() as usize);
            break;
        }
    }

    let mut chosen = Vec::new();
    for j in (1..=n).rev() {
        let prev_off = (j - 1) * words;
        let bit = (reach[prev_off + (t >> 6)] >> (t & 63)) & 1;
        if bit == 0 {
            chosen.push(j - 1);
            t -= sizes[j - 1];
        }
    }
    chosen
}

#[pymodule]
fn mixture_dp_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(subset_sum_dp_rs, m)?)?;
    Ok(())
}
