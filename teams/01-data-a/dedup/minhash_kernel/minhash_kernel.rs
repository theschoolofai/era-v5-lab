//! MinHash signature kernel: the same arithmetic as `signature()` in `dedup/minhash_overlap.py`, in Rust.
//!
//! For each of `hashes` hash functions, the smallest value of `mix(shingle * a + b)` over the document's shingles,
//! every operation a wrapping 64-bit operation, `mix` the splitmix64 finaliser. A document without shingles gives
//! `u64::MAX` for every hash function. The result is bit for bit what the NumPy code gives (the tests compare them).
//!
//! Standard library only: no crates, no build system beyond `rustc` (see `dedup/minhash_native.py build`). The
//! functions are called through ctypes, so the interface is plain C and nothing here may panic or unwind.

#![deny(unsafe_op_in_unsafe_fn)]

/// Bumped when the signature of an exported function changes; `minhash_native.py` refuses another number.
const ABI_VERSION: u32 = 1;

/// splitmix64 finaliser, the same as `mix()` in `minhash_overlap.py`.
#[inline(always)]
fn mix(mut z: u64) -> u64 {
    z ^= z >> 30;
    z = z.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z ^= z >> 27;
    z = z.wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// One hash function's minimum over the shingles.
#[inline(always)]
fn minimum_one(shingles: &[u64], a: u64, b: u64) -> u64 {
    let mut m = u64::MAX;
    for &s in shingles {
        let v = mix(s.wrapping_mul(a).wrapping_add(b));
        if v < m {
            m = v;
        }
    }
    m
}

/// `out[j]` = the minimum for hash function j. Four functions at a time, so the processor has four independent
/// chains to work on; the remaining one to three go one by one. The order does not change any value.
fn signature(shingles: &[u64], a: &[u64], b: &[u64], out: &mut [u64]) {
    let mut j = 0;
    while j + 4 <= out.len() {
        let (mut m0, mut m1, mut m2, mut m3) = (u64::MAX, u64::MAX, u64::MAX, u64::MAX);
        let (a0, a1, a2, a3) = (a[j], a[j + 1], a[j + 2], a[j + 3]);
        let (b0, b1, b2, b3) = (b[j], b[j + 1], b[j + 2], b[j + 3]);
        for &s in shingles {
            let v0 = mix(s.wrapping_mul(a0).wrapping_add(b0));
            let v1 = mix(s.wrapping_mul(a1).wrapping_add(b1));
            let v2 = mix(s.wrapping_mul(a2).wrapping_add(b2));
            let v3 = mix(s.wrapping_mul(a3).wrapping_add(b3));
            if v0 < m0 {
                m0 = v0;
            }
            if v1 < m1 {
                m1 = v1;
            }
            if v2 < m2 {
                m2 = v2;
            }
            if v3 < m3 {
                m3 = v3;
            }
        }
        out[j] = m0;
        out[j + 1] = m1;
        out[j + 2] = m2;
        out[j + 3] = m3;
        j += 4;
    }
    while j < out.len() {
        out[j] = minimum_one(shingles, a[j], b[j]);
        j += 1;
    }
}

/// The interface version (`ABI_VERSION`).
#[no_mangle]
pub extern "C" fn minhash_abi_version() -> u32 {
    ABI_VERSION
}

/// Writes the signature of `n` shingles into `out[0..hashes]`, with the hash parameters `a[0..hashes]`, `b[0..hashes]`.
/// Returns 0 on success, 1 when a pointer is null (`shingles` may be null only when `n` is 0), 2 when `hashes` is 0,
/// 3 when a pointer is not aligned to 8 bytes (a `u64` slice built from such a pointer is undefined behaviour in Rust).
///
/// # Safety
/// `shingles` must point to `n` readable u64, `a` and `b` to `hashes` readable u64 and `out` to `hashes` writable u64.
/// `out` must not overlap the inputs.
#[no_mangle]
pub unsafe extern "C" fn minhash_signature(
    shingles: *const u64,
    n: usize,
    a: *const u64,
    b: *const u64,
    hashes: usize,
    out: *mut u64,
) -> i32 {
    if hashes == 0 {
        return 2;
    }
    if a.is_null() || b.is_null() || out.is_null() || (n > 0 && shingles.is_null()) {
        return 1;
    }
    let unaligned = |p: usize| p % std::mem::align_of::<u64>() != 0;
    if unaligned(a as usize) || unaligned(b as usize) || unaligned(out as usize) || (n > 0 && unaligned(shingles as usize)) {
        return 3;
    }
    let shingles: &[u64] = if n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(shingles, n) }
    };
    let a = unsafe { std::slice::from_raw_parts(a, hashes) };
    let b = unsafe { std::slice::from_raw_parts(b, hashes) };
    let out = unsafe { std::slice::from_raw_parts_mut(out, hashes) };
    signature(shingles, a, b, out);
    0
}
