#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::needles::NeedleSet;

// ── SSE2  (128-bit, __m128i) ───────────────────────────────────────

/// Returns an `__m128i` where each byte lane is `0xFF` if the corresponding
/// byte in `chunk` matches any needle, or `0x00` otherwise.
///
/// Iterates over needles with an OR-accumulator. Used for slices longer than
/// 8 elements where a const-unrolled tree is not available.
#[inline]
#[target_feature(enable = "sse2")]
pub(in crate::needles) fn eq_any_mask_dynamic_sse2(chunk: __m128i, needles: &[u8]) -> __m128i {
  let mut acc = _mm_setzero_si128();
  for &n in needles {
    acc = _mm_or_si128(acc, _mm_cmpeq_epi8(chunk, _mm_set1_epi8(n as i8)));
  }
  acc
}

/// Const-dispatch variant: unrolled balanced OR tree for 0–8 needles.
#[inline]
#[target_feature(enable = "sse2")]
pub(in crate::needles) fn eq_any_mask_const_sse2<const N: usize>(
  chunk: __m128i,
  needles: [u8; N],
) -> __m128i {
  macro_rules! cmp {
    ($i:expr) => {
      _mm_cmpeq_epi8(chunk, _mm_set1_epi8(needles[$i] as i8))
    };
  }
  match N {
    0 => _mm_setzero_si128(),
    1 => cmp!(0),
    2 => _mm_or_si128(cmp!(0), cmp!(1)),
    3 => _mm_or_si128(_mm_or_si128(cmp!(0), cmp!(1)), cmp!(2)),
    4 => _mm_or_si128(
      _mm_or_si128(cmp!(0), cmp!(1)),
      _mm_or_si128(cmp!(2), cmp!(3)),
    ),
    5 => _mm_or_si128(
      _mm_or_si128(
        _mm_or_si128(cmp!(0), cmp!(1)),
        _mm_or_si128(cmp!(2), cmp!(3)),
      ),
      cmp!(4),
    ),
    6 => _mm_or_si128(
      _mm_or_si128(
        _mm_or_si128(cmp!(0), cmp!(1)),
        _mm_or_si128(cmp!(2), cmp!(3)),
      ),
      _mm_or_si128(cmp!(4), cmp!(5)),
    ),
    7 => _mm_or_si128(
      _mm_or_si128(
        _mm_or_si128(cmp!(0), cmp!(1)),
        _mm_or_si128(cmp!(2), cmp!(3)),
      ),
      _mm_or_si128(_mm_or_si128(cmp!(4), cmp!(5)), cmp!(6)),
    ),
    8 => _mm_or_si128(
      _mm_or_si128(
        _mm_or_si128(cmp!(0), cmp!(1)),
        _mm_or_si128(cmp!(2), cmp!(3)),
      ),
      _mm_or_si128(
        _mm_or_si128(cmp!(4), cmp!(5)),
        _mm_or_si128(cmp!(6), cmp!(7)),
      ),
    ),
    _ => eq_any_mask_dynamic_sse2(chunk, &needles),
  }
}

/// Returns an `__m128i` where each byte lane is `0xFF` if the corresponding
/// byte in `chunk` is not ASCII (`0x80..=0xFF`), or `0x00` otherwise.
///
/// The non-ASCII bytes are exactly the lanes that are negative as `i8`, so one
/// signed compare against zero (`pcmpgtb`) is the whole test.
#[inline]
#[target_feature(enable = "sse2")]
pub(in crate::needles) fn high_bit_mask_sse2(chunk: __m128i) -> __m128i {
  _mm_cmplt_epi8(chunk, _mm_setzero_si128())
}

// ── AVX2  (256-bit, __m256i) ─────────────────────────────────────────────────

/// Returns a `__m256i` where each byte lane is `0xFF` if the byte in `chunk`
/// matches any needle.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
pub(in crate::needles) fn eq_any_mask_dynamic_avx2(chunk: __m256i, needles: &[u8]) -> __m256i {
  let mut acc = _mm256_setzero_si256();
  for &n in needles {
    acc = _mm256_or_si256(acc, _mm256_cmpeq_epi8(chunk, _mm256_set1_epi8(n as i8)));
  }
  acc
}

/// Const-dispatch variant for AVX2: unrolled balanced OR tree for 0–8 needles.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
pub(in crate::needles) fn eq_any_mask_const_avx2<const N: usize>(
  chunk: __m256i,
  needles: [u8; N],
) -> __m256i {
  macro_rules! cmp {
    ($i:expr) => {
      _mm256_cmpeq_epi8(chunk, _mm256_set1_epi8(needles[$i] as i8))
    };
  }
  match N {
    0 => _mm256_setzero_si256(),
    1 => cmp!(0),
    2 => _mm256_or_si256(cmp!(0), cmp!(1)),
    3 => _mm256_or_si256(_mm256_or_si256(cmp!(0), cmp!(1)), cmp!(2)),
    4 => _mm256_or_si256(
      _mm256_or_si256(cmp!(0), cmp!(1)),
      _mm256_or_si256(cmp!(2), cmp!(3)),
    ),
    5 => _mm256_or_si256(
      _mm256_or_si256(
        _mm256_or_si256(cmp!(0), cmp!(1)),
        _mm256_or_si256(cmp!(2), cmp!(3)),
      ),
      cmp!(4),
    ),
    6 => _mm256_or_si256(
      _mm256_or_si256(
        _mm256_or_si256(cmp!(0), cmp!(1)),
        _mm256_or_si256(cmp!(2), cmp!(3)),
      ),
      _mm256_or_si256(cmp!(4), cmp!(5)),
    ),
    7 => _mm256_or_si256(
      _mm256_or_si256(
        _mm256_or_si256(cmp!(0), cmp!(1)),
        _mm256_or_si256(cmp!(2), cmp!(3)),
      ),
      _mm256_or_si256(_mm256_or_si256(cmp!(4), cmp!(5)), cmp!(6)),
    ),
    8 => _mm256_or_si256(
      _mm256_or_si256(
        _mm256_or_si256(cmp!(0), cmp!(1)),
        _mm256_or_si256(cmp!(2), cmp!(3)),
      ),
      _mm256_or_si256(
        _mm256_or_si256(cmp!(4), cmp!(5)),
        _mm256_or_si256(cmp!(6), cmp!(7)),
      ),
    ),
    _ => eq_any_mask_dynamic_avx2(chunk, &needles),
  }
}

/// Returns a `__m256i` where each byte lane is `0xFF` if the byte in `chunk` is
/// not ASCII (`0x80..=0xFF`): the AVX2 form of [`high_bit_mask_sse2`].
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
pub(in crate::needles) fn high_bit_mask_avx2(chunk: __m256i) -> __m256i {
  _mm256_cmpgt_epi8(_mm256_setzero_si256(), chunk)
}

// ── AVX-512BW  (512-bit, __m512i → u64 mask) ─────────────────────────────────

/// Returns a `u64` bitmask where bit `i` is set if byte lane `i` of `chunk`
/// matches any needle. Uses `_mm512_cmpeq_epi8_mask` which returns the mask
/// directly — no `movemask` conversion needed.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
pub(in crate::needles) fn eq_any_mask_dynamic_avx512(chunk: __m512i, needles: &[u8]) -> u64 {
  let mut acc: u64 = 0;
  for &n in needles {
    acc |= _mm512_cmpeq_epi8_mask(chunk, _mm512_set1_epi8(n as i8));
  }
  acc
}

/// Const-dispatch variant for AVX-512BW: unrolled balanced OR for 0–8 needles.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
pub(in crate::needles) fn eq_any_mask_const_avx512<const N: usize>(
  chunk: __m512i,
  needles: [u8; N],
) -> u64 {
  macro_rules! cmp {
    ($i:expr) => {
      _mm512_cmpeq_epi8_mask(chunk, _mm512_set1_epi8(needles[$i] as i8))
    };
  }
  match N {
    0 => 0u64,
    1 => cmp!(0),
    2 => cmp!(0) | cmp!(1),
    3 => cmp!(0) | cmp!(1) | cmp!(2),
    4 => (cmp!(0) | cmp!(1)) | (cmp!(2) | cmp!(3)),
    5 => (cmp!(0) | cmp!(1) | cmp!(2) | cmp!(3)) | cmp!(4),
    6 => (cmp!(0) | cmp!(1) | cmp!(2) | cmp!(3)) | (cmp!(4) | cmp!(5)),
    7 => (cmp!(0) | cmp!(1) | cmp!(2) | cmp!(3)) | (cmp!(4) | cmp!(5) | cmp!(6)),
    8 => (cmp!(0) | cmp!(1) | cmp!(2) | cmp!(3)) | (cmp!(4) | cmp!(5) | cmp!(6) | cmp!(7)),
    _ => eq_any_mask_dynamic_avx512(chunk, &needles),
  }
}

/// Returns a `u64` bitmask where bit `i` is set if byte lane `i` of `chunk` is
/// not ASCII (`0x80..=0xFF`). `_mm512_movepi8_mask` copies each byte's high bit
/// straight into the mask (`vpmovb2m`), so no compare is needed.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
pub(in crate::needles) fn high_bit_mask_avx512(chunk: __m512i) -> u64 {
  _mm512_movepi8_mask(chunk)
}

// ── The mask of a needle set, per tier ──────────────────────────────────────
//
// The kernels in `crate::skip` read a needle set's mask through these, once
// per chunk. Each is `#[inline(always)]` with no `#[target_feature]` of its
// own, so it inlines into the kernel that calls it, and the tier's helpers
// above then inline into that kernel as well, leaving no call in the vector
// loop. A `#[target_feature]` function cannot be `#[inline(always)]`, and left
// to the inliner, the slice form, with its ten arms, would stay a call.

/// The SSE2 mask of `needles` over `chunk`: `0xFF` in each lane whose byte is a
/// needle, and in each non-ASCII lane when the set says so; `0x00` elsewhere.
#[inline(always)]
pub(crate) fn eq_any_mask_sse2(set: NeedleSet<'_>, chunk: __m128i) -> __m128i {
  // SAFETY: this module compiles only where `target_feature = "sse2"` holds for
  // the whole build (`needles/arch.rs`), so every CPU this code runs on has
  // SSE2, and SSE2 is all the helpers called here need.
  unsafe {
    let mask = match set.bytes() {
      [] => _mm_setzero_si128(),
      [a] => eq_any_mask_const_sse2(chunk, [*a]),
      [a, b] => eq_any_mask_const_sse2(chunk, [*a, *b]),
      [a, b, c] => eq_any_mask_const_sse2(chunk, [*a, *b, *c]),
      [a, b, c, d] => eq_any_mask_const_sse2(chunk, [*a, *b, *c, *d]),
      [a, b, c, d, e] => eq_any_mask_const_sse2(chunk, [*a, *b, *c, *d, *e]),
      [a, b, c, d, e, f] => eq_any_mask_const_sse2(chunk, [*a, *b, *c, *d, *e, *f]),
      [a, b, c, d, e, f, g] => eq_any_mask_const_sse2(chunk, [*a, *b, *c, *d, *e, *f, *g]),
      [a, b, c, d, e, f, g, h] => eq_any_mask_const_sse2(chunk, [*a, *b, *c, *d, *e, *f, *g, *h]),
      many => eq_any_mask_dynamic_sse2(chunk, many),
    };
    if set.non_ascii() {
      _mm_or_si128(mask, high_bit_mask_sse2(chunk))
    } else {
      mask
    }
  }
}

#[cfg(target_arch = "x86_64")]
pub(crate) use token::{Avx2, Avx512};

/// The proof tokens, in a module of their own: outside it nothing can build one
/// except through its `new`.
#[cfg(target_arch = "x86_64")]
mod token {
  /// Proof that the CPU has the x86-64-v3 set, the AVX2 tier's, for
  /// `eq_any_mask_avx2`.
  ///
  /// [`Avx2::new`] is the only constructor, and it is compiled with the whole
  /// set (`#[target_feature]`): the compiler lets code call it without
  /// `unsafe` only from functions compiled with every feature of it. So a value
  /// exists only where the set is present. It is zero-sized and free to pass.
  ///
  /// A token proves exactly its constructor's features: a kernel that needs
  /// more needs a token of its own. `avx2_token_covers_its_helpers` holds the
  /// helpers it unlocks to those features.
  #[derive(Clone, Copy)]
  pub(crate) struct Avx2 {
    _proof: (),
  }

  impl Avx2 {
    /// The proof, made inside code that already runs with the x86-64-v3 set.
    #[inline]
    #[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
    pub(crate) fn new() -> Self {
      Self { _proof: () }
    }
  }

  /// Proof that the CPU has the Ice Lake set, the AVX-512 tier's, for
  /// `eq_any_mask_avx512`, as [`Avx2`] is for the x86-64-v3 set.
  /// `avx512_token_covers_its_helpers` holds the helpers it unlocks to its
  /// constructor's features.
  #[derive(Clone, Copy)]
  pub(crate) struct Avx512 {
    _proof: (),
  }

  impl Avx512 {
    /// The proof, made inside code that already runs with the Ice Lake set.
    #[inline]
    #[target_feature(
      enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
    )]
    pub(crate) fn new() -> Self {
      Self { _proof: () }
    }
  }
}

/// The AVX2 mask of `needles` over `chunk`, as [`eq_any_mask_sse2`] is for
/// SSE2. The [`Avx2`] proves the CPU has the x86-64-v3 set, so this stays safe
/// and `#[inline(always)]`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn eq_any_mask_avx2(_avx2: Avx2, set: NeedleSet<'_>, chunk: __m256i) -> __m256i {
  // SAFETY: an `Avx2` exists only where the CPU has the x86-64-v3 set (see
  // `Avx2::new`), and the helpers called here are compiled with no feature
  // outside it: `avx2_token_covers_its_helpers` calls each of them without
  // `unsafe` from code compiled with exactly `Avx2::new`'s features, which
  // would not build otherwise.
  unsafe {
    let mask = match set.bytes() {
      [] => _mm256_setzero_si256(),
      [a] => eq_any_mask_const_avx2(chunk, [*a]),
      [a, b] => eq_any_mask_const_avx2(chunk, [*a, *b]),
      [a, b, c] => eq_any_mask_const_avx2(chunk, [*a, *b, *c]),
      [a, b, c, d] => eq_any_mask_const_avx2(chunk, [*a, *b, *c, *d]),
      [a, b, c, d, e] => eq_any_mask_const_avx2(chunk, [*a, *b, *c, *d, *e]),
      [a, b, c, d, e, f] => eq_any_mask_const_avx2(chunk, [*a, *b, *c, *d, *e, *f]),
      [a, b, c, d, e, f, g] => eq_any_mask_const_avx2(chunk, [*a, *b, *c, *d, *e, *f, *g]),
      [a, b, c, d, e, f, g, h] => eq_any_mask_const_avx2(chunk, [*a, *b, *c, *d, *e, *f, *g, *h]),
      many => eq_any_mask_dynamic_avx2(chunk, many),
    };
    if set.non_ascii() {
      _mm256_or_si256(mask, high_bit_mask_avx2(chunk))
    } else {
      mask
    }
  }
}

/// The AVX-512BW mask of `needles` over `chunk`, as a bitmask: bit `i` is set
/// when byte lane `i` is a needle, or is non-ASCII and the set says so. The
/// [`Avx512`] proves the CPU has the Ice Lake set, so this stays safe and
/// `#[inline(always)]`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn eq_any_mask_avx512(_avx512: Avx512, set: NeedleSet<'_>, chunk: __m512i) -> u64 {
  // SAFETY: an `Avx512` exists only where the CPU has the Ice Lake set (see
  // `Avx512::new`), and the helpers called here are compiled with no feature
  // outside it: `avx512_token_covers_its_helpers` calls each of them without
  // `unsafe` from code compiled with exactly `Avx512::new`'s features, which
  // would not build otherwise.
  unsafe {
    let mask = match set.bytes() {
      [] => 0,
      [a] => eq_any_mask_const_avx512(chunk, [*a]),
      [a, b] => eq_any_mask_const_avx512(chunk, [*a, *b]),
      [a, b, c] => eq_any_mask_const_avx512(chunk, [*a, *b, *c]),
      [a, b, c, d] => eq_any_mask_const_avx512(chunk, [*a, *b, *c, *d]),
      [a, b, c, d, e] => eq_any_mask_const_avx512(chunk, [*a, *b, *c, *d, *e]),
      [a, b, c, d, e, f] => eq_any_mask_const_avx512(chunk, [*a, *b, *c, *d, *e, *f]),
      [a, b, c, d, e, f, g] => eq_any_mask_const_avx512(chunk, [*a, *b, *c, *d, *e, *f, *g]),
      [a, b, c, d, e, f, g, h] => eq_any_mask_const_avx512(chunk, [*a, *b, *c, *d, *e, *f, *g, *h]),
      many => eq_any_mask_dynamic_avx512(chunk, many),
    };
    if set.non_ascii() {
      mask | high_bit_mask_avx512(chunk)
    } else {
      mask
    }
  }
}

// ── Token coverage, checked by the compiler ─────────────────────────────────
//
// Each function below is compiled with exactly its token's `new` attribute and
// calls that token's three helpers, with zeroed arguments, without `unsafe`.
// A `#[target_feature]` function is safe to call only from code compiled with
// every feature it is, so if a helper ever named a feature outside `new`'s
// list, its call here would need `unsafe` and the crate would not build. They
// are never called.

/// The [`Avx2`] token's helpers, called from code with exactly `Avx2::new`'s
/// features.
#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn avx2_token_covers_its_helpers() {
  let chunk = _mm256_setzero_si256();
  let _ = eq_any_mask_dynamic_avx2(chunk, &[]);
  let _ = eq_any_mask_const_avx2(chunk, [0u8; 1]);
  let _ = high_bit_mask_avx2(chunk);
}

/// The [`Avx512`] token's helpers, called from code with exactly
/// `Avx512::new`'s features.
#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
fn avx512_token_covers_its_helpers() {
  let chunk = _mm512_setzero_si512();
  let _ = eq_any_mask_dynamic_avx512(chunk, &[]);
  let _ = eq_any_mask_const_avx512(chunk, [0u8; 1]);
  let _ = high_bit_mask_avx512(chunk);
}
