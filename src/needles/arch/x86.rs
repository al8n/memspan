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

// ── The mask of a needle set, per tier ──────────────────────────────────────
//
// The kernels in `crate::skip` read a needle set's mask through these, once
// per chunk. Each is `#[inline(always)]` with no `#[target_feature]` of its
// own and expands the 0–8 needle balanced OR trees directly, so fixed-size
// needle arrays fold to their single arm and never emit an out-of-line call
// inside a 4× vector loop.

/// The SSE2 mask of `needles` over `chunk`: bit 7 of each byte lane is `1` if
/// that byte is a needle (or is non-ASCII when `set.non_ascii()` holds), and
/// `0` otherwise.
///
/// Callers combine masks only with bitwise operations and extract them via
/// `_mm_movemask_epi8`, which reads bit 7 of each byte lane; ORing `chunk`
/// directly avoids a signed compare against zero when `set.non_ascii()` holds.
#[inline(always)]
pub(crate) fn eq_any_mask_sse2(set: NeedleSet<'_>, chunk: __m128i) -> __m128i {
  // SAFETY: this module compiles only where `target_feature = "sse2"` holds for
  // the whole build (`needles/arch.rs`), so every CPU this code runs on has
  // SSE2, and every intrinsic and helper called here needs only SSE2.
  unsafe {
    macro_rules! cmp {
      ($b:expr) => {
        _mm_cmpeq_epi8(chunk, _mm_set1_epi8($b as i8))
      };
    }
    let mask = match set.bytes() {
      [] => _mm_setzero_si128(),
      [a] => cmp!(*a),
      [a, b] => _mm_or_si128(cmp!(*a), cmp!(*b)),
      [a, b, c] => _mm_or_si128(_mm_or_si128(cmp!(*a), cmp!(*b)), cmp!(*c)),
      [a, b, c, d] => _mm_or_si128(
        _mm_or_si128(cmp!(*a), cmp!(*b)),
        _mm_or_si128(cmp!(*c), cmp!(*d)),
      ),
      [a, b, c, d, e] => _mm_or_si128(
        _mm_or_si128(
          _mm_or_si128(cmp!(*a), cmp!(*b)),
          _mm_or_si128(cmp!(*c), cmp!(*d)),
        ),
        cmp!(*e),
      ),
      [a, b, c, d, e, f] => _mm_or_si128(
        _mm_or_si128(
          _mm_or_si128(cmp!(*a), cmp!(*b)),
          _mm_or_si128(cmp!(*c), cmp!(*d)),
        ),
        _mm_or_si128(cmp!(*e), cmp!(*f)),
      ),
      [a, b, c, d, e, f, g] => _mm_or_si128(
        _mm_or_si128(
          _mm_or_si128(cmp!(*a), cmp!(*b)),
          _mm_or_si128(cmp!(*c), cmp!(*d)),
        ),
        _mm_or_si128(_mm_or_si128(cmp!(*e), cmp!(*f)), cmp!(*g)),
      ),
      [a, b, c, d, e, f, g, h] => _mm_or_si128(
        _mm_or_si128(
          _mm_or_si128(cmp!(*a), cmp!(*b)),
          _mm_or_si128(cmp!(*c), cmp!(*d)),
        ),
        _mm_or_si128(
          _mm_or_si128(cmp!(*e), cmp!(*f)),
          _mm_or_si128(cmp!(*g), cmp!(*h)),
        ),
      ),
      many => eq_any_mask_dynamic_sse2(chunk, many),
    };
    if set.non_ascii() {
      _mm_or_si128(mask, chunk)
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
  /// intrinsics and helpers it unlocks to those features.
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
  /// `avx512_token_covers_its_helpers` holds the intrinsics and helpers it
  /// unlocks to those features.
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
  // `Avx2::new`), and every intrinsic and helper called here needs no feature
  // outside it: `avx2_token_covers_its_helpers` calls each of them without
  // `unsafe` from code compiled with exactly `Avx2::new`'s features, which
  // would not build otherwise.
  unsafe {
    macro_rules! cmp {
      ($b:expr) => {
        _mm256_cmpeq_epi8(chunk, _mm256_set1_epi8($b as i8))
      };
    }
    let mask = match set.bytes() {
      [] => _mm256_setzero_si256(),
      [a] => cmp!(*a),
      [a, b] => _mm256_or_si256(cmp!(*a), cmp!(*b)),
      [a, b, c] => _mm256_or_si256(_mm256_or_si256(cmp!(*a), cmp!(*b)), cmp!(*c)),
      [a, b, c, d] => _mm256_or_si256(
        _mm256_or_si256(cmp!(*a), cmp!(*b)),
        _mm256_or_si256(cmp!(*c), cmp!(*d)),
      ),
      [a, b, c, d, e] => _mm256_or_si256(
        _mm256_or_si256(
          _mm256_or_si256(cmp!(*a), cmp!(*b)),
          _mm256_or_si256(cmp!(*c), cmp!(*d)),
        ),
        cmp!(*e),
      ),
      [a, b, c, d, e, f] => _mm256_or_si256(
        _mm256_or_si256(
          _mm256_or_si256(cmp!(*a), cmp!(*b)),
          _mm256_or_si256(cmp!(*c), cmp!(*d)),
        ),
        _mm256_or_si256(cmp!(*e), cmp!(*f)),
      ),
      [a, b, c, d, e, f, g] => _mm256_or_si256(
        _mm256_or_si256(
          _mm256_or_si256(cmp!(*a), cmp!(*b)),
          _mm256_or_si256(cmp!(*c), cmp!(*d)),
        ),
        _mm256_or_si256(_mm256_or_si256(cmp!(*e), cmp!(*f)), cmp!(*g)),
      ),
      [a, b, c, d, e, f, g, h] => _mm256_or_si256(
        _mm256_or_si256(
          _mm256_or_si256(cmp!(*a), cmp!(*b)),
          _mm256_or_si256(cmp!(*c), cmp!(*d)),
        ),
        _mm256_or_si256(
          _mm256_or_si256(cmp!(*e), cmp!(*f)),
          _mm256_or_si256(cmp!(*g), cmp!(*h)),
        ),
      ),
      many => eq_any_mask_dynamic_avx2(chunk, many),
    };
    if set.non_ascii() {
      _mm256_or_si256(mask, chunk)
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
  // `Avx512::new`), and every intrinsic and helper called here needs no feature
  // outside it: `avx512_token_covers_its_helpers` calls each of them without
  // `unsafe` from code compiled with exactly `Avx512::new`'s features, which
  // would not build otherwise.
  unsafe {
    macro_rules! cmp {
      ($b:expr) => {
        _mm512_cmpeq_epi8_mask(chunk, _mm512_set1_epi8($b as i8))
      };
    }
    let mask = match set.bytes() {
      [] => 0u64,
      [a] => cmp!(*a),
      [a, b] => cmp!(*a) | cmp!(*b),
      [a, b, c] => cmp!(*a) | cmp!(*b) | cmp!(*c),
      [a, b, c, d] => (cmp!(*a) | cmp!(*b)) | (cmp!(*c) | cmp!(*d)),
      [a, b, c, d, e] => ((cmp!(*a) | cmp!(*b)) | (cmp!(*c) | cmp!(*d))) | cmp!(*e),
      [a, b, c, d, e, f] => ((cmp!(*a) | cmp!(*b)) | (cmp!(*c) | cmp!(*d))) | (cmp!(*e) | cmp!(*f)),
      [a, b, c, d, e, f, g] => {
        ((cmp!(*a) | cmp!(*b)) | (cmp!(*c) | cmp!(*d))) | ((cmp!(*e) | cmp!(*f)) | cmp!(*g))
      }
      [a, b, c, d, e, f, g, h] => {
        ((cmp!(*a) | cmp!(*b)) | (cmp!(*c) | cmp!(*d)))
          | ((cmp!(*e) | cmp!(*f)) | (cmp!(*g) | cmp!(*h)))
      }
      many => eq_any_mask_dynamic_avx512(chunk, many),
    };
    if set.non_ascii() {
      mask | _mm512_movepi8_mask(chunk)
    } else {
      mask
    }
  }
}

// ── Token coverage, checked by the compiler ─────────────────────────────────
//
// Each function below is compiled with exactly its token's `new` attribute and
// calls that token's intrinsics and helpers, with zeroed arguments, without
// `unsafe`. A `#[target_feature]` function or intrinsic is safe to call only
// from code compiled with every feature it requires, so if any call ever named
// a feature outside `new`'s list, its call here would need `unsafe` and the
// crate would not build. They are never called.

/// The [`Avx2`] token's intrinsics and helpers, called from code with exactly
/// `Avx2::new`'s features.
#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn avx2_token_covers_its_helpers() {
  let chunk = _mm256_setzero_si256();
  let _ = _mm256_or_si256(chunk, _mm256_cmpeq_epi8(chunk, _mm256_set1_epi8(0)));
  let _ = eq_any_mask_dynamic_avx2(chunk, &[]);
}

/// The [`Avx512`] token's intrinsics and helpers, called from code with
/// exactly `Avx512::new`'s features.
#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
fn avx512_token_covers_its_helpers() {
  let chunk = _mm512_setzero_si512();
  let _ = _mm512_cmpeq_epi8_mask(chunk, _mm512_set1_epi8(0));
  let _ = _mm512_movepi8_mask(chunk);
  let _ = eq_any_mask_dynamic_avx512(chunk, &[]);
}
