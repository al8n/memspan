//! AVX2 (256-bit) implementations of `skip_until`, `skip_while`, and the
//! specialized ASCII-class scanners.
//!
//! Chunk size doubles to 32 bytes vs SSE2; after a first-chunk fast path the
//! 4× unrolled main loop covers 128 bytes per iteration. `_mm256_movemask_epi8`
//! returns a 32-bit integer, so `trailing_zeros()` gives the position directly.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::Needles;
use crate::class::table::{ClassTable, TableForm, UNIVERSAL_BIT_MASK_32};
use crate::needles::NeedleSet;
use crate::needles::arch::x86::{Avx2, eq_any_mask_avx2};

const CHUNK: usize = 32;

/// Scalar probe width before the needle vector loop for fixed-count sets
/// (`u8`, `[u8; N]`) in `skip_until`.
///
/// Measured by `.github/workflows/exit-test.yml` (`needle_probes=0,8,16,32,64`,
/// run `50624540053`) across EPYC 7763, EPYC 9V45, Xeon 8573C and Xeon 6975P-C:
///
/// | probe | EPYC 7763 max (gm) | EPYC 9V45 max (gm) | Xeon 8573C max (gm) | Xeon 6975P-C max (gm) |
/// |-------|--------------------|--------------------|---------------------|-----------------------|
/// | 32    | 3.39x (1.13x)      | 2.85x (1.03x)      | 4.44x (1.22x)       | 3.18x (1.10x)         |
/// | 16    | 3.32x (1.05x)      | 2.87x (0.96x)      | 4.38x (1.08x)       | 3.06x (1.02x)         |
/// | 8     | 2.68x (0.92x)      | 2.77x (0.89x)      | 3.08x (0.94x)       | 2.58x (0.91x)         |
/// | **0** | **1.61x (0.88x)**  | **2.04x (0.92x)**  | **1.63x (0.89x)**   | **1.65x (0.89x)**     |
const NEEDLE_PROBE: usize = super::needle_probe(0, CHUNK);

/// Scalar probe width for dynamic `&[u8]` slice needles (up to 8 bytes) in
/// `skip_until` and for small-set `skip_while`.
///
/// On runtime slice sets (`graphql_ignored`, `quote_or_escape`) and short-run
/// `skip_while` (`pretty_json`), width 0 regressed 1.35x–2.48x against width
/// `CHUNK` in run `50624540053`, while width 8 held 0.80x–1.11x across all
/// four x86 models. Overridden uniformly when `memspan_needle_probe` is set.
const SHORT_NEEDLE_PROBE: usize = super::needle_probe(8, CHUNK);

/// Scalar probe width for needle sets with more than 8 underlying needle bytes.
///
/// Above 8 needles, the vector loop falls back to a linear per-needle compare
/// chain while the scalar probe uses the word-at-a-time lookup table in
/// `needles.rs`; keeping the full-chunk probe avoids linear-in-needles work on
/// short hits and single-chunk inputs. Overridden uniformly when
/// `memspan_needle_probe` is set.
const LARGE_NEEDLE_PROBE: usize = super::needle_probe(CHUNK, CHUNK);

const _: () =
  assert!(NEEDLE_PROBE <= CHUNK && SHORT_NEEDLE_PROBE <= CHUNK && LARGE_NEEDLE_PROBE <= CHUNK);
const _: () = assert!(
  super::NEEDLE_PROBE_OVERRIDE.is_some()
    || (NEEDLE_PROBE == 0 && SHORT_NEEDLE_PROBE == 8 && LARGE_NEEDLE_PROBE == CHUNK),
  "AVX2 pins NEEDLE_PROBE=0, SHORT_NEEDLE_PROBE=8 and LARGE_NEEDLE_PROBE=CHUNK (see doc comment)."
);

/// Minimum class cost (`bytes + 2 * ranges`) to select the nibble-table path
/// for [`TableForm::Rectangles`].
///
/// Confirmed at (5, 7) across EPYC 7763, EPYC 9V74, EPYC 9V45, Xeon 8573C and
/// Xeon 6975P-C (`.github/workflows/exit-test.yml` run `50629941239`): cost-3
/// and cost-4 classes (`boundary_3b`, `boundary_4b`) lose 1.11x–1.52x with
/// tables, while cost-5 `FieldContent`, cost-9 `Universal` (0.53x–0.63x at
/// 64 KiB) and cost-21 `Tchar` (0.19x–0.26x) win.
const TABLE_MIN: usize = super::table_min(5);
/// Minimum class cost to select the nibble-table path for [`TableForm::Universal`].
const TABLE_MIN_UNIVERSAL: usize = super::table_min(7);
/// Scalar probe width before the nibble-table vector loop.
///
/// Measured by `.github/workflows/exit-test.yml` (`table_probes=0,4,8,16,32,64`,
/// run `50627341929`) across EPYC 7763, EPYC 9V45 and Xeon 6975P-C:
///
/// | probe | EPYC 7763 max (gm) | EPYC 9V45 max (gm) | Xeon 6975P-C max (gm) |
/// |-------|--------------------|--------------------|-----------------------|
/// | 32    | 5.46x (1.26x)      | 5.40x (1.10x)      | 4.00x (1.10x)         |
/// | 16    | 3.42x (1.00x)      | 3.64x (0.89x)      | 2.88x (0.92x)         |
/// | 8     | 2.41x (0.83x)      | 2.60x (0.83x)      | 2.33x (0.83x)         |
/// | 4     | 1.87x (0.71x)      | 1.78x (0.63x)      | 1.69x (0.74x)         |
/// | **0** | **1.40x (0.77x)**  | **1.31x (0.78x)**  | **1.36x (0.77x)**     |
const TABLE_PROBE: usize = super::table_probe(0, CHUNK);

const _: () = assert!(TABLE_PROBE <= CHUNK);
const _: () = assert!(
  super::TABLE_MIN_OVERRIDE.is_some() || (TABLE_MIN == 5 && TABLE_MIN_UNIVERSAL == 7),
  "AVX2 table cost bars are pinned at (5, 7) (see doc comment)."
);
const _: () = assert!(
  super::TABLE_PROBE_OVERRIDE.is_some() || TABLE_PROBE == 0,
  "AVX2 TABLE_PROBE is pinned at 0 (see doc comment)."
);

/// Bytes classified scalar before the vector loop, narrower than one chunk.
///
/// See [`crate::skip::class_probe`]. The probe scans a slice of
/// compile-time-constant length, so LLVM unrolls it into one copy of the
/// predicate per byte and rebuilds each copy after the first as a
/// short-circuit branch tree. A caller whose run lengths vary — which is what
/// lexing is — enters a different copy on every call and mispredicts in all of
/// them. The cost tracks the number of predicate *terms* rather than the
/// number of bytes, which is why it lands on the two identifier classes and
/// leaves the single-range classes alone.
///
/// Measured by `.github/workflows/probe-sweep.yml` (run `31298019336`) on an
/// AMD EPYC 7763, two interleaved rounds per width, as a ratio to a plain
/// scalar `position` loop measured in the same run. Above 1.00 is slower than
/// the code the scanner replaced:
///
/// | probe | `skip_ident` | `skip_ident_start` |
/// |-------|--------------|--------------------|
/// | 32    | 1.59         | 1.24               |
/// | 16    | 1.17         | 1.09               |
/// | **8** | **0.96**     | 1.11               |
/// | 4     | 1.04         | 1.21               |
///
/// Eight is the only width measured that puts `skip_ident` back under the
/// scalar loop, and that is what selects it. `skip_ident_start` is above 1.00
/// at every width tested, so no width tested makes it a win; preferring 16 for
/// its 1.09 over 8's 1.11 would be a choice between two losses, and the
/// sweep's one shared synthetic schedule does not license that. The decision
/// rests on `skip_ident` crossing parity.
///
/// The other thirteen classes win at every width and are not what this
/// constant was chosen for. Those rows come from the same shared schedule and
/// must not be summed: an equal-weight version of it reversed the direction on
/// fourteen of fifteen of them.
const CLASS_PROBE: usize = super::class_probe(8, CHUNK);

// The safety bound holds in every build, sweep legs included: the kernels slice
// `&input[..CLASS_PROBE]` behind a `len >= CHUNK` guard. The shipped width is a
// separate claim and a sweep leg deliberately changes it; see
// `super::CLASS_PROBE_OVERRIDE`.
const _: () = assert!(CLASS_PROBE > 0 && CLASS_PROBE <= CHUNK);

const _: () = assert!(
  super::CLASS_PROBE_OVERRIDE != 0 || CLASS_PROBE == 8,
  "AVX2 ships an 8-byte ASCII-class probe. Widening it reverts a measured \
   narrowing that no test in this crate can fail on, so it fails here instead. \
   The sweep table that chose 8 is in `CLASS_PROBE`'s doc comment above; moving \
   this number means editing that comment in the same commit."
);

#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
pub(crate) fn range_mask(chunk: __m256i, lo: u8, hi: u8) -> __m256i {
  let x = _mm256_sub_epi8(chunk, _mm256_set1_epi8(lo as i8));
  let limit = _mm256_set1_epi8(hi.wrapping_sub(lo) as i8);
  _mm256_cmpeq_epi8(x, _mm256_min_epu8(x, limit))
}

// ── per-class mask functions ─────────────────────────────────────────────────

#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn binary_mask(c: __m256i) -> __m256i {
  range_mask(c, b'0', b'1')
}

#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn octal_digit_mask(c: __m256i) -> __m256i {
  range_mask(c, b'0', b'7')
}

#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn digit_mask(c: __m256i) -> __m256i {
  range_mask(c, b'0', b'9')
}

#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn hex_digit_mask(c: __m256i) -> __m256i {
  let digit = digit_mask(c);
  let lower = _mm256_or_si256(c, _mm256_set1_epi8(0x20u8 as i8));
  let alpha = range_mask(lower, b'a', b'f');
  _mm256_or_si256(digit, alpha)
}

#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn whitespace_mask(c: __m256i) -> __m256i {
  let sp = _mm256_cmpeq_epi8(c, _mm256_set1_epi8(b' ' as i8));
  let tab = _mm256_cmpeq_epi8(c, _mm256_set1_epi8(b'\t' as i8));
  let nl = _mm256_cmpeq_epi8(c, _mm256_set1_epi8(b'\n' as i8));
  let cr = _mm256_cmpeq_epi8(c, _mm256_set1_epi8(b'\r' as i8));
  _mm256_or_si256(_mm256_or_si256(sp, tab), _mm256_or_si256(nl, cr))
}

#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn alpha_mask(c: __m256i) -> __m256i {
  let lower = _mm256_or_si256(c, _mm256_set1_epi8(0x20u8 as i8));
  range_mask(lower, b'a', b'z')
}

#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn alphanumeric_mask(c: __m256i) -> __m256i {
  _mm256_or_si256(alpha_mask(c), digit_mask(c))
}

#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn ident_start_mask(c: __m256i) -> __m256i {
  _mm256_or_si256(
    alpha_mask(c),
    _mm256_cmpeq_epi8(c, _mm256_set1_epi8(b'_' as i8)),
  )
}

#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn ident_mask(c: __m256i) -> __m256i {
  _mm256_or_si256(
    alphanumeric_mask(c),
    _mm256_cmpeq_epi8(c, _mm256_set1_epi8(b'_' as i8)),
  )
}

#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn lower_mask(c: __m256i) -> __m256i {
  range_mask(c, b'a', b'z')
}

#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn upper_mask(c: __m256i) -> __m256i {
  range_mask(c, b'A', b'Z')
}

/// Every non-ASCII byte already has bit 7 set (`0x80..=0xFF`), and `movemask`
/// reads only bit 7 of each lane.
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn non_ascii_mask(c: __m256i) -> __m256i {
  c
}

#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn ascii_graphic_mask(c: __m256i) -> __m256i {
  range_mask(c, 0x21, 0x7E)
}

#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn ascii_control_mask(c: __m256i) -> __m256i {
  let ctrl = range_mask(c, 0x00, 0x1F);
  let del = _mm256_cmpeq_epi8(c, _mm256_set1_epi8(0x7F_u8 as i8));
  _mm256_or_si256(ctrl, del)
}

#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn movemask(m: __m256i) -> u32 {
  _mm256_movemask_epi8(m) as u32
}

/// Loads a bounds-proved `CHUNK`-byte array with an unaligned AVX2 load.
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn load_chunk(bytes: &[u8; CHUNK]) -> __m256i {
  // SAFETY: `bytes` is `CHUNK` readable bytes, exactly the width `_mm256_loadu_si256`
  // reads, and the load needs no alignment.
  unsafe { _mm256_loadu_si256(bytes.as_ptr().cast()) }
}

/// Aligned 4×-unrolled AVX2 tail for [`skip_ascii`] on inputs longer than
/// `4 * CHUNK` bytes (or `2 * CHUNK` when a full-chunk probe already verified
/// the first chunk).
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn skip_ascii_long<const SWAR_HEAD: bool, const CHECK_FIRST: bool>(input: &[u8]) -> usize {
  if SWAR_HEAD && let Some(first8) = input.first_chunk::<8>() {
    let hi = u64::from_le_bytes(*first8) & 0x8080_8080_8080_8080;
    if hi != 0 {
      return (hi.trailing_zeros() / 8) as usize;
    }
  }
  if CHECK_FIRST {
    let Some(first) = input.first_chunk::<CHUNK>() else {
      return super::cold_prefix_len_with(input, super::prefix_len_ascii);
    };
    let bits = movemask(load_chunk(first));
    if bits != 0 {
      return bits.trailing_zeros() as usize;
    }
  }

  let len = input.len();
  let base_addr = input.as_ptr().addr();
  let align_off = CHUNK - (base_addr & (CHUNK - 1));
  let Some(aligned) = input.get(align_off..) else {
    return super::cold_prefix_len_with(input, super::prefix_len_ascii);
  };
  let (chunks, tail) = aligned.as_chunks::<CHUNK>();
  let (quads, rest) = chunks.as_chunks::<4>();
  for [b0, b1, b2, b3] in quads {
    let c0 = load_chunk(b0);
    let c1 = load_chunk(b1);
    let c2 = load_chunk(b2);
    let c3 = load_chunk(b3);
    if movemask(_mm256_or_si256(
      _mm256_or_si256(c0, c1),
      _mm256_or_si256(c2, c3),
    )) != 0
    {
      let base = b0.as_ptr().addr().wrapping_sub(base_addr);
      let k0 = movemask(c0);
      if k0 != 0 {
        return base + k0.trailing_zeros() as usize;
      }
      let k1 = movemask(c1);
      if k1 != 0 {
        return base + CHUNK + k1.trailing_zeros() as usize;
      }
      let k2 = movemask(c2);
      if k2 != 0 {
        return base + 2 * CHUNK + k2.trailing_zeros() as usize;
      }
      let k3 = movemask(c3);
      return base + 3 * CHUNK + k3.trailing_zeros() as usize;
    }
  }

  for b in rest {
    let bits = movemask(load_chunk(b));
    if bits != 0 {
      return b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize;
    }
  }

  if !tail.is_empty() {
    let Some(last) = input.last_chunk::<CHUNK>() else {
      return super::cold_prefix_len_with(input, super::prefix_len_ascii);
    };
    let bits = movemask(load_chunk(last));
    if bits != 0 {
      return (len - CHUNK) + bits.trailing_zeros() as usize;
    }
  }
  len
}

/// Aligned 4×-unrolled AVX2 nibble-table tail for [`skip_while_class`].
/// Precondition: `input.len() > 2 * CHUNK` and every byte in `input[..CHUNK]`
/// belongs to `C`.
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn skip_while_class_table_long<C: crate::ClassSpec>(input: &[u8]) -> usize {
  let len = input.len();
  if len <= 3 * CHUNK {
    let (Some(front), Some(b2)) = (
      input.first_chunk::<{ 2 * CHUNK }>(),
      input.last_chunk::<CHUNK>(),
    ) else {
      return super::cold_prefix_len_with(input, super::prefix_len_class::<C>);
    };
    let Some(b1) = front.last_chunk::<CHUNK>() else {
      return super::cold_prefix_len_with(input, super::prefix_len_class::<C>);
    };
    let nm1 = table_non_match_mask::<C>(load_chunk(b1));
    let nm2 = table_non_match_mask::<C>(load_chunk(b2));
    if movemask(_mm256_or_si256(nm1, nm2)) == 0 {
      return len;
    }
    let k1 = movemask(nm1);
    if k1 != 0 {
      return CHUNK + k1.trailing_zeros() as usize;
    }
    let k2 = movemask(nm2);
    return (len - CHUNK) + k2.trailing_zeros() as usize;
  }
  if len <= 4 * CHUNK {
    let (Some(front), Some(back)) = (
      input.first_chunk::<{ 2 * CHUNK }>(),
      input.last_chunk::<{ 2 * CHUNK }>(),
    ) else {
      return super::cold_prefix_len_with(input, super::prefix_len_class::<C>);
    };
    let (Some(b1), Some(b2), Some(b3)) = (
      front.last_chunk::<CHUNK>(),
      back.first_chunk::<CHUNK>(),
      back.last_chunk::<CHUNK>(),
    ) else {
      return super::cold_prefix_len_with(input, super::prefix_len_class::<C>);
    };
    let nm1 = table_non_match_mask::<C>(load_chunk(b1));
    let nm2 = table_non_match_mask::<C>(load_chunk(b2));
    let nm3 = table_non_match_mask::<C>(load_chunk(b3));
    if movemask(_mm256_or_si256(_mm256_or_si256(nm1, nm2), nm3)) == 0 {
      return len;
    }
    let k1 = movemask(nm1);
    if k1 != 0 {
      return CHUNK + k1.trailing_zeros() as usize;
    }
    let k2 = movemask(nm2);
    if k2 != 0 {
      return (len - 2 * CHUNK) + k2.trailing_zeros() as usize;
    }
    let k3 = movemask(nm3);
    return (len - CHUNK) + k3.trailing_zeros() as usize;
  }

  let base_addr = input.as_ptr().addr();
  let align_off = CHUNK - (base_addr & (CHUNK - 1));
  let Some(aligned) = input.get(align_off..) else {
    return super::cold_prefix_len_with(input, super::prefix_len_class::<C>);
  };
  let (chunks, tail) = aligned.as_chunks::<CHUNK>();
  let (quads, rest) = chunks.as_chunks::<4>();
  for [b0, b1, b2, b3] in quads {
    let nm0 = table_non_match_mask::<C>(load_chunk(b0));
    let nm1 = table_non_match_mask::<C>(load_chunk(b1));
    let nm2 = table_non_match_mask::<C>(load_chunk(b2));
    let nm3 = table_non_match_mask::<C>(load_chunk(b3));
    let combined = _mm256_or_si256(_mm256_or_si256(nm0, nm1), _mm256_or_si256(nm2, nm3));
    if movemask(combined) != 0 {
      let base = b0.as_ptr().addr().wrapping_sub(base_addr);
      let k0 = movemask(nm0);
      if k0 != 0 {
        return base + k0.trailing_zeros() as usize;
      }
      let k1 = movemask(nm1);
      if k1 != 0 {
        return base + CHUNK + k1.trailing_zeros() as usize;
      }
      let k2 = movemask(nm2);
      if k2 != 0 {
        return base + 2 * CHUNK + k2.trailing_zeros() as usize;
      }
      let k3 = movemask(nm3);
      return base + 3 * CHUNK + k3.trailing_zeros() as usize;
    }
  }

  for b in rest {
    let bits = movemask(table_non_match_mask::<C>(load_chunk(b)));
    if bits != 0 {
      return b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize;
    }
  }

  if !tail.is_empty() {
    let Some(last) = input.last_chunk::<CHUNK>() else {
      return super::cold_prefix_len_with(input, super::prefix_len_class::<C>);
    };
    let bits = movemask(table_non_match_mask::<C>(load_chunk(last)));
    if bits != 0 {
      return (len - CHUNK) + bits.trailing_zeros() as usize;
    }
  }
  len
}

/// Aligned 4×-unrolled AVX2 nibble-table tail for [`skip_until_class`].
/// Precondition: `input.len() > 2 * CHUNK` and no byte in `input[..CHUNK]`
/// belongs to `C`.
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn skip_until_class_table_long<C: crate::ClassSpec>(input: &[u8]) -> Option<usize> {
  let len = input.len();
  if len <= 3 * CHUNK {
    let (Some(front), Some(b2)) = (
      input.first_chunk::<{ 2 * CHUNK }>(),
      input.last_chunk::<CHUNK>(),
    ) else {
      return super::cold_find_with(input, super::find_class::<C>);
    };
    let Some(b1) = front.last_chunk::<CHUNK>() else {
      return super::cold_find_with(input, super::find_class::<C>);
    };
    let nm1 = table_non_match_mask::<C>(load_chunk(b1));
    let nm2 = table_non_match_mask::<C>(load_chunk(b2));
    if movemask(_mm256_and_si256(nm1, nm2)) == !0u32 {
      return None;
    }
    let k1 = movemask(nm1);
    if k1 != !0u32 {
      return Some(CHUNK + (!k1).trailing_zeros() as usize);
    }
    let k2 = movemask(nm2);
    return Some((len - CHUNK) + (!k2).trailing_zeros() as usize);
  }
  if len <= 4 * CHUNK {
    let (Some(front), Some(back)) = (
      input.first_chunk::<{ 2 * CHUNK }>(),
      input.last_chunk::<{ 2 * CHUNK }>(),
    ) else {
      return super::cold_find_with(input, super::find_class::<C>);
    };
    let (Some(b1), Some(b2), Some(b3)) = (
      front.last_chunk::<CHUNK>(),
      back.first_chunk::<CHUNK>(),
      back.last_chunk::<CHUNK>(),
    ) else {
      return super::cold_find_with(input, super::find_class::<C>);
    };
    let nm1 = table_non_match_mask::<C>(load_chunk(b1));
    let nm2 = table_non_match_mask::<C>(load_chunk(b2));
    let nm3 = table_non_match_mask::<C>(load_chunk(b3));
    if movemask(_mm256_and_si256(_mm256_and_si256(nm1, nm2), nm3)) == !0u32 {
      return None;
    }
    let k1 = movemask(nm1);
    if k1 != !0u32 {
      return Some(CHUNK + (!k1).trailing_zeros() as usize);
    }
    let k2 = movemask(nm2);
    if k2 != !0u32 {
      return Some((len - 2 * CHUNK) + (!k2).trailing_zeros() as usize);
    }
    let k3 = movemask(nm3);
    return Some((len - CHUNK) + (!k3).trailing_zeros() as usize);
  }

  let base_addr = input.as_ptr().addr();
  let align_off = CHUNK - (base_addr & (CHUNK - 1));
  let Some(aligned) = input.get(align_off..) else {
    return super::cold_find_with(input, super::find_class::<C>);
  };
  let (chunks, tail) = aligned.as_chunks::<CHUNK>();
  let (quads, rest) = chunks.as_chunks::<4>();
  for [b0, b1, b2, b3] in quads {
    let nm0 = table_non_match_mask::<C>(load_chunk(b0));
    let nm1 = table_non_match_mask::<C>(load_chunk(b1));
    let nm2 = table_non_match_mask::<C>(load_chunk(b2));
    let nm3 = table_non_match_mask::<C>(load_chunk(b3));
    let combined = _mm256_and_si256(_mm256_and_si256(nm0, nm1), _mm256_and_si256(nm2, nm3));
    if movemask(combined) != !0u32 {
      let base = b0.as_ptr().addr().wrapping_sub(base_addr);
      let k0 = movemask(nm0);
      if k0 != !0u32 {
        return Some(base + (!k0).trailing_zeros() as usize);
      }
      let k1 = movemask(nm1);
      if k1 != !0u32 {
        return Some(base + CHUNK + (!k1).trailing_zeros() as usize);
      }
      let k2 = movemask(nm2);
      if k2 != !0u32 {
        return Some(base + 2 * CHUNK + (!k2).trailing_zeros() as usize);
      }
      let k3 = movemask(nm3);
      return Some(base + 3 * CHUNK + (!k3).trailing_zeros() as usize);
    }
  }

  for b in rest {
    let bits = movemask(table_non_match_mask::<C>(load_chunk(b)));
    if bits != !0u32 {
      return Some(b.as_ptr().addr().wrapping_sub(base_addr) + (!bits).trailing_zeros() as usize);
    }
  }

  if !tail.is_empty() {
    let Some(last) = input.last_chunk::<CHUNK>() else {
      return super::cold_find_with(input, super::find_class::<C>);
    };
    let bits = movemask(table_non_match_mask::<C>(load_chunk(last)));
    if bits != !0u32 {
      return Some((len - CHUNK) + (!bits).trailing_zeros() as usize);
    }
  }
  None
}

// ── skip_ascii_class macro ───────────────────────────────────────────────────

macro_rules! skip_ascii_class {
  (skip_ascii, $prefix_len:ident) => {
    #[inline]
    #[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
    pub(super) fn skip_ascii(input: &[u8]) -> usize {
      const PROBE: usize = if super::CLASS_PROBE_OVERRIDE == 0 {
        0
      } else {
        CLASS_PROBE
      };
      let len = input.len();
      if len < CHUNK {
        return super::$prefix_len(input);
      }
      if PROBE > 0 {
        let Some(head) = input.get(..PROBE) else {
          return super::cold_prefix_len_with(input, super::$prefix_len);
        };
        let first = super::$prefix_len(head);
        if first != PROBE {
          return first;
        }
      }
      if PROBE == CHUNK {
        if len == CHUNK {
          return len;
        }
        if len <= 2 * CHUNK {
          let Some(last) = input.last_chunk::<CHUNK>() else {
            return super::cold_prefix_len_with(input, super::$prefix_len);
          };
          let bits = movemask(load_chunk(last));
          return if bits != 0 {
            (len - CHUNK) + bits.trailing_zeros() as usize
          } else {
            len
          };
        }
        return skip_ascii_long::<false, false>(input);
      }
      if len <= 2 * CHUNK {
        let (Some(b0), Some(b1)) = (input.first_chunk::<CHUNK>(), input.last_chunk::<CHUNK>())
        else {
          return super::cold_prefix_len_with(input, super::$prefix_len);
        };
        let c0 = load_chunk(b0);
        let c1 = load_chunk(b1);
        if movemask(_mm256_or_si256(c0, c1)) == 0 {
          return len;
        }
        let k0 = movemask(c0);
        if k0 != 0 {
          return k0.trailing_zeros() as usize;
        }
        let k1 = movemask(c1);
        return (len - CHUNK) + k1.trailing_zeros() as usize;
      }
      if len <= 4 * CHUNK {
        let (Some(front), Some(back)) = (
          input.first_chunk::<{ 2 * CHUNK }>(),
          input.last_chunk::<{ 2 * CHUNK }>(),
        ) else {
          return super::cold_prefix_len_with(input, super::$prefix_len);
        };
        let (Some(b0), Some(b1), Some(b2), Some(b3)) = (
          front.first_chunk::<CHUNK>(),
          front.last_chunk::<CHUNK>(),
          back.first_chunk::<CHUNK>(),
          back.last_chunk::<CHUNK>(),
        ) else {
          return super::cold_prefix_len_with(input, super::$prefix_len);
        };
        let c0 = load_chunk(b0);
        let c1 = load_chunk(b1);
        let c2 = load_chunk(b2);
        let c3 = load_chunk(b3);
        if movemask(_mm256_or_si256(
          _mm256_or_si256(c0, c1),
          _mm256_or_si256(c2, c3),
        )) == 0
        {
          return len;
        }
        let k0 = movemask(c0);
        if k0 != 0 {
          return k0.trailing_zeros() as usize;
        }
        let k1 = movemask(c1);
        if k1 != 0 {
          return CHUNK + k1.trailing_zeros() as usize;
        }
        let k2 = movemask(c2);
        if k2 != 0 {
          return (len - 2 * CHUNK) + k2.trailing_zeros() as usize;
        }
        let k3 = movemask(c3);
        return (len - CHUNK) + k3.trailing_zeros() as usize;
      }
      if PROBE == 0 {
        skip_ascii_long::<true, true>(input)
      } else {
        skip_ascii_long::<false, true>(input)
      }
    }
  };
  ($name:ident, $prefix_len:ident, $mask:ident) => {
    #[inline]
    #[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
    pub(super) fn $name(input: &[u8]) -> usize {
      skip_ascii_class!(@while input, super::$prefix_len, $mask; true)
    }
  };
  (generic_while $name:ident) => {
    #[inline]
    #[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
    pub(super) fn $name<C: crate::ClassSpec>(input: &[u8]) -> usize {
      if C::TABLE.use_table(C::COST, TABLE_MIN, TABLE_MIN_UNIVERSAL) {
        let len = input.len();
        if len < CHUNK {
          return super::prefix_len_class::<C>(input);
        }
        if TABLE_PROBE != 0 {
          let Some(head) = input.get(..TABLE_PROBE) else {
            return super::cold_prefix_len_with(input, super::prefix_len_class::<C>);
          };
          let first = super::prefix_len_class::<C>(head);
          if first != TABLE_PROBE {
            return first;
          }
        }
        if TABLE_PROBE != CHUNK {
          let Some(first) = input.first_chunk::<CHUNK>() else {
            return super::cold_prefix_len_with(input, super::prefix_len_class::<C>);
          };
          let bits = movemask(table_non_match_mask::<C>(load_chunk(first)));
          if bits != 0 {
            return bits.trailing_zeros() as usize;
          }
        }
        if len == CHUNK {
          return len;
        }
        if len <= 2 * CHUNK {
          let Some(last) = input.last_chunk::<CHUNK>() else {
            return super::cold_prefix_len_with(input, super::prefix_len_class::<C>);
          };
          let bits = movemask(table_non_match_mask::<C>(load_chunk(last)));
          return if bits != 0 {
            (len - CHUNK) + bits.trailing_zeros() as usize
          } else {
            len
          };
        }
        skip_while_class_table_long::<C>(input)
      } else {
        skip_ascii_class!(@while input, super::prefix_len_class::<C>, class_mask::<C>; C::COST <= 8)
      }
    }
  };
  (generic_until $name:ident) => {
    #[inline]
    #[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
    pub(super) fn $name<C: crate::ClassSpec>(input: &[u8]) -> Option<usize> {
      if C::TABLE.use_table(C::COST, TABLE_MIN, TABLE_MIN_UNIVERSAL) {
        let len = input.len();
        if len < CHUNK {
          return super::find_class::<C>(input);
        }
        if TABLE_PROBE != 0 {
          let Some(head) = input.get(..TABLE_PROBE) else {
            return super::cold_find_with(input, super::find_class::<C>);
          };
          if let Some(hit) = super::find_class::<C>(head) {
            return Some(hit);
          }
        }
        if TABLE_PROBE != CHUNK {
          let Some(first) = input.first_chunk::<CHUNK>() else {
            return super::cold_find_with(input, super::find_class::<C>);
          };
          let bits = movemask(table_non_match_mask::<C>(load_chunk(first)));
          if bits != !0u32 {
            return Some((!bits).trailing_zeros() as usize);
          }
        }
        if len == CHUNK {
          return None;
        }
        if len <= 2 * CHUNK {
          let Some(last) = input.last_chunk::<CHUNK>() else {
            return super::cold_find_with(input, super::find_class::<C>);
          };
          let bits = movemask(table_non_match_mask::<C>(load_chunk(last)));
          return (bits != !0u32).then(|| (len - CHUNK) + (!bits).trailing_zeros() as usize);
        }
        skip_until_class_table_long::<C>(input)
      } else {
        skip_ascii_class!(@until input, super::find_class::<C>, class_mask::<C>; C::COST <= 8)
      }
    }
  };
  (@while $input:ident, $prefix_len:expr, $mask:expr; $unroll:expr) => {{
    let input = $input;
    let len = input.len();
    if len < CHUNK {
      return $prefix_len(input);
    }
    if CLASS_PROBE > 0 {
      let Some(head) = input.get(..CLASS_PROBE) else {
        return super::cold_prefix_len_with(input, $prefix_len);
      };
      let first = $prefix_len(head);
      if first != CLASS_PROBE {
        return first;
      }
    }

    // A probe narrower than a chunk cannot be credited against the vector
    // loop's grid, so the loop restarts at zero and re-reads the probed
    // bytes. The shipped probe is narrower than `CHUNK`, so this folds to
    // `0`; it stays a comparison because `memspan_class_probe` can widen the
    // probe back to a full chunk, and then the re-read would be wasted work.
    let (mut cur, rem) = if CLASS_PROBE == CHUNK {
      let Some(r) = input.get(CHUNK..) else {
        return super::cold_prefix_len_with(input, $prefix_len);
      };
      (CHUNK, r)
    } else {
      (0usize, input)
    };

    const UNROLL: bool = $unroll;
    let (chunks, _) = rem.as_chunks::<CHUNK>();
    if !UNROLL {
      for b in chunks {
        let bits = movemask($mask(load_chunk(b)));
        if bits != !0u32 {
          return cur + (!bits).trailing_zeros() as usize;
        }
        cur += CHUNK;
      }
    } else if let Some((first_chunk, tail_chunks)) = chunks.split_first() {
      let bits = movemask($mask(load_chunk(first_chunk)));
      if bits != !0u32 {
        return cur + (!bits).trailing_zeros() as usize;
      }
      cur += CHUNK;

      let (quads, rest) = tail_chunks.as_chunks::<4>();
      for [b0, b1, b2, b3] in quads {
        let m0 = $mask(load_chunk(b0));
        let m1 = $mask(load_chunk(b1));
        let m2 = $mask(load_chunk(b2));
        let m3 = $mask(load_chunk(b3));
        let combined = movemask(_mm256_and_si256(_mm256_and_si256(m0, m1), _mm256_and_si256(m2, m3)));
        if combined != !0u32 {
          let k0 = movemask(m0);
          if k0 != !0u32 {
            return cur + (!k0).trailing_zeros() as usize;
          }
          let k1 = movemask(m1);
          if k1 != !0u32 {
            return cur + CHUNK + (!k1).trailing_zeros() as usize;
          }
          let k2 = movemask(m2);
          if k2 != !0u32 {
            return cur + 2 * CHUNK + (!k2).trailing_zeros() as usize;
          }
          let k3 = movemask(m3);
          return cur + 3 * CHUNK + (!k3).trailing_zeros() as usize;
        }
        cur += 4 * CHUNK;
      }

      for b in rest {
        let bits = movemask($mask(load_chunk(b)));
        if bits != !0u32 {
          return cur + (!bits).trailing_zeros() as usize;
        }
        cur += CHUNK;
      }
    }

    if cur == len {
      return len;
    }

    let overlap_start = len - CHUNK;
    let Some(last) = input.last_chunk::<CHUNK>() else {
      return super::cold_prefix_len_with(input, $prefix_len);
    };
    let bits = movemask($mask(load_chunk(last)));
    let already = cur - overlap_start;
    let scan_mask = (!0u32) << already;
    let non_match = (!bits) & scan_mask;
    if non_match != 0 {
      overlap_start + non_match.trailing_zeros() as usize
    } else {
      len
    }
  }};
  (@until $input:ident, $find:expr, $mask:expr; $unroll:expr) => {{
    let input = $input;
    let len = input.len();
    if len < CHUNK {
      return $find(input);
    }
    if CLASS_PROBE > 0 {
      let Some(head) = input.get(..CLASS_PROBE) else {
        return super::cold_find_with(input, $find);
      };
      if let Some(hit) = $find(head) {
        return Some(hit);
      }
    }

    let (mut cur, rem) = if CLASS_PROBE == CHUNK {
      let Some(r) = input.get(CHUNK..) else {
        return super::cold_find_with(input, $find);
      };
      (CHUNK, r)
    } else {
      (0usize, input)
    };

    const UNROLL: bool = $unroll;
    let (chunks, _) = rem.as_chunks::<CHUNK>();
    if !UNROLL {
      for b in chunks {
        let bits = movemask($mask(load_chunk(b)));
        if bits != 0 {
          return Some(cur + bits.trailing_zeros() as usize);
        }
        cur += CHUNK;
      }
    } else if let Some((first_chunk, tail_chunks)) = chunks.split_first() {
      let bits = movemask($mask(load_chunk(first_chunk)));
      if bits != 0 {
        return Some(cur + bits.trailing_zeros() as usize);
      }
      cur += CHUNK;

      let (quads, rest) = tail_chunks.as_chunks::<4>();
      for [b0, b1, b2, b3] in quads {
        let m0 = $mask(load_chunk(b0));
        let m1 = $mask(load_chunk(b1));
        let m2 = $mask(load_chunk(b2));
        let m3 = $mask(load_chunk(b3));
        if movemask(_mm256_or_si256(_mm256_or_si256(m0, m1), _mm256_or_si256(m2, m3))) != 0 {
          let k0 = movemask(m0);
          if k0 != 0 {
            return Some(cur + k0.trailing_zeros() as usize);
          }
          let k1 = movemask(m1);
          if k1 != 0 {
            return Some(cur + CHUNK + k1.trailing_zeros() as usize);
          }
          let k2 = movemask(m2);
          if k2 != 0 {
            return Some(cur + 2 * CHUNK + k2.trailing_zeros() as usize);
          }
          let k3 = movemask(m3);
          return Some(cur + 3 * CHUNK + k3.trailing_zeros() as usize);
        }
        cur += 4 * CHUNK;
      }

      for b in rest {
        let bits = movemask($mask(load_chunk(b)));
        if bits != 0 {
          return Some(cur + bits.trailing_zeros() as usize);
        }
        cur += CHUNK;
      }
    }

    if cur == len {
      return None;
    }

    let overlap_start = len - CHUNK;
    let Some(last) = input.last_chunk::<CHUNK>() else {
      return super::cold_find_with(input, $find);
    };
    let bits = movemask($mask(load_chunk(last)));
    let already = cur - overlap_start;
    let hit = bits & ((!0u32) << already);
    if hit != 0 {
      Some(overlap_start + hit.trailing_zeros() as usize)
    } else {
      None
    }
  }};
}

/// Lanes whose byte is **not** in `C`'s class are `0xFF`, and members are
/// `0x00`, using the nibble-table lookup (`Rectangles` or `Universal`).
///
/// Returning the inverted mask saves a `vpxor` per chunk against `0xFF` on
/// AVX2: `vpcmpeqb(and, 0)` directly produces `0xFF` on non-matches.
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn table_non_match_mask<C: crate::ClassSpec>(chunk: __m256i) -> __m256i {
  let mask_0f = _mm256_set1_epi8(0x0F);
  let zero = _mm256_setzero_si256();
  let hi_idx = _mm256_and_si256(_mm256_srli_epi16::<4>(chunk), mask_0f);
  let prod = match C::TABLE.form {
    TableForm::Rectangles => {
      let lo_tbl = load_chunk(&C::LO_32);
      let hi_tbl = load_chunk(&C::HI_32);
      // When high-nibble rows 8..15 are all empty (`ascii_only`), `vpshufb`
      // zeroes lanes with bit 7 set and ignores bits 4..6, so raw `chunk`
      // indexes `lo_tbl` without masking `& 0x0F`.
      let lo_idx = if C::TABLE.ascii_only {
        chunk
      } else {
        _mm256_and_si256(chunk, mask_0f)
      };
      let lo_bits = _mm256_shuffle_epi8(lo_tbl, lo_idx);
      let hi_bits = _mm256_shuffle_epi8(hi_tbl, hi_idx);
      _mm256_and_si256(lo_bits, hi_bits)
    }
    TableForm::Universal => {
      let lo_tbl = load_chunk(&C::LO_32);
      let hi_tbl = load_chunk(&C::HI_32);
      let bit_tbl = load_chunk(&UNIVERSAL_BIT_MASK_32);
      let sign_bit = _mm256_set1_epi8(0x80u8 as i8);
      let col_bits = _mm256_or_si256(
        _mm256_shuffle_epi8(lo_tbl, chunk),
        _mm256_shuffle_epi8(hi_tbl, _mm256_xor_si256(chunk, sign_bit)),
      );
      let bit_mask = _mm256_shuffle_epi8(bit_tbl, hi_idx);
      _mm256_and_si256(col_bits, bit_mask)
    }
  };
  _mm256_cmpeq_epi8(prod, zero)
}

/// Lanes whose byte is in `C`'s class are all-ones: one compare per single
/// byte and one range test per range. `C::CLASS` is a constant here, so both
/// loops unroll and every splat folds.
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn class_mask<C: crate::ClassSpec>(chunk: __m256i) -> __m256i {
  let class = C::CLASS;
  let mut acc = _mm256_setzero_si256();
  for &byte in class.bytes() {
    acc = _mm256_or_si256(acc, _mm256_cmpeq_epi8(chunk, _mm256_set1_epi8(byte as i8)));
  }
  for &(lo, hi) in class.ranges() {
    acc = _mm256_or_si256(acc, range_mask(chunk, lo, hi));
  }
  acc
}

// The generic class kernels: `skip_while_class` and `skip_until_class`.
skip_ascii_class!(generic_while skip_while_class);
skip_ascii_class!(generic_until skip_until_class);

skip_ascii_class!(skip_binary, prefix_len_binary, binary_mask);
skip_ascii_class!(skip_octal_digits, prefix_len_octal_digits, octal_digit_mask);
skip_ascii_class!(skip_digits, prefix_len_digits, digit_mask);
skip_ascii_class!(skip_hex_digits, prefix_len_hex_digits, hex_digit_mask);
skip_ascii_class!(skip_whitespace, prefix_len_whitespace, whitespace_mask);
skip_ascii_class!(skip_alpha, prefix_len_alpha, alpha_mask);
skip_ascii_class!(
  skip_alphanumeric,
  prefix_len_alphanumeric,
  alphanumeric_mask
);
skip_ascii_class!(skip_ident_start, prefix_len_ident_start, ident_start_mask);
skip_ascii_class!(skip_ident, prefix_len_ident, ident_mask);
skip_ascii_class!(skip_lower, prefix_len_lower, lower_mask);
skip_ascii_class!(skip_upper, prefix_len_upper, upper_mask);
skip_ascii_class!(skip_ascii, prefix_len_ascii);
skip_ascii_class!(skip_non_ascii, prefix_len_non_ascii, non_ascii_mask);
skip_ascii_class!(
  skip_ascii_graphic,
  prefix_len_ascii_graphic,
  ascii_graphic_mask
);
skip_ascii_class!(
  skip_ascii_control,
  prefix_len_ascii_control,
  ascii_control_mask
);

// ── count_matches / find_last ────────────────────────────────────────────────

#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
pub(super) fn count_matches<Nd>(input: &[u8], needles: Nd) -> usize
where
  Nd: Needles,
{
  // Made once: this kernel runs with the tier, so the proof is free.
  let avx2 = Avx2::new();
  let len = input.len();
  if len < CHUNK {
    return input
      .iter()
      .filter(|&&b| needles.tail_find(core::slice::from_ref(&b)).is_some())
      .count();
  }
  let mut count = 0usize;
  let mut cur = 0usize;

  // The needle set, read once for every chunk this call scans.
  let set = NeedleSet::of(&needles);
  let (chunks, _) = input.as_chunks::<CHUNK>();
  let (quads, rest) = chunks.as_chunks::<4>();
  for [b0, b1, b2, b3] in quads {
    let m0 = movemask(eq_any_mask_avx2(avx2, set, load_chunk(b0)));
    let m1 = movemask(eq_any_mask_avx2(avx2, set, load_chunk(b1)));
    let m2 = movemask(eq_any_mask_avx2(avx2, set, load_chunk(b2)));
    let m3 = movemask(eq_any_mask_avx2(avx2, set, load_chunk(b3)));
    count += (m0.count_ones() + m1.count_ones() + m2.count_ones() + m3.count_ones()) as usize;
    cur += 4 * CHUNK;
  }

  for b in rest {
    let bits = movemask(eq_any_mask_avx2(avx2, set, load_chunk(b)));
    count += bits.count_ones() as usize;
    cur += CHUNK;
  }

  if cur < len {
    let overlap_start = len - CHUNK;
    let Some(last) = input.last_chunk::<CHUNK>() else {
      return super::cold_count_matches(input, &needles);
    };
    let bits = movemask(eq_any_mask_avx2(avx2, set, load_chunk(last)));
    let already = cur - overlap_start;
    let scan_mask = (!0u32) << already;
    count += (bits & scan_mask).count_ones() as usize;
  }

  count
}

#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
pub(super) fn find_last<Nd>(input: &[u8], needles: Nd) -> Option<usize>
where
  Nd: Needles,
{
  // Made once: this kernel runs with the tier, so the proof is free.
  let avx2 = Avx2::new();
  let len = input.len();
  if len < CHUNK {
    let mut last = None;
    for (i, &b) in input.iter().enumerate() {
      if needles.tail_find(core::slice::from_ref(&b)).is_some() {
        last = Some(i);
      }
    }
    return last;
  }
  let mut last: Option<usize> = None;
  let mut cur = 0usize;

  // The needle set, read once for every chunk this call scans.
  let set = NeedleSet::of(&needles);
  let (chunks, _) = input.as_chunks::<CHUNK>();
  let (quads, rest) = chunks.as_chunks::<4>();
  for [b0, b1, b2, b3] in quads {
    let m0 = eq_any_mask_avx2(avx2, set, load_chunk(b0));
    let m1 = eq_any_mask_avx2(avx2, set, load_chunk(b1));
    let m2 = eq_any_mask_avx2(avx2, set, load_chunk(b2));
    let m3 = eq_any_mask_avx2(avx2, set, load_chunk(b3));
    if movemask(_mm256_or_si256(
      _mm256_or_si256(m0, m1),
      _mm256_or_si256(m2, m3),
    )) != 0
    {
      let k3 = movemask(m3);
      if k3 != 0 {
        last = Some(cur + 3 * CHUNK + (31 - k3.leading_zeros()) as usize);
      } else {
        let k2 = movemask(m2);
        if k2 != 0 {
          last = Some(cur + 2 * CHUNK + (31 - k2.leading_zeros()) as usize);
        } else {
          let k1 = movemask(m1);
          if k1 != 0 {
            last = Some(cur + CHUNK + (31 - k1.leading_zeros()) as usize);
          } else {
            let k0 = movemask(m0);
            if k0 != 0 {
              last = Some(cur + (31 - k0.leading_zeros()) as usize);
            }
          }
        }
      }
    }
    cur += 4 * CHUNK;
  }

  for b in rest {
    let bits = movemask(eq_any_mask_avx2(avx2, set, load_chunk(b)));
    if bits != 0 {
      last = Some(cur + (31 - bits.leading_zeros()) as usize);
    }
    cur += CHUNK;
  }

  if cur < len {
    let overlap_start = len - CHUNK;
    let Some(last_chunk) = input.last_chunk::<CHUNK>() else {
      return super::cold_find_last(input, &needles);
    };
    let bits = movemask(eq_any_mask_avx2(avx2, set, load_chunk(last_chunk)));
    let already = cur - overlap_start;
    let scan_mask = (!0u32) << already;
    let hit_bits = bits & scan_mask;
    if hit_bits != 0 {
      last = Some(overlap_start + (31 - hit_bits.leading_zeros()) as usize);
    }
  }

  last
}

// ── generic skip_until / skip_while ─────────────────────────────────────────

/// Aligned 4×-unrolled AVX2 tail for [`skip_until`]. Precondition:
/// `input.len() > 2 * CHUNK` and `input[..CHUNK]` contains no needle.
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn skip_until_long<Nd: Needles>(input: &[u8], needles: Nd) -> Option<usize> {
  let avx2 = Avx2::new();
  let len = input.len();
  let set = NeedleSet::of(&needles);

  // Above 8 underlying needles, each chunk runs a linear compare chain; scan
  // one chunk at a time so early hits do not pay extra full reductions.
  if set.bytes().len() > 8 {
    let Some(rem) = input.get(CHUNK..) else {
      return super::cold_tail_find(input, &needles);
    };
    let base_addr = input.as_ptr().addr();
    let (chunks, tail) = rem.as_chunks::<CHUNK>();
    for b in chunks {
      let bits = movemask(eq_any_mask_avx2(avx2, set, load_chunk(b)));
      if bits != 0 {
        return Some(b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize);
      }
    }
    if !tail.is_empty() {
      let Some(last) = input.last_chunk::<CHUNK>() else {
        return super::cold_tail_find(input, &needles);
      };
      let bits = movemask(eq_any_mask_avx2(avx2, set, load_chunk(last)));
      if bits != 0 {
        return Some((len - CHUNK) + bits.trailing_zeros() as usize);
      }
    }
    return None;
  }

  if len <= 3 * CHUNK {
    let (Some(front), Some(b2)) = (
      input.first_chunk::<{ 2 * CHUNK }>(),
      input.last_chunk::<CHUNK>(),
    ) else {
      return super::cold_tail_find(input, &needles);
    };
    let Some(b1) = front.last_chunk::<CHUNK>() else {
      return super::cold_tail_find(input, &needles);
    };
    let m1 = eq_any_mask_avx2(avx2, set, load_chunk(b1));
    let m2 = eq_any_mask_avx2(avx2, set, load_chunk(b2));
    if movemask(_mm256_or_si256(m1, m2)) == 0 {
      return None;
    }
    let k1 = movemask(m1);
    if k1 != 0 {
      return Some(CHUNK + k1.trailing_zeros() as usize);
    }
    let k2 = movemask(m2);
    return Some((len - CHUNK) + k2.trailing_zeros() as usize);
  }

  if len <= 4 * CHUNK {
    let (Some(front), Some(back)) = (
      input.first_chunk::<{ 2 * CHUNK }>(),
      input.last_chunk::<{ 2 * CHUNK }>(),
    ) else {
      return super::cold_tail_find(input, &needles);
    };
    let (Some(b1), Some(b2), Some(b3)) = (
      front.last_chunk::<CHUNK>(),
      back.first_chunk::<CHUNK>(),
      back.last_chunk::<CHUNK>(),
    ) else {
      return super::cold_tail_find(input, &needles);
    };
    let m1 = eq_any_mask_avx2(avx2, set, load_chunk(b1));
    let m2 = eq_any_mask_avx2(avx2, set, load_chunk(b2));
    let m3 = eq_any_mask_avx2(avx2, set, load_chunk(b3));
    if movemask(_mm256_or_si256(_mm256_or_si256(m1, m2), m3)) == 0 {
      return None;
    }
    let k1 = movemask(m1);
    if k1 != 0 {
      return Some(CHUNK + k1.trailing_zeros() as usize);
    }
    let k2 = movemask(m2);
    if k2 != 0 {
      return Some((len - 2 * CHUNK) + k2.trailing_zeros() as usize);
    }
    let k3 = movemask(m3);
    return Some((len - CHUNK) + k3.trailing_zeros() as usize);
  }

  let base_addr = input.as_ptr().addr();
  let align_off = CHUNK - (base_addr & (CHUNK - 1));
  let Some(aligned) = input.get(align_off..) else {
    return super::cold_tail_find(input, &needles);
  };
  let (chunks, tail) = aligned.as_chunks::<CHUNK>();
  let (quads, rest) = chunks.as_chunks::<4>();
  for [b0, b1, b2, b3] in quads {
    let m0 = eq_any_mask_avx2(avx2, set, load_chunk(b0));
    let m1 = eq_any_mask_avx2(avx2, set, load_chunk(b1));
    let m2 = eq_any_mask_avx2(avx2, set, load_chunk(b2));
    let m3 = eq_any_mask_avx2(avx2, set, load_chunk(b3));
    if movemask(_mm256_or_si256(
      _mm256_or_si256(m0, m1),
      _mm256_or_si256(m2, m3),
    )) != 0
    {
      let base = b0.as_ptr().addr().wrapping_sub(base_addr);
      let k0 = movemask(m0);
      if k0 != 0 {
        return Some(base + k0.trailing_zeros() as usize);
      }
      let k1 = movemask(m1);
      if k1 != 0 {
        return Some(base + CHUNK + k1.trailing_zeros() as usize);
      }
      let k2 = movemask(m2);
      if k2 != 0 {
        return Some(base + 2 * CHUNK + k2.trailing_zeros() as usize);
      }
      let k3 = movemask(m3);
      return Some(base + 3 * CHUNK + k3.trailing_zeros() as usize);
    }
  }

  for b in rest {
    let bits = movemask(eq_any_mask_avx2(avx2, set, load_chunk(b)));
    if bits != 0 {
      return Some(b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize);
    }
  }

  if !tail.is_empty() {
    let Some(last) = input.last_chunk::<CHUNK>() else {
      return super::cold_tail_find(input, &needles);
    };
    let bits = movemask(eq_any_mask_avx2(avx2, set, load_chunk(last)));
    if bits != 0 {
      return Some((len - CHUNK) + bits.trailing_zeros() as usize);
    }
  }
  None
}

#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
pub(super) fn skip_until<Nd>(input: &[u8], needles: Nd) -> Option<usize>
where
  Nd: Needles,
{
  // Made once: this kernel runs with the tier, so the proof is free.
  let avx2 = Avx2::new();
  let len = input.len();
  if len < CHUNK {
    return needles.tail_find(input);
  }
  let set = NeedleSet::of(&needles);
  let probe = if set.bytes().len() > 8 {
    LARGE_NEEDLE_PROBE
  } else if crate::needles::fixed_count(&needles) {
    NEEDLE_PROBE
  } else {
    SHORT_NEEDLE_PROBE
  };
  if probe != 0 {
    let Some(head) = input.get(..probe) else {
      return super::cold_tail_find(input, &needles);
    };
    if let Some(hit) = crate::needles::probe_find(&needles, head) {
      return Some(hit);
    }
  }

  if probe != CHUNK {
    let Some(first) = input.first_chunk::<CHUNK>() else {
      return super::cold_tail_find(input, &needles);
    };
    let bits = movemask(eq_any_mask_avx2(avx2, set, load_chunk(first)));
    if bits != 0 {
      return Some(bits.trailing_zeros() as usize);
    }
  }
  if len == CHUNK {
    return None;
  }
  if len <= 2 * CHUNK {
    let Some(last) = input.last_chunk::<CHUNK>() else {
      return super::cold_tail_find(input, &needles);
    };
    let bits = movemask(eq_any_mask_avx2(avx2, set, load_chunk(last)));
    return (bits != 0).then(|| (len - CHUNK) + bits.trailing_zeros() as usize);
  }
  skip_until_long(input, needles)
}

/// Aligned 4×-unrolled AVX2 tail for [`skip_while`]. Precondition:
/// `input.len() > 2 * CHUNK` and every byte in `input[..CHUNK]` matches
/// `needles`.
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn skip_while_long<Nd: Needles>(input: &[u8], needles: Nd) -> usize {
  let avx2 = Avx2::new();
  let len = input.len();
  let set = NeedleSet::of(&needles);

  // Above 8 underlying needles, each chunk runs a linear compare chain; scan
  // one chunk at a time so early exits do not pay extra full reductions.
  if set.bytes().len() > 8 {
    let Some(rem) = input.get(CHUNK..) else {
      return super::cold_prefix_len(input, &needles);
    };
    let base_addr = input.as_ptr().addr();
    let (chunks, tail) = rem.as_chunks::<CHUNK>();
    for b in chunks {
      let bits = movemask(eq_any_mask_avx2(avx2, set, load_chunk(b)));
      if bits != !0u32 {
        return b.as_ptr().addr().wrapping_sub(base_addr) + (!bits).trailing_zeros() as usize;
      }
    }
    if !tail.is_empty() {
      let Some(last) = input.last_chunk::<CHUNK>() else {
        return super::cold_prefix_len(input, &needles);
      };
      let bits = movemask(eq_any_mask_avx2(avx2, set, load_chunk(last)));
      if bits != !0u32 {
        return (len - CHUNK) + (!bits).trailing_zeros() as usize;
      }
    }
    return len;
  }

  if len <= 3 * CHUNK {
    let (Some(front), Some(b2)) = (
      input.first_chunk::<{ 2 * CHUNK }>(),
      input.last_chunk::<CHUNK>(),
    ) else {
      return super::cold_prefix_len(input, &needles);
    };
    let Some(b1) = front.last_chunk::<CHUNK>() else {
      return super::cold_prefix_len(input, &needles);
    };
    let m1 = eq_any_mask_avx2(avx2, set, load_chunk(b1));
    let m2 = eq_any_mask_avx2(avx2, set, load_chunk(b2));
    if movemask(_mm256_and_si256(m1, m2)) == !0u32 {
      return len;
    }
    let k1 = movemask(m1);
    if k1 != !0u32 {
      return CHUNK + (!k1).trailing_zeros() as usize;
    }
    let k2 = movemask(m2);
    return (len - CHUNK) + (!k2).trailing_zeros() as usize;
  }

  if len <= 4 * CHUNK {
    let (Some(front), Some(back)) = (
      input.first_chunk::<{ 2 * CHUNK }>(),
      input.last_chunk::<{ 2 * CHUNK }>(),
    ) else {
      return super::cold_prefix_len(input, &needles);
    };
    let (Some(b1), Some(b2), Some(b3)) = (
      front.last_chunk::<CHUNK>(),
      back.first_chunk::<CHUNK>(),
      back.last_chunk::<CHUNK>(),
    ) else {
      return super::cold_prefix_len(input, &needles);
    };
    let m1 = eq_any_mask_avx2(avx2, set, load_chunk(b1));
    let m2 = eq_any_mask_avx2(avx2, set, load_chunk(b2));
    let m3 = eq_any_mask_avx2(avx2, set, load_chunk(b3));
    if movemask(_mm256_and_si256(_mm256_and_si256(m1, m2), m3)) == !0u32 {
      return len;
    }
    let k1 = movemask(m1);
    if k1 != !0u32 {
      return CHUNK + (!k1).trailing_zeros() as usize;
    }
    let k2 = movemask(m2);
    if k2 != !0u32 {
      return (len - 2 * CHUNK) + (!k2).trailing_zeros() as usize;
    }
    let k3 = movemask(m3);
    return (len - CHUNK) + (!k3).trailing_zeros() as usize;
  }

  let base_addr = input.as_ptr().addr();
  let align_off = CHUNK - (base_addr & (CHUNK - 1));
  let Some(aligned) = input.get(align_off..) else {
    return super::cold_prefix_len(input, &needles);
  };
  let (chunks, tail) = aligned.as_chunks::<CHUNK>();
  let (quads, rest) = chunks.as_chunks::<4>();
  for [b0, b1, b2, b3] in quads {
    let m0 = eq_any_mask_avx2(avx2, set, load_chunk(b0));
    let m1 = eq_any_mask_avx2(avx2, set, load_chunk(b1));
    let m2 = eq_any_mask_avx2(avx2, set, load_chunk(b2));
    let m3 = eq_any_mask_avx2(avx2, set, load_chunk(b3));
    if movemask(_mm256_and_si256(
      _mm256_and_si256(m0, m1),
      _mm256_and_si256(m2, m3),
    )) != !0u32
    {
      let base = b0.as_ptr().addr().wrapping_sub(base_addr);
      let k0 = movemask(m0);
      if k0 != !0u32 {
        return base + (!k0).trailing_zeros() as usize;
      }
      let k1 = movemask(m1);
      if k1 != !0u32 {
        return base + CHUNK + (!k1).trailing_zeros() as usize;
      }
      let k2 = movemask(m2);
      if k2 != !0u32 {
        return base + 2 * CHUNK + (!k2).trailing_zeros() as usize;
      }
      let k3 = movemask(m3);
      return base + 3 * CHUNK + (!k3).trailing_zeros() as usize;
    }
  }

  for b in rest {
    let bits = movemask(eq_any_mask_avx2(avx2, set, load_chunk(b)));
    if bits != !0u32 {
      return b.as_ptr().addr().wrapping_sub(base_addr) + (!bits).trailing_zeros() as usize;
    }
  }

  if !tail.is_empty() {
    let Some(last) = input.last_chunk::<CHUNK>() else {
      return super::cold_prefix_len(input, &needles);
    };
    let bits = movemask(eq_any_mask_avx2(avx2, set, load_chunk(last)));
    if bits != !0u32 {
      return (len - CHUNK) + (!bits).trailing_zeros() as usize;
    }
  }
  len
}

#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
pub(super) fn skip_while<Nd>(input: &[u8], needles: Nd) -> usize
where
  Nd: Needles,
{
  // Made once: this kernel runs with the tier, so the proof is free.
  let avx2 = Avx2::new();
  let len = input.len();
  if len < CHUNK {
    return needles.prefix_len(input);
  }
  let set = NeedleSet::of(&needles);
  let probe = if set.bytes().len() > 8 {
    LARGE_NEEDLE_PROBE
  } else {
    SHORT_NEEDLE_PROBE
  };
  if probe != 0 {
    let Some(head) = input.get(..probe) else {
      return super::cold_prefix_len(input, &needles);
    };
    let first = needles.prefix_len(head);
    if first != probe {
      return first;
    }
  }

  if probe != CHUNK {
    let Some(first) = input.first_chunk::<CHUNK>() else {
      return super::cold_prefix_len(input, &needles);
    };
    let bits = movemask(eq_any_mask_avx2(avx2, set, load_chunk(first)));
    if bits != !0u32 {
      return (!bits).trailing_zeros() as usize;
    }
  }
  if len == CHUNK {
    return len;
  }
  if len <= 2 * CHUNK {
    let Some(last) = input.last_chunk::<CHUNK>() else {
      return super::cold_prefix_len(input, &needles);
    };
    let bits = movemask(eq_any_mask_avx2(avx2, set, load_chunk(last)));
    return if bits != !0u32 {
      (len - CHUNK) + (!bits).trailing_zeros() as usize
    } else {
      len
    };
  }
  skip_while_long(input, needles)
}
