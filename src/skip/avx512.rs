//! AVX-512BW (512-bit) implementations of `skip_until`, `skip_while`, and the
//! specialized ASCII-class scanners.
//!
//! AVX-512BW is special: comparison intrinsics like `_mm512_cmpeq_epi8_mask`
//! and `_mm512_cmple_epu8_mask` return a `__mmask64` (u64) **directly** — no
//! `movemask` conversion. Position extraction is therefore simply
//! `bits.trailing_zeros()`.
//!
//! Chunk size is 64 bytes; after a first-chunk fast path the 4× unrolled loop
//! covers 256 bytes per iteration.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::Needles;
use crate::class::table::{ClassTable, TableForm, UNIVERSAL_BIT_MASK_64};
use crate::needles::NeedleSet;
use crate::needles::arch::x86::{Avx512, eq_any_mask_avx512};

const CHUNK: usize = 64;

/// Scalar probe width before the needle vector loop for fixed-count sets
/// (`u8`, `[u8; N]`) in `skip_until`.
///
/// Measured by `.github/workflows/exit-test.yml` (`needle_probes=0,8,16,32,64`)
/// across EPYC 9V45, Xeon 8573C and Xeon 6975P-C (max ratio vs
/// `fearless_simd` drops from 3.76x–7.44x at 64 B and 1.67x–2.06x at 8 B to
/// 1.03x–1.18x at 0 B; geomean 0.72x–0.75x):
///
/// | probe | EPYC 9V45 max_fs (gm_fs) | Xeon 8573C max_fs (gm_fs) | Xeon 6975P-C max_fs (gm_fs) |
/// |-------|--------------------------|---------------------------|-----------------------------|
/// | 64    | 3.76x (0.80x)            | 7.44x (1.12x)             | 5.29x (0.92x)               |
/// | 32    | 2.44x (0.76x)            | 4.14x (1.01x)             | 3.10x (0.86x)               |
/// | 16    | 2.10x (0.71x)            | 3.14x (0.88x)             | 2.21x (0.77x)               |
/// | 8     | 1.67x (0.67x)            | 2.06x (0.76x)             | 1.79x (0.69x)               |
/// | **0** | **1.10x (0.75x)**        | **1.18x (0.74x)**         | **1.03x (0.72x)**           |
const NEEDLE_PROBE: usize = super::needle_probe(0, CHUNK);

/// Scalar probe width for dynamic `&[u8]` slice needles (up to 8 bytes) in
/// `skip_until` and for small-set `skip_while`.
///
/// On runtime slice sets (`graphql_ignored`, `quote_or_escape`) and short-run
/// `skip_while` (`pretty_json`), width 0 runs at 1.83x–2.94x of width `CHUNK`,
/// while width 8 holds 0.59x–1.13x across all measured AVX-512 models.
/// Overridden uniformly when `memspan_needle_probe` is set.
const SHORT_NEEDLE_PROBE: usize = super::needle_probe(8, CHUNK);

/// Scalar probe width for needle sets with more than 8 underlying needle bytes.
///
/// Above 8 needles, the vector loop falls back to a linear per-needle compare
/// chain while the scalar probe uses the word-at-a-time lookup table in
/// `needles.rs`; keeping the full-chunk probe avoids linear-in-needles work on
/// short hits and single-chunk inputs. Overridden uniformly when
/// `memspan_needle_probe` is set.
const LARGE_NEEDLE_PROBE: usize = super::needle_probe(CHUNK, CHUNK);

const _: () = assert!(
  CHUNK.checked_sub(NEEDLE_PROBE).is_some()
    && CHUNK.checked_sub(SHORT_NEEDLE_PROBE).is_some()
    && CHUNK.checked_sub(LARGE_NEEDLE_PROBE).is_some()
);
const _: () = assert!(
  super::NEEDLE_PROBE_OVERRIDE.is_some()
    || (NEEDLE_PROBE == 0 && SHORT_NEEDLE_PROBE == 8 && LARGE_NEEDLE_PROBE == CHUNK),
  "AVX-512 pins NEEDLE_PROBE=0, SHORT_NEEDLE_PROBE=8 and LARGE_NEEDLE_PROBE=CHUNK (see doc comment)."
);

/// Minimum class cost (`bytes + 2 * ranges`) to select the nibble-table path
/// for [`TableForm::Rectangles`].
///
/// The bars are (5, 7), measured across EPYC 9V74 (Zen 4), EPYC 9V45 (Zen 5),
/// Xeon 8573C and Xeon 6975P-C (`.github/workflows/exit-test.yml`):
/// cost-3 and cost-4 byte classes (`boundary_3b`, `boundary_4b`) lose
/// 1.19x–1.45x with tables, while cost-5 `FieldContent` (0.57x–0.82x at
/// 4–64 KiB), cost-9 `Universal` (0.29x–0.56x) and cost-21 `Tchar`
/// (0.22x–0.28x) win decisively.
const TABLE_MIN: usize = super::table_min(5);
/// Minimum class cost to select the nibble-table path for [`TableForm::Universal`].
const TABLE_MIN_UNIVERSAL: usize = super::table_min(7);
/// Scalar probe width before the nibble-table vector loop.
///
/// Measured by `.github/workflows/exit-test.yml` (`table_probes=0,4,8,16,32,64`):
///
/// | probe | EPYC 9V45 max (gm_fs) | Xeon 6975P-C max (gm_fs) |
/// |-------|-----------------------|--------------------------|
/// | 64    | 9.26x (0.96x)         | 10.39x (0.85x)           |
/// | 32    | 4.99x (0.86x)         | 3.47x (0.73x)            |
/// | 16    | 2.97x (0.67x)         | 2.22x (0.58x)            |
/// | 8     | 1.90x (0.55x)         | 1.69x (0.54x)            |
/// | 4     | 1.36x (0.49x)         | 1.44x (0.49x)            |
/// | **0** | **1.06x (0.50x)**     | **1.17x (0.51x)**        |
const TABLE_PROBE: usize = super::table_probe(0, CHUNK);

const _: () = assert!(CHUNK.checked_sub(TABLE_PROBE).is_some());
const _: () = assert!(
  super::TABLE_MIN_OVERRIDE.is_some() || (TABLE_MIN == 5 && TABLE_MIN_UNIVERSAL == 7),
  "AVX-512 table cost bars are pinned at (5, 7) (see doc comment)."
);
const _: () = assert!(
  super::TABLE_PROBE_OVERRIDE.is_some() || TABLE_PROBE == 0,
  "AVX-512 TABLE_PROBE is pinned at 0 (see doc comment)."
);

/// Bytes classified scalar before the vector loop, kept at one chunk (`64`).
///
/// See [`crate::skip::class_probe`]. Measured across all three AVX-512 model
/// families by `.github/workflows/probe-sweep.yml`,
/// as ratios to a plain scalar `position` loop on `max(skip_ident, skip_ident_start)`:
///
/// | probe | EPYC 9V74 (Zen 4) | EPYC 9V45 (Zen 5, 3 slots) | Xeon 8573C (EMR) | Xeon 6975P-C (GNR) |
/// |-------|-------------------|----------------------------|------------------|--------------------|
/// | 64    | 1.05              | 1.46–1.50                  | 1.04             | 1.05               |
/// | 32    | **0.78**          | 1.15–1.18                  | **0.90**         | **0.76**           |
/// | 16    | 1.12              | **1.10–1.12**              | 1.14             | 0.92               |
/// | 8     | 1.10              | 1.14                       | 1.13             | 0.83               |
///
/// Zen 4 and both Intel Xeons select 32 while Zen 5 selects 16; because the
/// measured AVX-512 model families do not agree on one narrower width, this
/// backend keeps `CHUNK` (64).
const CLASS_PROBE: usize = super::class_probe(CHUNK, CHUNK);

// The safety bound holds in every build, sweep legs included: the kernels slice
// `&input[..CLASS_PROBE]` behind a `len >= CHUNK` guard. The second assertion
// pins the shipped width `CHUNK`; a sweep leg deliberately changes the width
// via `super::CLASS_PROBE_OVERRIDE`.
const _: () = assert!(CLASS_PROBE > 0 && CLASS_PROBE <= CHUNK);

const _: () = assert!(
  super::CLASS_PROBE_OVERRIDE != 0 || CLASS_PROBE == CHUNK,
  "AVX-512 keeps CLASS_PROBE == CHUNK because Zen 4 / Intel (32) and Zen 5 \
   (16) disagreed in probe-sweep run 50624543490 (probe-sweeps.md)."
);

/// Range check [lo, hi] for AVX-512BW (2 ops, same cost as NEON).
///
/// `_mm512_sub_epi8` does wrapping u8 subtraction (identical bit pattern to
/// unsigned). `_mm512_cmple_epu8_mask` then does an unsigned ≤ comparison and
/// returns a `u64` mask directly — no further conversion needed.
#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
pub(crate) fn range_mask(chunk: __m512i, lo: u8, hi: u8) -> u64 {
  let x = _mm512_sub_epi8(chunk, _mm512_set1_epi8(lo as i8));
  _mm512_cmple_epu8_mask(x, _mm512_set1_epi8(hi.wrapping_sub(lo) as i8))
}

// ── per-class mask functions (return u64) ────────────────────────────────────

#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
fn binary_mask(c: __m512i) -> u64 {
  range_mask(c, b'0', b'1')
}

#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
fn octal_digit_mask(c: __m512i) -> u64 {
  range_mask(c, b'0', b'7')
}

#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
fn digit_mask(c: __m512i) -> u64 {
  range_mask(c, b'0', b'9')
}

#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
fn hex_digit_mask(c: __m512i) -> u64 {
  let digit = digit_mask(c);
  let lower = _mm512_or_si512(c, _mm512_set1_epi8(0x20u8 as i8));
  let alpha = range_mask(lower, b'a', b'f');
  digit | alpha
}

#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
fn whitespace_mask(c: __m512i) -> u64 {
  let sp = _mm512_cmpeq_epi8_mask(c, _mm512_set1_epi8(b' ' as i8));
  let tab = _mm512_cmpeq_epi8_mask(c, _mm512_set1_epi8(b'\t' as i8));
  let nl = _mm512_cmpeq_epi8_mask(c, _mm512_set1_epi8(b'\n' as i8));
  let cr = _mm512_cmpeq_epi8_mask(c, _mm512_set1_epi8(b'\r' as i8));
  sp | tab | nl | cr
}

#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
fn alpha_mask(c: __m512i) -> u64 {
  let lower = _mm512_or_si512(c, _mm512_set1_epi8(0x20u8 as i8));
  range_mask(lower, b'a', b'z')
}

#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
fn alphanumeric_mask(c: __m512i) -> u64 {
  alpha_mask(c) | digit_mask(c)
}

#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
fn ident_start_mask(c: __m512i) -> u64 {
  alpha_mask(c) | _mm512_cmpeq_epi8_mask(c, _mm512_set1_epi8(b'_' as i8))
}

#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
fn ident_mask(c: __m512i) -> u64 {
  alphanumeric_mask(c) | _mm512_cmpeq_epi8_mask(c, _mm512_set1_epi8(b'_' as i8))
}

#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
fn lower_mask(c: __m512i) -> u64 {
  range_mask(c, b'a', b'z')
}

#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
fn upper_mask(c: __m512i) -> u64 {
  range_mask(c, b'A', b'Z')
}

#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
fn non_ascii_mask(c: __m512i) -> u64 {
  _mm512_movepi8_mask(c)
}

#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
fn ascii_graphic_mask(c: __m512i) -> u64 {
  range_mask(c, 0x21, 0x7E)
}

#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
fn ascii_control_mask(c: __m512i) -> u64 {
  let ctrl = range_mask(c, 0x00, 0x1F);
  let del = _mm512_cmpeq_epi8_mask(c, _mm512_set1_epi8(0x7F_u8 as i8));
  ctrl | del
}

// ── skip_ascii_class macro ───────────────────────────────────────────────────

/// Loads a bounds-proved `CHUNK`-byte array with an unaligned AVX-512 load.
#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
pub(crate) fn load_chunk(bytes: &[u8; CHUNK]) -> __m512i {
  // SAFETY: `bytes` is `CHUNK` readable bytes, exactly the width `_mm512_loadu_si512`
  // reads, and the load needs no alignment.
  unsafe { _mm512_loadu_si512(bytes.as_ptr().cast()) }
}

/// Cache-line-aligned 4×-unrolled AVX-512 tail for [`skip_ascii`] on inputs
/// longer than `4 * CHUNK` bytes.
#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
fn skip_ascii_long<const CHECK_FIRST: bool>(input: &[u8]) -> usize {
  if CHECK_FIRST {
    let Some(first) = input.first_chunk::<CHUNK>() else {
      return super::cold_prefix_len_with(input, super::prefix_len_ascii);
    };
    let bits = _mm512_movepi8_mask(load_chunk(first));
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
  let (quads, rem) = chunks.as_chunks::<4>();
  for quad @ [b0, b1, b2, b3] in quads {
    if _mm512_movepi8_mask(_mm512_or_si512(
      _mm512_or_si512(load_chunk(b0), load_chunk(b1)),
      _mm512_or_si512(load_chunk(b2), load_chunk(b3)),
    )) != 0
    {
      for b in quad {
        let bits = _mm512_movepi8_mask(load_chunk(b));
        if bits != 0 {
          return b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize;
        }
      }
    }
  }
  if !rem.is_empty() || !tail.is_empty() {
    let Some(last) = input.last_chunk::<{ 4 * CHUNK }>() else {
      return super::cold_prefix_len_with(input, super::prefix_len_ascii);
    };
    let (lc, _) = last.as_chunks::<CHUNK>();
    let Some(quad @ [b0, b1, b2, b3]) = lc.first_chunk::<4>() else {
      return super::cold_prefix_len_with(input, super::prefix_len_ascii);
    };
    if _mm512_movepi8_mask(_mm512_or_si512(
      _mm512_or_si512(load_chunk(b0), load_chunk(b1)),
      _mm512_or_si512(load_chunk(b2), load_chunk(b3)),
    )) != 0
    {
      for b in quad {
        let bits = _mm512_movepi8_mask(load_chunk(b));
        if bits != 0 {
          return b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize;
        }
      }
    }
  }
  len
}

macro_rules! skip_ascii_class {
  (skip_ascii, $prefix_len:ident) => {
    #[inline]
    #[target_feature(enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr")]
    pub(crate) fn skip_ascii(input: &[u8]) -> usize {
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
          let bits = _mm512_movepi8_mask(load_chunk(last));
          return if bits != 0 {
            (len - CHUNK) + bits.trailing_zeros() as usize
          } else {
            len
          };
        }
      } else if len == CHUNK {
        let Some(first) = input.first_chunk::<CHUNK>() else {
          return super::cold_prefix_len_with(input, super::$prefix_len);
        };
        let bits = _mm512_movepi8_mask(load_chunk(first));
        return if bits != 0 {
          bits.trailing_zeros() as usize
        } else {
          len
        };
      }
      if len <= 2 * CHUNK {
        let (Some(b0), Some(b1)) = (input.first_chunk::<CHUNK>(), input.last_chunk::<CHUNK>())
        else {
          return super::cold_prefix_len_with(input, super::$prefix_len);
        };
        if _mm512_movepi8_mask(_mm512_or_si512(load_chunk(b0), load_chunk(b1))) == 0 {
          return len;
        }
        let k0 = _mm512_movepi8_mask(load_chunk(b0));
        if k0 != 0 {
          return k0.trailing_zeros() as usize;
        }
        return (len - CHUNK) + _mm512_movepi8_mask(load_chunk(b1)).trailing_zeros() as usize;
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
        if _mm512_movepi8_mask(_mm512_or_si512(
          _mm512_or_si512(load_chunk(b0), load_chunk(b1)),
          _mm512_or_si512(load_chunk(b2), load_chunk(b3)),
        )) == 0
        {
          return len;
        }
        let k0 = _mm512_movepi8_mask(load_chunk(b0));
        if k0 != 0 {
          return k0.trailing_zeros() as usize;
        }
        let k1 = _mm512_movepi8_mask(load_chunk(b1));
        if k1 != 0 {
          return CHUNK + k1.trailing_zeros() as usize;
        }
        let k2 = _mm512_movepi8_mask(load_chunk(b2));
        if k2 != 0 {
          return (len - 2 * CHUNK) + k2.trailing_zeros() as usize;
        }
        return (len - CHUNK) + _mm512_movepi8_mask(load_chunk(b3)).trailing_zeros() as usize;
      }
      if PROBE == CHUNK {
        skip_ascii_long::<false>(input)
      } else {
        skip_ascii_long::<true>(input)
      }
    }
  };
  ($name:ident, $prefix_len:ident, $mask:ident) => {
    #[inline]
    #[target_feature(enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr")]
    pub(crate) fn $name(input: &[u8]) -> usize {
      skip_ascii_class!(@while input, super::$prefix_len, $mask; true)
    }
  };
  (generic_while $name:ident) => {
    #[inline]
    #[target_feature(enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr")]
    pub(crate) fn $name<C: crate::ClassSpec>(input: &[u8]) -> usize {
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
          let bits = table_match_mask::<C>(load_chunk(first));
          if bits != !0u64 {
            return (!bits).trailing_zeros() as usize;
          }
        }
        if len == CHUNK {
          return len;
        }
        if len <= 2 * CHUNK {
          let Some(last) = input.last_chunk::<CHUNK>() else {
            return super::cold_prefix_len_with(input, super::prefix_len_class::<C>);
          };
          let bits = table_match_mask::<C>(load_chunk(last));
          return if bits != !0u64 {
            (len - CHUNK) + (!bits).trailing_zeros() as usize
          } else {
            len
          };
        }

        let base_addr = input.as_ptr().addr();
        let align_off = CHUNK - (base_addr & (CHUNK - 1));
        let Some(aligned) = input.get(align_off..) else {
          return super::cold_prefix_len_with(input, super::prefix_len_class::<C>);
        };
        let (chunks, tail) = aligned.as_chunks::<CHUNK>();
        if let Some((second, after_second)) = chunks.split_first() {
          let bits = table_match_mask::<C>(load_chunk(second));
          if bits != !0u64 {
            return second.as_ptr().addr().wrapping_sub(base_addr)
              + (!bits).trailing_zeros() as usize;
          }

          let (quads, rest) = after_second.as_chunks::<4>();
          for quad @ [b0, b1, b2, b3] in quads {
            let combined = (table_match_mask::<C>(load_chunk(b0))
              & table_match_mask::<C>(load_chunk(b1)))
              & (table_match_mask::<C>(load_chunk(b2)) & table_match_mask::<C>(load_chunk(b3)));
            if combined != !0u64 {
              for b in quad {
                let bits = table_match_mask::<C>(load_chunk(b));
                if bits != !0u64 {
                  return b.as_ptr().addr().wrapping_sub(base_addr)
                    + (!bits).trailing_zeros() as usize;
                }
              }
            }
          }

          for b in rest {
            let bits = table_match_mask::<C>(load_chunk(b));
            if bits != !0u64 {
              return b.as_ptr().addr().wrapping_sub(base_addr) + (!bits).trailing_zeros() as usize;
            }
          }
        }

        if !tail.is_empty() {
          let Some(last) = input.last_chunk::<CHUNK>() else {
            return super::cold_prefix_len_with(input, super::prefix_len_class::<C>);
          };
          let bits = table_match_mask::<C>(load_chunk(last));
          if bits != !0u64 {
            return (len - CHUNK) + (!bits).trailing_zeros() as usize;
          }
        }
        len
      } else {
        skip_ascii_class!(@while input, super::prefix_len_class::<C>, class_mask::<C>; C::COST <= 8)
      }
    }
  };
  (generic_until $name:ident) => {
    #[inline]
    #[target_feature(enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr")]
    pub(crate) fn $name<C: crate::ClassSpec>(input: &[u8]) -> Option<usize> {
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
          let bits = table_match_mask::<C>(load_chunk(first));
          if bits != 0 {
            return Some(bits.trailing_zeros() as usize);
          }
        }
        if len == CHUNK {
          return None;
        }
        if len <= 2 * CHUNK {
          let Some(last) = input.last_chunk::<CHUNK>() else {
            return super::cold_find_with(input, super::find_class::<C>);
          };
          let bits = table_match_mask::<C>(load_chunk(last));
          return (bits != 0).then(|| (len - CHUNK) + bits.trailing_zeros() as usize);
        }

        let base_addr = input.as_ptr().addr();
        let align_off = CHUNK - (base_addr & (CHUNK - 1));
        let Some(aligned) = input.get(align_off..) else {
          return super::cold_find_with(input, super::find_class::<C>);
        };
        let (chunks, tail) = aligned.as_chunks::<CHUNK>();
        if let Some((second, after_second)) = chunks.split_first() {
          let bits = table_match_mask::<C>(load_chunk(second));
          if bits != 0 {
            return Some(
              second.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize,
            );
          }

          let (quads, rest) = after_second.as_chunks::<4>();
          for quad @ [b0, b1, b2, b3] in quads {
            let combined = (table_match_mask::<C>(load_chunk(b0))
              | table_match_mask::<C>(load_chunk(b1)))
              | (table_match_mask::<C>(load_chunk(b2)) | table_match_mask::<C>(load_chunk(b3)));
            if combined != 0 {
              for b in quad {
                let bits = table_match_mask::<C>(load_chunk(b));
                if bits != 0 {
                  return Some(
                    b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize,
                  );
                }
              }
            }
          }

          for b in rest {
            let bits = table_match_mask::<C>(load_chunk(b));
            if bits != 0 {
              return Some(
                b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize,
              );
            }
          }
        }

        if !tail.is_empty() {
          let Some(last) = input.last_chunk::<CHUNK>() else {
            return super::cold_find_with(input, super::find_class::<C>);
          };
          let bits = table_match_mask::<C>(load_chunk(last));
          if bits != 0 {
            return Some((len - CHUNK) + bits.trailing_zeros() as usize);
          }
        }
        None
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
    // bytes. With the shipped chunk-width probe this folds to `CHUNK` and
    // the generated code is unchanged.
    let (mut cur, rem) = if CLASS_PROBE == CHUNK {
      let Some(r) = input.get(CHUNK..) else {
        return super::cold_prefix_len_with(input, $prefix_len);
      };
      (CHUNK, r)
    } else {
      (0usize, input)
    };

    let unroll: bool = $unroll;
    let (chunks, _) = rem.as_chunks::<CHUNK>();
    if !unroll {
      for b in chunks {
        let bits = $mask(load_chunk(b));
        if bits != !0u64 {
          return cur + (!bits).trailing_zeros() as usize;
        }
        cur += CHUNK;
      }
    } else if let Some((first_chunk, tail_chunks)) = chunks.split_first() {
      let bits = $mask(load_chunk(first_chunk));
      if bits != !0u64 {
        return cur + (!bits).trailing_zeros() as usize;
      }
      cur += CHUNK;

      let (quads, rest) = tail_chunks.as_chunks::<4>();
      for [b0, b1, b2, b3] in quads {
        let m0 = $mask(load_chunk(b0));
        let m1 = $mask(load_chunk(b1));
        let m2 = $mask(load_chunk(b2));
        let m3 = $mask(load_chunk(b3));
        if (m0 & m1) & (m2 & m3) != !0u64 {
          if m0 != !0u64 {
            return cur + (!m0).trailing_zeros() as usize;
          }
          if m1 != !0u64 {
            return cur + CHUNK + (!m1).trailing_zeros() as usize;
          }
          if m2 != !0u64 {
            return cur + 2 * CHUNK + (!m2).trailing_zeros() as usize;
          }
          return cur + 3 * CHUNK + (!m3).trailing_zeros() as usize;
        }
        cur += 4 * CHUNK;
      }

      for b in rest {
        let bits = $mask(load_chunk(b));
        if bits != !0u64 {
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
    let bits = $mask(load_chunk(last));
    let already = cur - overlap_start;
    let scan_mask = (!0u64) << already;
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

    let unroll: bool = $unroll;
    let (chunks, _) = rem.as_chunks::<CHUNK>();
    if !unroll {
      for b in chunks {
        let bits = $mask(load_chunk(b));
        if bits != 0 {
          return Some(cur + bits.trailing_zeros() as usize);
        }
        cur += CHUNK;
      }
    } else if let Some((first_chunk, tail_chunks)) = chunks.split_first() {
      let bits = $mask(load_chunk(first_chunk));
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
        if (m0 | m1) | (m2 | m3) != 0 {
          if m0 != 0 {
            return Some(cur + m0.trailing_zeros() as usize);
          }
          if m1 != 0 {
            return Some(cur + CHUNK + m1.trailing_zeros() as usize);
          }
          if m2 != 0 {
            return Some(cur + 2 * CHUNK + m2.trailing_zeros() as usize);
          }
          return Some(cur + 3 * CHUNK + m3.trailing_zeros() as usize);
        }
        cur += 4 * CHUNK;
      }

      for b in rest {
        let bits = $mask(load_chunk(b));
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
    let bits = $mask(load_chunk(last));
    let already = cur - overlap_start;
    let hit = bits & ((!0u64) << already);
    if hit != 0 {
      Some(overlap_start + hit.trailing_zeros() as usize)
    } else {
      None
    }
  }};
}

/// Bit `i` is set iff lane `i` of `chunk` belongs to `C`'s class, via
/// `_mm512_shuffle_epi8` and `_mm512_test_epi8_mask` (`vptestmb`).
#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
pub(crate) fn table_match_mask<C: crate::ClassSpec>(chunk: __m512i) -> u64 {
  let mask_0f = _mm512_set1_epi8(0x0F);
  let hi_idx = _mm512_and_si512(_mm512_srli_epi16::<4>(chunk), mask_0f);
  match C::TABLE.form {
    TableForm::Rectangles => {
      let lo_tbl = load_chunk(&C::LO_64);
      let hi_tbl = load_chunk(&C::HI_64);
      // When high-nibble rows 8..15 are all empty (`ascii_only`), `vpshufb`
      // zeroes lanes with bit 7 set and ignores bits 4..6, so raw `chunk`
      // indexes `lo_tbl` without masking `& 0x0F`.
      let lo_idx = if C::TABLE.ascii_only {
        chunk
      } else {
        _mm512_and_si512(chunk, mask_0f)
      };
      let lo_bits = _mm512_shuffle_epi8(lo_tbl, lo_idx);
      let hi_bits = _mm512_shuffle_epi8(hi_tbl, hi_idx);
      _mm512_test_epi8_mask(lo_bits, hi_bits)
    }
    TableForm::Universal => {
      let lo_tbl = load_chunk(&C::LO_64);
      let hi_tbl = load_chunk(&C::HI_64);
      let bit_tbl = load_chunk(&UNIVERSAL_BIT_MASK_64);
      let sign_bit = _mm512_set1_epi8(0x80u8 as i8);
      let col_bits = _mm512_or_si512(
        _mm512_shuffle_epi8(lo_tbl, chunk),
        _mm512_shuffle_epi8(hi_tbl, _mm512_xor_si512(chunk, sign_bit)),
      );
      let bit_mask = _mm512_shuffle_epi8(bit_tbl, hi_idx);
      _mm512_test_epi8_mask(col_bits, bit_mask)
    }
  }
}

/// Bits whose byte is in `C`'s class are set: one compare per single byte and
/// one range test per range. `C::CLASS` is a constant here, so both loops
/// unroll and every splat folds.
#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
pub(crate) fn class_mask<C: crate::ClassSpec>(chunk: __m512i) -> u64 {
  let class = C::CLASS;
  let mut acc = 0u64;
  for &byte in class.bytes() {
    acc |= _mm512_cmpeq_epi8_mask(chunk, _mm512_set1_epi8(byte as i8));
  }
  for &(lo, hi) in class.ranges() {
    acc |= range_mask(chunk, lo, hi);
  }
  acc
}

/// Bit `i` is set when lane `i` of `chunk` is in `C`'s class, by the nibble
/// tables or by compares, as the bars above say.
#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
pub(crate) fn members<C: crate::ClassSpec>(chunk: __m512i) -> u64 {
  if C::TABLE.use_table(C::COST, TABLE_MIN, TABLE_MIN_UNIVERSAL) {
    table_match_mask::<C>(chunk)
  } else {
    class_mask::<C>(chunk)
  }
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
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
pub(crate) fn count_matches<Nd>(input: &[u8], needles: Nd) -> usize
where
  Nd: Needles,
{
  // Made once: this kernel runs with the tier, so the proof is free.
  let avx512 = Avx512::new();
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
    let m0 = eq_any_mask_avx512(avx512, set, load_chunk(b0));
    let m1 = eq_any_mask_avx512(avx512, set, load_chunk(b1));
    let m2 = eq_any_mask_avx512(avx512, set, load_chunk(b2));
    let m3 = eq_any_mask_avx512(avx512, set, load_chunk(b3));
    count += (m0.count_ones() + m1.count_ones() + m2.count_ones() + m3.count_ones()) as usize;
    cur += 4 * CHUNK;
  }

  for b in rest {
    let bits = eq_any_mask_avx512(avx512, set, load_chunk(b));
    count += bits.count_ones() as usize;
    cur += CHUNK;
  }

  if cur < len {
    let overlap_start = len - CHUNK;
    let Some(last) = input.last_chunk::<CHUNK>() else {
      return super::cold_count_matches(input, &needles);
    };
    let bits = eq_any_mask_avx512(avx512, set, load_chunk(last));
    let already = cur - overlap_start;
    let scan_mask = (!0u64) << already;
    count += (bits & scan_mask).count_ones() as usize;
  }

  count
}

#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
pub(crate) fn find_last<Nd>(input: &[u8], needles: Nd) -> Option<usize>
where
  Nd: Needles,
{
  // Made once: this kernel runs with the tier, so the proof is free.
  let avx512 = Avx512::new();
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
    let m0 = eq_any_mask_avx512(avx512, set, load_chunk(b0));
    let m1 = eq_any_mask_avx512(avx512, set, load_chunk(b1));
    let m2 = eq_any_mask_avx512(avx512, set, load_chunk(b2));
    let m3 = eq_any_mask_avx512(avx512, set, load_chunk(b3));
    if (m0 | m1) | (m2 | m3) != 0 {
      if m3 != 0 {
        last = Some(cur + 3 * CHUNK + (63 - m3.leading_zeros()) as usize);
      } else if m2 != 0 {
        last = Some(cur + 2 * CHUNK + (63 - m2.leading_zeros()) as usize);
      } else if m1 != 0 {
        last = Some(cur + CHUNK + (63 - m1.leading_zeros()) as usize);
      } else if m0 != 0 {
        last = Some(cur + (63 - m0.leading_zeros()) as usize);
      }
    }
    cur += 4 * CHUNK;
  }

  for b in rest {
    let bits = eq_any_mask_avx512(avx512, set, load_chunk(b));
    if bits != 0 {
      last = Some(cur + (63 - bits.leading_zeros()) as usize);
    }
    cur += CHUNK;
  }

  if cur < len {
    let overlap_start = len - CHUNK;
    let Some(last_chunk) = input.last_chunk::<CHUNK>() else {
      return super::cold_find_last(input, &needles);
    };
    let bits = eq_any_mask_avx512(avx512, set, load_chunk(last_chunk));
    let already = cur - overlap_start;
    let scan_mask = (!0u64) << already;
    let hit_bits = bits & scan_mask;
    if hit_bits != 0 {
      last = Some(overlap_start + (63 - hit_bits.leading_zeros()) as usize);
    }
  }

  last
}

// ── generic skip_until / skip_while ─────────────────────────────────────────

#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
pub(crate) fn skip_until<Nd>(input: &[u8], needles: Nd) -> Option<usize>
where
  Nd: Needles,
{
  // Made once: this kernel runs with the tier, so the proof is free.
  let avx512 = Avx512::new();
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
    let bits = eq_any_mask_avx512(avx512, set, load_chunk(first));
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
    let bits = eq_any_mask_avx512(avx512, set, load_chunk(last));
    return (bits != 0).then(|| (len - CHUNK) + bits.trailing_zeros() as usize);
  }

  let base_addr = input.as_ptr().addr();
  // Above 8 underlying needles, each chunk runs a linear compare chain; scan
  // one chunk at a time so early hits do not pay extra full reductions.
  if set.bytes().len() > 8 {
    let Some(rem) = input.get(CHUNK..) else {
      return super::cold_tail_find(input, &needles);
    };
    let (chunks, tail) = rem.as_chunks::<CHUNK>();
    for b in chunks {
      let bits = eq_any_mask_avx512(avx512, set, load_chunk(b));
      if bits != 0 {
        return Some(b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize);
      }
    }
    if !tail.is_empty() {
      let Some(last) = input.last_chunk::<CHUNK>() else {
        return super::cold_tail_find(input, &needles);
      };
      let bits = eq_any_mask_avx512(avx512, set, load_chunk(last));
      if bits != 0 {
        return Some((len - CHUNK) + bits.trailing_zeros() as usize);
      }
    }
    return None;
  }

  let align_off = CHUNK - (base_addr & (CHUNK - 1));
  let Some(aligned) = input.get(align_off..) else {
    return super::cold_tail_find(input, &needles);
  };
  let (chunks, tail) = aligned.as_chunks::<CHUNK>();
  if let Some((second, after_second)) = chunks.split_first() {
    let bits = eq_any_mask_avx512(avx512, set, load_chunk(second));
    if bits != 0 {
      return Some(second.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize);
    }

    let (quads, rest) = after_second.as_chunks::<4>();
    for quad @ [b0, b1, b2, b3] in quads {
      let combined = (eq_any_mask_avx512(avx512, set, load_chunk(b0))
        | eq_any_mask_avx512(avx512, set, load_chunk(b1)))
        | (eq_any_mask_avx512(avx512, set, load_chunk(b2))
          | eq_any_mask_avx512(avx512, set, load_chunk(b3)));
      if combined != 0 {
        for b in quad {
          let bits = eq_any_mask_avx512(avx512, set, load_chunk(b));
          if bits != 0 {
            return Some(
              b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize,
            );
          }
        }
      }
    }

    for b in rest {
      let bits = eq_any_mask_avx512(avx512, set, load_chunk(b));
      if bits != 0 {
        return Some(b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize);
      }
    }
  }

  if !tail.is_empty() {
    let Some(last) = input.last_chunk::<CHUNK>() else {
      return super::cold_tail_find(input, &needles);
    };
    let bits = eq_any_mask_avx512(avx512, set, load_chunk(last));
    if bits != 0 {
      return Some((len - CHUNK) + bits.trailing_zeros() as usize);
    }
  }
  None
}

#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
pub(crate) fn skip_while<const HEAD_PROBED: bool, Nd>(input: &[u8], needles: Nd) -> usize
where
  Nd: Needles,
{
  // Made once: this kernel runs with the tier, so the proof is free.
  let avx512 = Avx512::new();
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
  let pre_probed = if HEAD_PROBED && super::NEEDLE_PROBE_OVERRIDE.is_none() {
    8usize
  } else {
    0usize
  };
  if probe > pre_probed {
    let Some(head) = input.get(pre_probed..probe) else {
      return super::cold_prefix_len(input, &needles);
    };
    let first = needles.prefix_len(head);
    if first != probe - pre_probed {
      return pre_probed + first;
    }
  }

  let (base_off, scan) = if probe == CHUNK {
    if len == CHUNK {
      return len;
    }
    if len <= 2 * CHUNK {
      let Some(last) = input.last_chunk::<CHUNK>() else {
        return super::cold_prefix_len(input, &needles);
      };
      let bits = eq_any_mask_avx512(avx512, set, load_chunk(last));
      return if bits != !0u64 {
        (len - CHUNK) + (!bits).trailing_zeros() as usize
      } else {
        len
      };
    }
    (0usize, input)
  } else if probe > 0 {
    if len < CHUNK + probe {
      let Some(last) = input.last_chunk::<CHUNK>() else {
        return super::cold_prefix_len(input, &needles);
      };
      let bits = eq_any_mask_avx512(avx512, set, load_chunk(last));
      return if bits != !0u64 {
        (len - CHUNK) + (!bits).trailing_zeros() as usize
      } else {
        len
      };
    }
    let Some(body) = input.get(probe..) else {
      return super::cold_prefix_len(input, &needles);
    };
    (probe, body)
  } else {
    (0usize, input)
  };
  let scan_len = scan.len();
  if probe != CHUNK {
    let Some(first) = scan.first_chunk::<CHUNK>() else {
      return super::cold_prefix_len(input, &needles);
    };
    let bits = eq_any_mask_avx512(avx512, set, load_chunk(first));
    if bits != !0u64 {
      return base_off + (!bits).trailing_zeros() as usize;
    }
    if scan_len == CHUNK {
      return len;
    }
    if scan_len <= 2 * CHUNK {
      let Some(last) = scan.last_chunk::<CHUNK>() else {
        return super::cold_prefix_len(input, &needles);
      };
      let bits = eq_any_mask_avx512(avx512, set, load_chunk(last));
      return if bits != !0u64 {
        (len - CHUNK) + (!bits).trailing_zeros() as usize
      } else {
        len
      };
    }
  }

  let base_addr = input.as_ptr().addr();
  let scan_addr = scan.as_ptr().addr();
  // Above 8 underlying needles, each chunk runs a linear compare chain; scan
  // one chunk at a time so early exits do not pay extra full reductions.
  if set.bytes().len() > 8 {
    let Some(rem) = scan.get(CHUNK..) else {
      return super::cold_prefix_len(input, &needles);
    };
    let (chunks, tail) = rem.as_chunks::<CHUNK>();
    for b in chunks {
      let bits = eq_any_mask_avx512(avx512, set, load_chunk(b));
      if bits != !0u64 {
        return b.as_ptr().addr().wrapping_sub(base_addr) + (!bits).trailing_zeros() as usize;
      }
    }
    if !tail.is_empty() {
      let Some(last) = input.last_chunk::<CHUNK>() else {
        return super::cold_prefix_len(input, &needles);
      };
      let bits = eq_any_mask_avx512(avx512, set, load_chunk(last));
      if bits != !0u64 {
        return (len - CHUNK) + (!bits).trailing_zeros() as usize;
      }
    }
    return len;
  }

  let align_off = CHUNK - (scan_addr & (CHUNK - 1));
  let Some(aligned) = scan.get(align_off..) else {
    return super::cold_prefix_len(input, &needles);
  };
  let (chunks, tail) = aligned.as_chunks::<CHUNK>();
  if let Some((second, after_second)) = chunks.split_first() {
    let bits = eq_any_mask_avx512(avx512, set, load_chunk(second));
    if bits != !0u64 {
      return second.as_ptr().addr().wrapping_sub(base_addr) + (!bits).trailing_zeros() as usize;
    }

    let (quads, rest) = after_second.as_chunks::<4>();
    for quad @ [b0, b1, b2, b3] in quads {
      let combined = (eq_any_mask_avx512(avx512, set, load_chunk(b0))
        & eq_any_mask_avx512(avx512, set, load_chunk(b1)))
        & (eq_any_mask_avx512(avx512, set, load_chunk(b2))
          & eq_any_mask_avx512(avx512, set, load_chunk(b3)));
      if combined != !0u64 {
        for b in quad {
          let bits = eq_any_mask_avx512(avx512, set, load_chunk(b));
          if bits != !0u64 {
            return b.as_ptr().addr().wrapping_sub(base_addr) + (!bits).trailing_zeros() as usize;
          }
        }
      }
    }

    for b in rest {
      let bits = eq_any_mask_avx512(avx512, set, load_chunk(b));
      if bits != !0u64 {
        return b.as_ptr().addr().wrapping_sub(base_addr) + (!bits).trailing_zeros() as usize;
      }
    }
  }

  if !tail.is_empty() {
    let Some(last) = input.last_chunk::<CHUNK>() else {
      return super::cold_prefix_len(input, &needles);
    };
    let bits = eq_any_mask_avx512(avx512, set, load_chunk(last));
    if bits != !0u64 {
      return (len - CHUNK) + (!bits).trailing_zeros() as usize;
    }
  }
  len
}

/// Finds the lowest index `i` with `i + 1 < input.len()` such that
/// `input[i] == first && input[i + 1] == second`.
#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
pub(crate) fn skip_until_pair(input: &[u8], first: u8, second: u8) -> Option<usize> {
  let len = input.len();
  if len <= CHUNK {
    return super::scalar_skip_until_pair(input, first, second);
  }
  let n = len - 1;
  let (Some(a), Some(b)) = (input.get(..n), input.get(1..)) else {
    return super::cold_find_pair(input, first, second);
  };
  let s0 = _mm512_set1_epi8(first as i8);
  let s1 = _mm512_set1_epi8(second as i8);

  let (Some(a_first), Some(b_first)) = (a.first_chunk::<CHUNK>(), b.first_chunk::<CHUNK>()) else {
    return super::cold_find_pair(input, first, second);
  };
  let bits = _mm512_cmpeq_epi8_mask(load_chunk(a_first), s0)
    & _mm512_cmpeq_epi8_mask(load_chunk(b_first), s1);
  if bits != 0 {
    return Some(bits.trailing_zeros() as usize);
  }
  if n == CHUNK {
    return None;
  }
  if n <= 2 * CHUNK {
    let (Some(a_last), Some(b_last)) = (a.last_chunk::<CHUNK>(), b.last_chunk::<CHUNK>()) else {
      return super::cold_find_pair(input, first, second);
    };
    let bits = _mm512_cmpeq_epi8_mask(load_chunk(a_last), s0)
      & _mm512_cmpeq_epi8_mask(load_chunk(b_last), s1);
    return if bits != 0 {
      Some((n - CHUNK) + bits.trailing_zeros() as usize)
    } else {
      None
    };
  }

  let base_addr = input.as_ptr().addr();
  let align_off = CHUNK - (base_addr & (CHUNK - 1));
  let (Some(a_aligned), Some(b_aligned)) = (a.get(align_off..), b.get(align_off..)) else {
    return super::cold_find_pair(input, first, second);
  };
  let (a_chunks, a_tail) = a_aligned.as_chunks::<CHUNK>();
  let (b_chunks, _) = b_aligned.as_chunks::<CHUNK>();
  if let (Some((a_sec, a_after)), Some((b_sec, b_after))) =
    (a_chunks.split_first(), b_chunks.split_first())
  {
    let bits =
      _mm512_cmpeq_epi8_mask(load_chunk(a_sec), s0) & _mm512_cmpeq_epi8_mask(load_chunk(b_sec), s1);
    if bits != 0 {
      return Some(a_sec.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize);
    }

    let (a_quads, a_rem) = a_after.as_chunks::<4>();
    let (b_quads, b_rem) = b_after.as_chunks::<4>();
    for ([a0, a1, a2, a3], [b0, b1, b2, b3]) in a_quads.iter().zip(b_quads.iter()) {
      let m0 =
        _mm512_cmpeq_epi8_mask(load_chunk(a0), s0) & _mm512_cmpeq_epi8_mask(load_chunk(b0), s1);
      let m1 =
        _mm512_cmpeq_epi8_mask(load_chunk(a1), s0) & _mm512_cmpeq_epi8_mask(load_chunk(b1), s1);
      let m2 =
        _mm512_cmpeq_epi8_mask(load_chunk(a2), s0) & _mm512_cmpeq_epi8_mask(load_chunk(b2), s1);
      let m3 =
        _mm512_cmpeq_epi8_mask(load_chunk(a3), s0) & _mm512_cmpeq_epi8_mask(load_chunk(b3), s1);
      if (m0 | m1) | (m2 | m3) != 0 {
        if m0 != 0 {
          return Some(a0.as_ptr().addr().wrapping_sub(base_addr) + m0.trailing_zeros() as usize);
        }
        if m1 != 0 {
          return Some(a1.as_ptr().addr().wrapping_sub(base_addr) + m1.trailing_zeros() as usize);
        }
        if m2 != 0 {
          return Some(a2.as_ptr().addr().wrapping_sub(base_addr) + m2.trailing_zeros() as usize);
        }
        return Some(a3.as_ptr().addr().wrapping_sub(base_addr) + m3.trailing_zeros() as usize);
      }
    }

    for (ac, bc) in a_rem.iter().zip(b_rem.iter()) {
      let bits =
        _mm512_cmpeq_epi8_mask(load_chunk(ac), s0) & _mm512_cmpeq_epi8_mask(load_chunk(bc), s1);
      if bits != 0 {
        return Some(ac.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize);
      }
    }
  }

  if !a_tail.is_empty() {
    let (Some(a_last), Some(b_last)) = (a.last_chunk::<CHUNK>(), b.last_chunk::<CHUNK>()) else {
      return super::cold_find_pair(input, first, second);
    };
    let bits = _mm512_cmpeq_epi8_mask(load_chunk(a_last), s0)
      & _mm512_cmpeq_epi8_mask(load_chunk(b_last), s1);
    if bits != 0 {
      return Some((n - CHUNK) + bits.trailing_zeros() as usize);
    }
  }
  None
}
