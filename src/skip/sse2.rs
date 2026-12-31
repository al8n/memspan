//! SSE2 (128-bit) implementations of `skip_until`, `skip_while`, and the
//! specialized ASCII-class scanners.
//!
//! Every kernel here is a safe `#[target_feature]` function. Calling one from
//! code without that feature still takes `unsafe`, so the dispatcher in
//! `skip/mod.rs` makes each call behind the SSE2 check it states. Every
//! vector load goes through `load_chunk`, which reads a bounds-proved
//! `&[u8; CHUNK]`.
//!
//! **Position extraction.** Unlike the NEON path (which uses the
//! `vshrn`/nibble-mask trick), x86's `_mm_movemask_epi8` extracts one bit per
//! lane into a 16-bit integer, so the first matching lane is simply
//! `bits.trailing_zeros()` — no division by 4.

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::Needles;
use crate::class::table::ClassTable;
#[cfg(target_arch = "x86_64")]
use crate::class::table::{TableForm, UNIVERSAL_BIT_MASK};
use crate::needles::NeedleSet;
use crate::needles::arch::x86::eq_any_mask_sse2;

const CHUNK: usize = 16;

/// Scalar probe width before the needle vector loop for fixed-count sets
/// (`u8`, `[u8; N]`) in `skip_until`.
///
/// Measured by `.github/workflows/exit-test.yml` (`needle_probes=0,8,16,32,64`)
/// across EPYC 7763, EPYC 9V45, Xeon 8573C and Xeon 6975P-C:
///
/// | probe | EPYC 7763 max (gm) | EPYC 9V45 max (gm) | Xeon 8573C max (gm) | Xeon 6975P-C max (gm) |
/// |-------|--------------------|--------------------|---------------------|-----------------------|
/// | 16    | 4.39x (1.25x)      | 3.96x (1.13x)      | 4.73x (1.34x)       | 4.57x (1.28x)         |
/// | 8     | 3.78x (1.14x)      | 3.33x (1.06x)      | 3.92x (1.21x)       | 3.80x (1.18x)         |
/// | **0** | **2.40x (1.07x)**  | **1.90x (1.09x)**  | **1.88x (1.10x)**   | **2.03x (1.14x)**     |
///
/// Width 0 wins decisively on every model for fixed-count `skip_until`.
const NEEDLE_PROBE: usize = super::needle_probe(0, CHUNK);

/// Scalar probe width for dynamic `&[u8]` slice needles (up to 8 bytes) in
/// `skip_until` and for small-set `skip_while`.
///
/// On runtime slice sets (`graphql_ignored`, `quote_or_escape`) and short-run
/// `skip_while` (`pretty_json`), width 0 runs at 1.16x–1.88x of width `CHUNK`,
/// while width 8 holds 0.86x–1.10x across all four x86 models. Overridden
/// uniformly when `memspan_needle_probe` is set.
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
  "SSE2 pins NEEDLE_PROBE=0, SHORT_NEEDLE_PROBE=8 and LARGE_NEEDLE_PROBE=CHUNK (see doc comment)."
);

/// Minimum class cost (`bytes + 2 * ranges`) to select the nibble-table path
/// for [`TableForm::Rectangles`] in the 128-bit x86-64-v3 class kernels.
///
/// The bars are (5, 7), measured across EPYC 7763, EPYC 9V74, EPYC 9V45, Xeon
/// 8573C and Xeon 6975P-C (`.github/workflows/exit-test.yml`): cost-3
/// and cost-4 classes lose 1.06x–1.52x with tables, while cost-5 `FieldContent`
/// and cost-21 `Tchar` win or hold parity.
#[cfg(target_arch = "x86_64")]
const TABLE_MIN_V3: usize = super::table_min(5);
/// Minimum class cost for [`TableForm::Universal`] in the 128-bit x86-64-v3 kernels.
#[cfg(target_arch = "x86_64")]
const TABLE_MIN_UNIVERSAL_V3: usize = super::table_min(7);
/// Scalar probe width before the 128-bit x86-64-v3 nibble-table loop.
///
/// Unanimously 0 across EPYC 7763, EPYC 9V45 and Xeon 6975P-C
/// (`.github/workflows/exit-test.yml`): worst-case ratio drops from
/// 4.00x–5.49x at 32 B and 2.33x–2.60x at 8 B to 1.31x–1.41x at 0 B.
#[cfg(target_arch = "x86_64")]
const TABLE_PROBE_V3: usize = super::table_probe(0, CHUNK);

#[cfg(target_arch = "x86_64")]
const _: () = assert!(CHUNK.checked_sub(TABLE_PROBE_V3).is_some());
#[cfg(target_arch = "x86_64")]
const _: () = assert!(
  super::TABLE_MIN_OVERRIDE.is_some() || (TABLE_MIN_V3 == 5 && TABLE_MIN_UNIVERSAL_V3 == 7),
  "128-bit v3 table cost bars are pinned at (5, 7) (see doc comment)."
);
#[cfg(target_arch = "x86_64")]
const _: () = assert!(
  super::TABLE_PROBE_OVERRIDE.is_some() || TABLE_PROBE_V3 == 0,
  "128-bit v3 TABLE_PROBE is pinned at 0 (see doc comment)."
);

/// Bytes classified scalar before the vector loop, narrower than one chunk.
///
/// See [`crate::skip::class_probe`], and the AVX2 backend's `CLASS_PROBE` for
/// the mechanism: the probe unrolls into one short-circuit branch tree per
/// byte, and the cost tracks the number of predicate terms, so it lands on the
/// identifier classes. (Not linked: that module is `x86_64`-only and this one
/// also builds for 32-bit `x86`.)
///
/// Measured by `.github/workflows/probe-sweep.yml` (run `31298019336`) on an
/// AMD EPYC 7763, two interleaved rounds per width, as a ratio to a plain
/// scalar `position` loop measured in the same run. Above 1.00 is slower than
/// the code the scanner replaced:
///
/// | probe | `skip_ident` | `skip_ident_start` |
/// |-------|--------------|--------------------|
/// | 16    | 1.41         | 1.27               |
/// | **8** | 1.18         | **0.68**           |
/// | 4     | 1.16         | 1.12               |
///
/// Eight is the only width measured that puts `skip_ident_start` back under
/// the scalar loop, and that is what selects it.
///
/// **`skip_ident` does not reach parity on this tier at any width tested.**
/// Narrowing improves it from 1.41 to 1.18, and 4 is nominally better again at
/// 1.16, but both still lose to the plain scalar loop. This constant does not
/// fix that class here; 4 is not chosen for it because 1.16 and 1.18 are two
/// losses, and picking between them would cost `skip_ident_start` the only
/// crossing the sweep found.
///
/// Narrowing is not free on the classes that already win: `skip_octal_digits`
/// moves 0.68 -> 0.84 and `skip_whitespace` 0.65 -> 0.70. Both stay wins. Those
/// magnitudes describe the sweep's one shared synthetic schedule, not any
/// caller, and its rows must not be summed.
const CLASS_PROBE: usize = super::class_probe(8, CHUNK);

// Two assertions with two lifetimes. The first is the safety bound and holds in
// every build, sweep legs included: the kernels slice `&input[..CLASS_PROBE]`
// behind a `len >= CHUNK` guard, so a probe wider than a chunk would index past
// the end. The second pins the width this backend *ships*, which a sweep leg
// deliberately changes -- see `super::CLASS_PROBE_OVERRIDE` for why that gate
// reads the selected value rather than testing the cfg name.
const _: () = assert!(CLASS_PROBE > 0 && CLASS_PROBE <= CHUNK);

const _: () = assert!(
  super::CLASS_PROBE_OVERRIDE != 0 || CLASS_PROBE == 8,
  "SSE2 ships an 8-byte ASCII-class probe. Widening it reverts a measured \
   narrowing that no test in this crate can fail on, so it fails here instead. \
   The sweep table that chose 8 is in `CLASS_PROBE`'s doc comment above; moving \
   this number means editing that comment in the same commit."
);

/// Tests whether each byte of `chunk` lies in `[lo, hi]` (inclusive, unsigned).
///
/// Algorithm (3 ops vs NEON's 2):
/// 1. `x = chunk - lo` (wrapping mod 256 — same bit pattern as unsigned wrap)
/// 2. `min(x, hi-lo)` clamps in-range values to themselves, out-of-range to `hi-lo`
/// 3. `cmpeq(x, min)` is 0xFF only where `x ≤ hi-lo`, i.e. byte ∈ [lo, hi]
#[inline]
#[target_feature(enable = "sse2")]
pub(crate) fn range_mask(chunk: __m128i, lo: u8, hi: u8) -> __m128i {
  let x = _mm_sub_epi8(chunk, _mm_set1_epi8(lo as i8));
  let limit = _mm_set1_epi8(hi.wrapping_sub(lo) as i8);
  _mm_cmpeq_epi8(x, _mm_min_epu8(x, limit))
}

// ── per-class mask functions ─────────────────────────────────────────────────

#[inline]
#[target_feature(enable = "sse2")]
fn binary_mask(c: __m128i) -> __m128i {
  range_mask(c, b'0', b'1')
}

#[inline]
#[target_feature(enable = "sse2")]
fn octal_digit_mask(c: __m128i) -> __m128i {
  range_mask(c, b'0', b'7')
}

#[inline]
#[target_feature(enable = "sse2")]
fn digit_mask(c: __m128i) -> __m128i {
  range_mask(c, b'0', b'9')
}

#[inline]
#[target_feature(enable = "sse2")]
fn hex_digit_mask(c: __m128i) -> __m128i {
  let digit = digit_mask(c);
  let lower = _mm_or_si128(c, _mm_set1_epi8(0x20u8 as i8));
  let alpha = range_mask(lower, b'a', b'f');
  _mm_or_si128(digit, alpha)
}

#[inline]
#[target_feature(enable = "sse2")]
fn whitespace_mask(c: __m128i) -> __m128i {
  let sp = _mm_cmpeq_epi8(c, _mm_set1_epi8(b' ' as i8));
  let tab = _mm_cmpeq_epi8(c, _mm_set1_epi8(b'\t' as i8));
  let nl = _mm_cmpeq_epi8(c, _mm_set1_epi8(b'\n' as i8));
  let cr = _mm_cmpeq_epi8(c, _mm_set1_epi8(b'\r' as i8));
  _mm_or_si128(_mm_or_si128(sp, tab), _mm_or_si128(nl, cr))
}

#[inline]
#[target_feature(enable = "sse2")]
fn alpha_mask(c: __m128i) -> __m128i {
  let lower = _mm_or_si128(c, _mm_set1_epi8(0x20u8 as i8));
  range_mask(lower, b'a', b'z')
}

#[inline]
#[target_feature(enable = "sse2")]
fn alphanumeric_mask(c: __m128i) -> __m128i {
  _mm_or_si128(alpha_mask(c), digit_mask(c))
}

#[inline]
#[target_feature(enable = "sse2")]
fn ident_start_mask(c: __m128i) -> __m128i {
  _mm_or_si128(alpha_mask(c), _mm_cmpeq_epi8(c, _mm_set1_epi8(b'_' as i8)))
}

#[inline]
#[target_feature(enable = "sse2")]
fn ident_mask(c: __m128i) -> __m128i {
  _mm_or_si128(
    alphanumeric_mask(c),
    _mm_cmpeq_epi8(c, _mm_set1_epi8(b'_' as i8)),
  )
}

#[inline]
#[target_feature(enable = "sse2")]
fn lower_mask(c: __m128i) -> __m128i {
  range_mask(c, b'a', b'z')
}

#[inline]
#[target_feature(enable = "sse2")]
fn upper_mask(c: __m128i) -> __m128i {
  range_mask(c, b'A', b'Z')
}

/// Every non-ASCII byte already has bit 7 set (`0x80..=0xFF`), and `movemask`
/// reads only bit 7 of each lane.
#[inline]
#[target_feature(enable = "sse2")]
fn non_ascii_mask(c: __m128i) -> __m128i {
  c
}

#[inline]
#[target_feature(enable = "sse2")]
fn ascii_graphic_mask(c: __m128i) -> __m128i {
  range_mask(c, 0x21, 0x7E)
}

#[inline]
#[target_feature(enable = "sse2")]
fn ascii_control_mask(c: __m128i) -> __m128i {
  let ctrl = range_mask(c, 0x00, 0x1F);
  let del = _mm_cmpeq_epi8(c, _mm_set1_epi8(0x7F_u8 as i8));
  _mm_or_si128(ctrl, del)
}

/// Extracts a 16-bit match bitmask (1 bit per lane, bit 0 = lane 0).
#[inline]
#[target_feature(enable = "sse2")]
fn movemask(m: __m128i) -> u32 {
  _mm_movemask_epi8(m) as u32
}

/// Loads a bounds-proved `CHUNK`-byte array with an unaligned SSE2 load.
#[inline]
#[target_feature(enable = "sse2")]
pub(crate) fn load_chunk(bytes: &[u8; CHUNK]) -> __m128i {
  // SAFETY: `bytes` is `CHUNK` readable bytes, exactly the width `_mm_loadu_si128`
  // reads, and the load needs no alignment.
  unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) }
}

/// Aligned 8×-unrolled SSE2 tail for [`skip_ascii`] on inputs longer than
/// `4 * CHUNK` bytes.
#[inline]
#[target_feature(enable = "sse2")]
fn skip_ascii_long<const CHECK_FIRST: bool>(input: &[u8]) -> usize {
  let len = input.len();
  let base_addr = input.as_ptr().addr();
  if len < 8 * CHUNK {
    let (Some(front), Some(back)) = (
      input.first_chunk::<{ 4 * CHUNK }>(),
      input.last_chunk::<{ 4 * CHUNK }>(),
    ) else {
      return super::cold_prefix_len_with(input, super::prefix_len_ascii);
    };
    let (fc, _) = front.as_chunks::<CHUNK>();
    let (bc, _) = back.as_chunks::<CHUNK>();
    let (Some(q0 @ [a0, a1, a2, a3]), Some(q1 @ [b0, b1, b2, b3])) =
      (fc.first_chunk::<4>(), bc.first_chunk::<4>())
    else {
      return super::cold_prefix_len_with(input, super::prefix_len_ascii);
    };
    if movemask(_mm_or_si128(
      _mm_or_si128(load_chunk(a0), load_chunk(a1)),
      _mm_or_si128(load_chunk(a2), load_chunk(a3)),
    )) != 0
    {
      for b in q0 {
        let bits = movemask(load_chunk(b));
        if bits != 0 {
          return b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize;
        }
      }
    }
    if movemask(_mm_or_si128(
      _mm_or_si128(load_chunk(b0), load_chunk(b1)),
      _mm_or_si128(load_chunk(b2), load_chunk(b3)),
    )) != 0
    {
      for b in q1 {
        let bits = movemask(load_chunk(b));
        if bits != 0 {
          return b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize;
        }
      }
    }
    return len;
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

  let align_off = CHUNK - (base_addr & (CHUNK - 1));
  let Some(aligned) = input.get(align_off..) else {
    return super::cold_prefix_len_with(input, super::prefix_len_ascii);
  };
  let (chunks, tail) = aligned.as_chunks::<CHUNK>();
  let (octs, rem) = chunks.as_chunks::<8>();
  for oct @ [b0, b1, b2, b3, b4, b5, b6, b7] in octs {
    let lo = _mm_or_si128(
      _mm_or_si128(load_chunk(b0), load_chunk(b1)),
      _mm_or_si128(load_chunk(b2), load_chunk(b3)),
    );
    let hi = _mm_or_si128(
      _mm_or_si128(load_chunk(b4), load_chunk(b5)),
      _mm_or_si128(load_chunk(b6), load_chunk(b7)),
    );
    if movemask(_mm_or_si128(lo, hi)) != 0 {
      for b in oct {
        let bits = movemask(load_chunk(b));
        if bits != 0 {
          return b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize;
        }
      }
    }
  }
  if !rem.is_empty() || !tail.is_empty() {
    let Some(last) = input.last_chunk::<{ 8 * CHUNK }>() else {
      return super::cold_prefix_len_with(input, super::prefix_len_ascii);
    };
    let (lc, _) = last.as_chunks::<CHUNK>();
    let Some(oct @ [b0, b1, b2, b3, b4, b5, b6, b7]) = lc.first_chunk::<8>() else {
      return super::cold_prefix_len_with(input, super::prefix_len_ascii);
    };
    let lo = _mm_or_si128(
      _mm_or_si128(load_chunk(b0), load_chunk(b1)),
      _mm_or_si128(load_chunk(b2), load_chunk(b3)),
    );
    let hi = _mm_or_si128(
      _mm_or_si128(load_chunk(b4), load_chunk(b5)),
      _mm_or_si128(load_chunk(b6), load_chunk(b7)),
    );
    if movemask(_mm_or_si128(lo, hi)) != 0 {
      for b in oct {
        let bits = movemask(load_chunk(b));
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
    #[target_feature(enable = "sse2")]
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
          let bits = movemask(load_chunk(last));
          return if bits != 0 {
            (len - CHUNK) + bits.trailing_zeros() as usize
          } else {
            len
          };
        }
      }
      if len <= 2 * CHUNK {
        let (Some(b0), Some(b1)) = (input.first_chunk::<CHUNK>(), input.last_chunk::<CHUNK>())
        else {
          return super::cold_prefix_len_with(input, super::$prefix_len);
        };
        if movemask(_mm_or_si128(load_chunk(b0), load_chunk(b1))) == 0 {
          return len;
        }
        let k0 = movemask(load_chunk(b0));
        if k0 != 0 {
          return k0.trailing_zeros() as usize;
        }
        return (len - CHUNK) + movemask(load_chunk(b1)).trailing_zeros() as usize;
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
        if movemask(_mm_or_si128(
          _mm_or_si128(load_chunk(b0), load_chunk(b1)),
          _mm_or_si128(load_chunk(b2), load_chunk(b3)),
        )) == 0
        {
          return len;
        }
        let k0 = movemask(load_chunk(b0));
        if k0 != 0 {
          return k0.trailing_zeros() as usize;
        }
        let k1 = movemask(load_chunk(b1));
        if k1 != 0 {
          return CHUNK + k1.trailing_zeros() as usize;
        }
        let k2 = movemask(load_chunk(b2));
        if k2 != 0 {
          return (len - 2 * CHUNK) + k2.trailing_zeros() as usize;
        }
        return (len - CHUNK) + movemask(load_chunk(b3)).trailing_zeros() as usize;
      }
      if PROBE == CHUNK {
        skip_ascii_long::<false>(input)
      } else {
        skip_ascii_long::<true>(input)
      }
    }
  };
  ($name:ident, $prefix_len:ident, $mask:ident, $feature:literal) => {
    #[inline]
    #[target_feature(enable = $feature)]
    pub(crate) fn $name(input: &[u8]) -> usize {
      skip_ascii_class!(@while input, super::$prefix_len, $mask; true)
    }
  };
  (generic_while $name:ident) => {
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) fn $name<C: crate::ClassSpec>(input: &[u8]) -> usize {
      skip_ascii_class!(@while input, super::prefix_len_class::<C>, class_mask::<C>; C::COST <= 8)
    }
  };
  (generic_until $name:ident) => {
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) fn $name<C: crate::ClassSpec>(input: &[u8]) -> Option<usize> {
      skip_ascii_class!(@until input, super::find_class::<C>, class_mask::<C>; C::COST <= 8)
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

    let unroll: bool = $unroll;
    let (chunks, _) = rem.as_chunks::<CHUNK>();
    if !unroll {
      for b in chunks {
        let bits = movemask($mask(load_chunk(b)));
        if bits != 0xFFFF {
          return cur + ((!bits) & 0xFFFF).trailing_zeros() as usize;
        }
        cur += CHUNK;
      }
    } else if let Some((first_chunk, tail_chunks)) = chunks.split_first() {
      let bits = movemask($mask(load_chunk(first_chunk)));
      if bits != 0xFFFF {
        return cur + ((!bits) & 0xFFFF).trailing_zeros() as usize;
      }
      cur += CHUNK;

      let (quads, rest) = tail_chunks.as_chunks::<4>();
      for [b0, b1, b2, b3] in quads {
        let m0 = $mask(load_chunk(b0));
        let m1 = $mask(load_chunk(b1));
        let m2 = $mask(load_chunk(b2));
        let m3 = $mask(load_chunk(b3));
        let combined = movemask(_mm_and_si128(_mm_and_si128(m0, m1), _mm_and_si128(m2, m3)));
        if combined != 0xFFFF {
          let k0 = movemask(m0);
          if k0 != 0xFFFF {
            return cur + ((!k0) & 0xFFFF).trailing_zeros() as usize;
          }
          let k1 = movemask(m1);
          if k1 != 0xFFFF {
            return cur + CHUNK + ((!k1) & 0xFFFF).trailing_zeros() as usize;
          }
          let k2 = movemask(m2);
          if k2 != 0xFFFF {
            return cur + 2 * CHUNK + ((!k2) & 0xFFFF).trailing_zeros() as usize;
          }
          let k3 = movemask(m3);
          return cur + 3 * CHUNK + ((!k3) & 0xFFFF).trailing_zeros() as usize;
        }
        cur += 4 * CHUNK;
      }

      for b in rest {
        let bits = movemask($mask(load_chunk(b)));
        if bits != 0xFFFF {
          return cur + ((!bits) & 0xFFFF).trailing_zeros() as usize;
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
    let non_match = (!bits) & scan_mask & 0xFFFF;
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
        if movemask(_mm_or_si128(_mm_or_si128(m0, m1), _mm_or_si128(m2, m3))) != 0 {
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

/// Lanes whose byte is in `C`'s class are all-ones: one compare per single
/// byte and one range test per range. `C::CLASS` is a constant here, so both
/// loops unroll and every splat folds.
#[inline]
#[target_feature(enable = "sse2")]
fn class_mask<C: crate::ClassSpec>(chunk: __m128i) -> __m128i {
  let class = C::CLASS;
  let mut acc = _mm_setzero_si128();
  for &byte in class.bytes() {
    acc = _mm_or_si128(acc, _mm_cmpeq_epi8(chunk, _mm_set1_epi8(byte as i8)));
  }
  for &(lo, hi) in class.ranges() {
    acc = _mm_or_si128(acc, range_mask(chunk, lo, hi));
  }
  acc
}

/// Bit `i` is set when lane `i` of `chunk` is in `C`'s class. SSE2 has no byte
/// shuffle, so every class takes the compares.
#[inline]
#[target_feature(enable = "sse2")]
pub(crate) fn members<C: crate::ClassSpec>(chunk: __m128i) -> u32 {
  movemask(class_mask::<C>(chunk))
}

// The generic class kernels: `skip_while_class` and `skip_until_class`.
skip_ascii_class!(generic_while skip_while_class);
skip_ascii_class!(generic_until skip_until_class);

/// 128-bit nibble-table non-match mask (`0xFF` where byte is NOT in `C`, `0x00`
/// where it is), compiled under the x86-64-v3 set (`_mm_shuffle_epi8`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
pub(crate) fn table_non_match_mask_v3<C: crate::ClassSpec>(chunk: __m128i) -> __m128i {
  let mask_0f = _mm_set1_epi8(0x0F);
  let zero = _mm_setzero_si128();
  let hi_idx = _mm_and_si128(_mm_srli_epi16::<4>(chunk), mask_0f);
  let prod = match C::TABLE.form {
    TableForm::Rectangles => {
      let lo_tbl = load_chunk(&C::TABLE.lo);
      let hi_tbl = load_chunk(&C::TABLE.hi);
      let lo_idx = if C::TABLE.ascii_only {
        chunk
      } else {
        _mm_and_si128(chunk, mask_0f)
      };
      let lo_bits = _mm_shuffle_epi8(lo_tbl, lo_idx);
      let hi_bits = _mm_shuffle_epi8(hi_tbl, hi_idx);
      _mm_and_si128(lo_bits, hi_bits)
    }
    TableForm::Universal => {
      let lo_tbl = load_chunk(&C::TABLE.lo);
      let hi_tbl = load_chunk(&C::TABLE.hi);
      let bit_tbl = load_chunk(&UNIVERSAL_BIT_MASK);
      let sign_bit = _mm_set1_epi8(0x80u8 as i8);
      let col_bits = _mm_or_si128(
        _mm_shuffle_epi8(lo_tbl, chunk),
        _mm_shuffle_epi8(hi_tbl, _mm_xor_si128(chunk, sign_bit)),
      );
      let bit_mask = _mm_shuffle_epi8(bit_tbl, hi_idx);
      _mm_and_si128(col_bits, bit_mask)
    }
  };
  _mm_cmpeq_epi8(prod, zero)
}

/// 128-bit AVX2-tier (`x86-64-v3`) generic `skip_while_class`, entered for
/// 16..32-byte inputs at the AVX2 and AVX-512 tiers (HTTP token sizes).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
pub(crate) fn skip_while_class_v3<C: crate::ClassSpec>(input: &[u8]) -> usize {
  if C::TABLE.use_table(C::COST, TABLE_MIN_V3, TABLE_MIN_UNIVERSAL_V3) {
    let len = input.len();
    if len < CHUNK {
      return super::prefix_len_class::<C>(input);
    }
    if TABLE_PROBE_V3 != 0 {
      let Some(head) = input.get(..TABLE_PROBE_V3) else {
        return super::cold_prefix_len_with(input, super::prefix_len_class::<C>);
      };
      let first = super::prefix_len_class::<C>(head);
      if first != TABLE_PROBE_V3 {
        return first;
      }
    }
    if TABLE_PROBE_V3 != CHUNK {
      let Some(first) = input.first_chunk::<CHUNK>() else {
        return super::cold_prefix_len_with(input, super::prefix_len_class::<C>);
      };
      let bits = movemask(table_non_match_mask_v3::<C>(load_chunk(first)));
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
      let bits = movemask(table_non_match_mask_v3::<C>(load_chunk(last)));
      return if bits != 0 {
        (len - CHUNK) + bits.trailing_zeros() as usize
      } else {
        len
      };
    }

    let Some(rem) = input.get(CHUNK..) else {
      return super::cold_prefix_len_with(input, super::prefix_len_class::<C>);
    };
    let (chunks, tail) = rem.as_chunks::<CHUNK>();
    let base_addr = input.as_ptr().addr();
    for b in chunks {
      let bits = movemask(table_non_match_mask_v3::<C>(load_chunk(b)));
      if bits != 0 {
        return b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize;
      }
    }
    if !tail.is_empty() {
      let Some(last) = input.last_chunk::<CHUNK>() else {
        return super::cold_prefix_len_with(input, super::prefix_len_class::<C>);
      };
      let bits = movemask(table_non_match_mask_v3::<C>(load_chunk(last)));
      if bits != 0 {
        return (len - CHUNK) + bits.trailing_zeros() as usize;
      }
    }
    len
  } else {
    skip_ascii_class!(@while input, super::prefix_len_class::<C>, class_mask::<C>; C::COST <= 8)
  }
}

/// 128-bit AVX2-tier (`x86-64-v3`) generic `skip_until_class`, entered for
/// 16..32-byte inputs at the AVX2 and AVX-512 tiers.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
pub(crate) fn skip_until_class_v3<C: crate::ClassSpec>(input: &[u8]) -> Option<usize> {
  if C::TABLE.use_table(C::COST, TABLE_MIN_V3, TABLE_MIN_UNIVERSAL_V3) {
    let len = input.len();
    if len < CHUNK {
      return super::find_class::<C>(input);
    }
    if TABLE_PROBE_V3 != 0 {
      let Some(head) = input.get(..TABLE_PROBE_V3) else {
        return super::cold_find_with(input, super::find_class::<C>);
      };
      if let Some(hit) = super::find_class::<C>(head) {
        return Some(hit);
      }
    }
    if TABLE_PROBE_V3 != CHUNK {
      let Some(first) = input.first_chunk::<CHUNK>() else {
        return super::cold_find_with(input, super::find_class::<C>);
      };
      let bits = movemask(table_non_match_mask_v3::<C>(load_chunk(first)));
      if bits != 0xFFFF {
        return Some(((!bits) & 0xFFFF).trailing_zeros() as usize);
      }
    }
    if len == CHUNK {
      return None;
    }
    if len <= 2 * CHUNK {
      let Some(last) = input.last_chunk::<CHUNK>() else {
        return super::cold_find_with(input, super::find_class::<C>);
      };
      let bits = movemask(table_non_match_mask_v3::<C>(load_chunk(last)));
      return (bits != 0xFFFF)
        .then(|| (len - CHUNK) + ((!bits) & 0xFFFF).trailing_zeros() as usize);
    }

    let Some(rem) = input.get(CHUNK..) else {
      return super::cold_find_with(input, super::find_class::<C>);
    };
    let (chunks, tail) = rem.as_chunks::<CHUNK>();
    let base_addr = input.as_ptr().addr();
    for b in chunks {
      let bits = movemask(table_non_match_mask_v3::<C>(load_chunk(b)));
      if bits != 0xFFFF {
        return Some(
          b.as_ptr().addr().wrapping_sub(base_addr) + ((!bits) & 0xFFFF).trailing_zeros() as usize,
        );
      }
    }
    if !tail.is_empty() {
      let Some(last) = input.last_chunk::<CHUNK>() else {
        return super::cold_find_with(input, super::find_class::<C>);
      };
      let bits = movemask(table_non_match_mask_v3::<C>(load_chunk(last)));
      if bits != 0xFFFF {
        return Some((len - CHUNK) + ((!bits) & 0xFFFF).trailing_zeros() as usize);
      }
    }
    None
  } else {
    skip_ascii_class!(@until input, super::find_class::<C>, class_mask::<C>; C::COST <= 8)
  }
}

skip_ascii_class!(skip_binary, prefix_len_binary, binary_mask, "sse2");
skip_ascii_class!(
  skip_octal_digits,
  prefix_len_octal_digits,
  octal_digit_mask,
  "sse2"
);
skip_ascii_class!(skip_digits, prefix_len_digits, digit_mask, "sse2");
skip_ascii_class!(
  skip_hex_digits,
  prefix_len_hex_digits,
  hex_digit_mask,
  "sse2"
);
skip_ascii_class!(
  skip_whitespace,
  prefix_len_whitespace,
  whitespace_mask,
  "sse2"
);
skip_ascii_class!(skip_alpha, prefix_len_alpha, alpha_mask, "sse2");
skip_ascii_class!(
  skip_alphanumeric,
  prefix_len_alphanumeric,
  alphanumeric_mask,
  "sse2"
);
skip_ascii_class!(
  skip_ident_start,
  prefix_len_ident_start,
  ident_start_mask,
  "sse2"
);
skip_ascii_class!(skip_ident, prefix_len_ident, ident_mask, "sse2");
skip_ascii_class!(skip_lower, prefix_len_lower, lower_mask, "sse2");
skip_ascii_class!(skip_upper, prefix_len_upper, upper_mask, "sse2");
skip_ascii_class!(skip_ascii, prefix_len_ascii);
skip_ascii_class!(skip_non_ascii, prefix_len_non_ascii, non_ascii_mask, "sse2");
skip_ascii_class!(
  skip_ascii_graphic,
  prefix_len_ascii_graphic,
  ascii_graphic_mask,
  "sse2"
);
skip_ascii_class!(
  skip_ascii_control,
  prefix_len_ascii_control,
  ascii_control_mask,
  "sse2"
);

// ── count_matches / find_last ────────────────────────────────────────────────

#[inline]
#[target_feature(enable = "sse2")]
pub(crate) fn count_matches<Nd>(input: &[u8], needles: Nd) -> usize
where
  Nd: Needles,
{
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
    let m0 = movemask(eq_any_mask_sse2(set, load_chunk(b0))) & 0xFFFF;
    let m1 = movemask(eq_any_mask_sse2(set, load_chunk(b1))) & 0xFFFF;
    let m2 = movemask(eq_any_mask_sse2(set, load_chunk(b2))) & 0xFFFF;
    let m3 = movemask(eq_any_mask_sse2(set, load_chunk(b3))) & 0xFFFF;
    count += (m0.count_ones() + m1.count_ones() + m2.count_ones() + m3.count_ones()) as usize;
    cur += 4 * CHUNK;
  }

  for b in rest {
    let bits = movemask(eq_any_mask_sse2(set, load_chunk(b))) & 0xFFFF;
    count += bits.count_ones() as usize;
    cur += CHUNK;
  }

  if cur < len {
    let overlap_start = len - CHUNK;
    let Some(last) = input.last_chunk::<CHUNK>() else {
      return super::cold_count_matches(input, &needles);
    };
    let bits = movemask(eq_any_mask_sse2(set, load_chunk(last)));
    let already = cur - overlap_start;
    let scan_mask = ((!0u32) << already) & 0xFFFF;
    count += (bits & scan_mask).count_ones() as usize;
  }

  count
}

#[inline]
#[target_feature(enable = "sse2")]
pub(crate) fn find_last<Nd>(input: &[u8], needles: Nd) -> Option<usize>
where
  Nd: Needles,
{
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
    let m0 = eq_any_mask_sse2(set, load_chunk(b0));
    let m1 = eq_any_mask_sse2(set, load_chunk(b1));
    let m2 = eq_any_mask_sse2(set, load_chunk(b2));
    let m3 = eq_any_mask_sse2(set, load_chunk(b3));
    if movemask(_mm_or_si128(_mm_or_si128(m0, m1), _mm_or_si128(m2, m3))) != 0 {
      let k3 = movemask(m3) & 0xFFFF;
      if k3 != 0 {
        last = Some(cur + 3 * CHUNK + (31 - k3.leading_zeros()) as usize);
      } else {
        let k2 = movemask(m2) & 0xFFFF;
        if k2 != 0 {
          last = Some(cur + 2 * CHUNK + (31 - k2.leading_zeros()) as usize);
        } else {
          let k1 = movemask(m1) & 0xFFFF;
          if k1 != 0 {
            last = Some(cur + CHUNK + (31 - k1.leading_zeros()) as usize);
          } else {
            let k0 = movemask(m0) & 0xFFFF;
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
    let bits = movemask(eq_any_mask_sse2(set, load_chunk(b))) & 0xFFFF;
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
    let bits = movemask(eq_any_mask_sse2(set, load_chunk(last_chunk)));
    let already = cur - overlap_start;
    let scan_mask = ((!0u32) << already) & 0xFFFF;
    let hit_bits = bits & scan_mask;
    if hit_bits != 0 {
      last = Some(overlap_start + (31 - hit_bits.leading_zeros()) as usize);
    }
  }

  last
}

// ── generic skip_until / skip_while ─────────────────────────────────────────

#[inline]
#[target_feature(enable = "sse2")]
pub(crate) fn skip_until<Nd>(input: &[u8], needles: Nd) -> Option<usize>
where
  Nd: Needles,
{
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
    let bits = movemask(eq_any_mask_sse2(set, load_chunk(first)));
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
    let bits = movemask(eq_any_mask_sse2(set, load_chunk(last)));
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
      let bits = movemask(eq_any_mask_sse2(set, load_chunk(b)));
      if bits != 0 {
        return Some(b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize);
      }
    }
    if !tail.is_empty() {
      let Some(last) = input.last_chunk::<CHUNK>() else {
        return super::cold_tail_find(input, &needles);
      };
      let bits = movemask(eq_any_mask_sse2(set, load_chunk(last)));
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
    let bits = movemask(eq_any_mask_sse2(set, load_chunk(second)));
    if bits != 0 {
      return Some(second.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize);
    }

    let (quads, rest) = after_second.as_chunks::<4>();
    for quad @ [b0, b1, b2, b3] in quads {
      let combined = _mm_or_si128(
        _mm_or_si128(
          eq_any_mask_sse2(set, load_chunk(b0)),
          eq_any_mask_sse2(set, load_chunk(b1)),
        ),
        _mm_or_si128(
          eq_any_mask_sse2(set, load_chunk(b2)),
          eq_any_mask_sse2(set, load_chunk(b3)),
        ),
      );
      if movemask(combined) != 0 {
        for b in quad {
          let bits = movemask(eq_any_mask_sse2(set, load_chunk(b)));
          if bits != 0 {
            return Some(
              b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize,
            );
          }
        }
      }
    }

    for b in rest {
      let bits = movemask(eq_any_mask_sse2(set, load_chunk(b)));
      if bits != 0 {
        return Some(b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize);
      }
    }
  }

  if !tail.is_empty() {
    let Some(last) = input.last_chunk::<CHUNK>() else {
      return super::cold_tail_find(input, &needles);
    };
    let bits = movemask(eq_any_mask_sse2(set, load_chunk(last)));
    if bits != 0 {
      return Some((len - CHUNK) + bits.trailing_zeros() as usize);
    }
  }
  None
}

#[inline]
#[target_feature(enable = "sse2")]
pub(crate) fn skip_while<const HEAD_PROBED: bool, Nd>(input: &[u8], needles: Nd) -> usize
where
  Nd: Needles,
{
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
      let bits = movemask(eq_any_mask_sse2(set, load_chunk(last)));
      return if bits != 0xFFFF {
        (len - CHUNK) + ((!bits) & 0xFFFF).trailing_zeros() as usize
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
      let bits = movemask(eq_any_mask_sse2(set, load_chunk(last)));
      return if bits != 0xFFFF {
        (len - CHUNK) + ((!bits) & 0xFFFF).trailing_zeros() as usize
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
    let bits = movemask(eq_any_mask_sse2(set, load_chunk(first)));
    if bits != 0xFFFF {
      return base_off + ((!bits) & 0xFFFF).trailing_zeros() as usize;
    }
    if scan_len == CHUNK {
      return len;
    }
    if scan_len <= 2 * CHUNK {
      let Some(last) = scan.last_chunk::<CHUNK>() else {
        return super::cold_prefix_len(input, &needles);
      };
      let bits = movemask(eq_any_mask_sse2(set, load_chunk(last)));
      return if bits != 0xFFFF {
        (len - CHUNK) + ((!bits) & 0xFFFF).trailing_zeros() as usize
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
      let bits = movemask(eq_any_mask_sse2(set, load_chunk(b)));
      if bits != 0xFFFF {
        return b.as_ptr().addr().wrapping_sub(base_addr)
          + ((!bits) & 0xFFFF).trailing_zeros() as usize;
      }
    }
    if !tail.is_empty() {
      let Some(last) = input.last_chunk::<CHUNK>() else {
        return super::cold_prefix_len(input, &needles);
      };
      let bits = movemask(eq_any_mask_sse2(set, load_chunk(last)));
      if bits != 0xFFFF {
        return (len - CHUNK) + ((!bits) & 0xFFFF).trailing_zeros() as usize;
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
    let bits = movemask(eq_any_mask_sse2(set, load_chunk(second)));
    if bits != 0xFFFF {
      return second.as_ptr().addr().wrapping_sub(base_addr)
        + ((!bits) & 0xFFFF).trailing_zeros() as usize;
    }

    let (quads, rest) = after_second.as_chunks::<4>();
    for quad @ [b0, b1, b2, b3] in quads {
      let combined = _mm_and_si128(
        _mm_and_si128(
          eq_any_mask_sse2(set, load_chunk(b0)),
          eq_any_mask_sse2(set, load_chunk(b1)),
        ),
        _mm_and_si128(
          eq_any_mask_sse2(set, load_chunk(b2)),
          eq_any_mask_sse2(set, load_chunk(b3)),
        ),
      );
      if movemask(combined) != 0xFFFF {
        for b in quad {
          let bits = movemask(eq_any_mask_sse2(set, load_chunk(b)));
          if bits != 0xFFFF {
            return b.as_ptr().addr().wrapping_sub(base_addr)
              + ((!bits) & 0xFFFF).trailing_zeros() as usize;
          }
        }
      }
    }

    for b in rest {
      let bits = movemask(eq_any_mask_sse2(set, load_chunk(b)));
      if bits != 0xFFFF {
        return b.as_ptr().addr().wrapping_sub(base_addr)
          + ((!bits) & 0xFFFF).trailing_zeros() as usize;
      }
    }
  }

  if !tail.is_empty() {
    let Some(last) = input.last_chunk::<CHUNK>() else {
      return super::cold_prefix_len(input, &needles);
    };
    let bits = movemask(eq_any_mask_sse2(set, load_chunk(last)));
    if bits != 0xFFFF {
      return (len - CHUNK) + ((!bits) & 0xFFFF).trailing_zeros() as usize;
    }
  }
  len
}

/// Finds the lowest index `i` with `i + 1 < input.len()` such that
/// `input[i] == first && input[i + 1] == second`.
#[inline]
#[target_feature(enable = "sse2")]
pub(crate) fn skip_until_pair(input: &[u8], first: u8, second: u8) -> Option<usize> {
  let len = input.len();
  if len <= CHUNK {
    return super::scalar_skip_until_pair(input, first, second);
  }
  let n = len - 1;
  let (Some(a), Some(b)) = (input.get(..n), input.get(1..)) else {
    return super::cold_find_pair(input, first, second);
  };
  let s0 = _mm_set1_epi8(first as i8);
  let s1 = _mm_set1_epi8(second as i8);

  let (Some(a_first), Some(b_first)) = (a.first_chunk::<CHUNK>(), b.first_chunk::<CHUNK>()) else {
    return super::cold_find_pair(input, first, second);
  };
  let bits = movemask(_mm_and_si128(
    _mm_cmpeq_epi8(load_chunk(a_first), s0),
    _mm_cmpeq_epi8(load_chunk(b_first), s1),
  ));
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
    let bits = movemask(_mm_and_si128(
      _mm_cmpeq_epi8(load_chunk(a_last), s0),
      _mm_cmpeq_epi8(load_chunk(b_last), s1),
    ));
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
  let (a_pairs, a_rem) = a_chunks.as_chunks::<2>();
  let (b_pairs, b_rem) = b_chunks.as_chunks::<2>();
  for ([a0, a1], [b0, b1]) in a_pairs.iter().zip(b_pairs.iter()) {
    let m0 = _mm_and_si128(
      _mm_cmpeq_epi8(load_chunk(a0), s0),
      _mm_cmpeq_epi8(load_chunk(b0), s1),
    );
    let m1 = _mm_and_si128(
      _mm_cmpeq_epi8(load_chunk(a1), s0),
      _mm_cmpeq_epi8(load_chunk(b1), s1),
    );
    if movemask(_mm_or_si128(m0, m1)) != 0 {
      let k0 = movemask(m0);
      if k0 != 0 {
        return Some(a0.as_ptr().addr().wrapping_sub(base_addr) + k0.trailing_zeros() as usize);
      }
      let k1 = movemask(m1);
      return Some(a1.as_ptr().addr().wrapping_sub(base_addr) + k1.trailing_zeros() as usize);
    }
  }

  for (ac, bc) in a_rem.iter().zip(b_rem.iter()) {
    let bits = movemask(_mm_and_si128(
      _mm_cmpeq_epi8(load_chunk(ac), s0),
      _mm_cmpeq_epi8(load_chunk(bc), s1),
    ));
    if bits != 0 {
      return Some(ac.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize);
    }
  }

  if !a_tail.is_empty() {
    let (Some(a_last), Some(b_last)) = (a.last_chunk::<CHUNK>(), b.last_chunk::<CHUNK>()) else {
      return super::cold_find_pair(input, first, second);
    };
    let bits = movemask(_mm_and_si128(
      _mm_cmpeq_epi8(load_chunk(a_last), s0),
      _mm_cmpeq_epi8(load_chunk(b_last), s1),
    ));
    if bits != 0 {
      return Some((n - CHUNK) + bits.trailing_zeros() as usize);
    }
  }
  None
}
