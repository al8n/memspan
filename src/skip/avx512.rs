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

/// Scalar probe width before the needle vector loop (`skip_until`, `skip_while`).
const NEEDLE_PROBE: usize = super::needle_probe(CHUNK, CHUNK);

const _: () = assert!(NEEDLE_PROBE <= CHUNK);
const _: () = assert!(
  super::NEEDLE_PROBE_OVERRIDE.is_some() || NEEDLE_PROBE == CHUNK,
  "AVX-512 NEEDLE_PROBE starts at CHUNK until Run 2 measures it."
);

/// Minimum class cost (`bytes + 2 * ranges`) to select the nibble-table path
/// for [`TableForm::Rectangles`].
const TABLE_MIN: usize = super::table_min(5);
/// Minimum class cost to select the nibble-table path for [`TableForm::Universal`].
const TABLE_MIN_UNIVERSAL: usize = super::table_min(7);
/// Scalar probe width before the nibble-table vector loop (starts at `CLASS_PROBE`).
const TABLE_PROBE: usize = super::table_probe(CHUNK, CHUNK);

const _: () = assert!(TABLE_PROBE <= CHUNK);
const _: () = assert!(
  super::TABLE_MIN_OVERRIDE.is_some() || (TABLE_MIN == 5 && TABLE_MIN_UNIVERSAL == 7),
  "AVX-512 table cost bars start at (5, 7) until Run 3 measures them."
);
const _: () = assert!(
  super::TABLE_PROBE_OVERRIDE.is_some() || TABLE_PROBE == CHUNK,
  "AVX-512 TABLE_PROBE starts at CHUNK until Run 3 measures it."
);

/// Bytes classified scalar before the vector loop, defaulting to one chunk.
///
/// See [`crate::skip::class_probe`]. The NEON kernels ship a probe narrower
/// than their chunk because a measured sweep on aarch64 showed the wider one
/// costing a three-term predicate 1.9x a plain scalar loop; this backend keeps
/// its chunk-width probe because nobody has timed the alternative on hardware
/// that runs it. `.github/workflows/probe-sweep.yml` produces those numbers.
const CLASS_PROBE: usize = super::class_probe(CHUNK, CHUNK);

// The safety bound holds in every build, sweep legs included: the kernels slice
// `&input[..CLASS_PROBE]` behind a `len >= CHUNK` guard. The second assertion
// pins the *abstention* -- this backend has never been measured, so it probes a
// whole chunk, and it is written `CHUNK` rather than `64` so that adopting a
// narrower probe here is an edit a reviewer sees rather than one integer
// becoming another. A sweep leg deliberately changes the width; see
// `super::CLASS_PROBE_OVERRIDE`.
const _: () = assert!(CLASS_PROBE > 0 && CLASS_PROBE <= CHUNK);

const _: () = assert!(
  super::CLASS_PROBE_OVERRIDE != 0 || CLASS_PROBE == CHUNK,
  "AVX-512 probes a whole chunk because no runner has ever timed the \
   alternative. Narrowing it means claiming a measurement this crate does not \
   have, so it fails here until this line says otherwise -- run \
   `.github/workflows/probe-sweep.yml` on hardware with the feature first."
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
fn load_chunk(bytes: &[u8; CHUNK]) -> __m512i {
  // SAFETY: `bytes` is `CHUNK` readable bytes, exactly the width `_mm512_loadu_si512`
  // reads, and the load needs no alignment.
  unsafe { _mm512_loadu_si512(bytes.as_ptr().cast()) }
}

macro_rules! skip_ascii_class {
  (skip_ascii, $prefix_len:ident) => {
    #[inline]
    #[target_feature(enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr")]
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

      let (mut cur, rem) = if PROBE == CHUNK {
        let Some(r) = input.get(CHUNK..) else {
          return super::cold_prefix_len_with(input, super::$prefix_len);
        };
        (CHUNK, r)
      } else {
        (0usize, input)
      };

      let (chunks, _) = rem.as_chunks::<CHUNK>();
      if let Some((first_chunk, tail_chunks)) = chunks.split_first() {
        let bits = _mm512_movepi8_mask(load_chunk(first_chunk));
        if bits != 0 {
          return cur + bits.trailing_zeros() as usize;
        }
        cur += CHUNK;

        let (quads, rest) = tail_chunks.as_chunks::<4>();
        for [b0, b1, b2, b3] in quads {
          let c0 = load_chunk(b0);
          let c1 = load_chunk(b1);
          let c2 = load_chunk(b2);
          let c3 = load_chunk(b3);
          if _mm512_movepi8_mask(_mm512_or_si512(_mm512_or_si512(c0, c1), _mm512_or_si512(c2, c3)))
            != 0
          {
            let k0 = _mm512_movepi8_mask(c0);
            if k0 != 0 {
              return cur + k0.trailing_zeros() as usize;
            }
            let k1 = _mm512_movepi8_mask(c1);
            if k1 != 0 {
              return cur + CHUNK + k1.trailing_zeros() as usize;
            }
            let k2 = _mm512_movepi8_mask(c2);
            if k2 != 0 {
              return cur + 2 * CHUNK + k2.trailing_zeros() as usize;
            }
            let k3 = _mm512_movepi8_mask(c3);
            return cur + 3 * CHUNK + k3.trailing_zeros() as usize;
          }
          cur += 4 * CHUNK;
        }

        for b in rest {
          let bits = _mm512_movepi8_mask(load_chunk(b));
          if bits != 0 {
            return cur + bits.trailing_zeros() as usize;
          }
          cur += CHUNK;
        }
      }

      if cur == len {
        return len;
      }

      let overlap_start = len - CHUNK;
      let Some(last) = input.last_chunk::<CHUNK>() else {
        return super::cold_prefix_len_with(input, super::$prefix_len);
      };
      let bits = _mm512_movepi8_mask(load_chunk(last));
      let already = cur - overlap_start;
      let non_ascii = bits & ((!0u64) << already);
      if non_ascii != 0 {
        overlap_start + non_ascii.trailing_zeros() as usize
      } else {
        len
      }
    }
  };
  ($name:ident, $prefix_len:ident, $mask:ident) => {
    #[inline]
    #[target_feature(enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr")]
    pub(super) fn $name(input: &[u8]) -> usize {
      skip_ascii_class!(@while input, super::$prefix_len, $mask)
    }
  };
  (generic_while $name:ident) => {
    #[inline]
    #[target_feature(enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr")]
    pub(super) fn $name<C: crate::ClassSpec>(input: &[u8]) -> usize {
      if C::TABLE.use_table(C::COST, TABLE_MIN, TABLE_MIN_UNIVERSAL) {
        let len = input.len();
        if len < CHUNK {
          return super::prefix_len_class::<C>(input);
        }
        if TABLE_PROBE > 0 {
          let Some(head) = input.get(..TABLE_PROBE) else {
            return super::cold_prefix_len_with(input, super::prefix_len_class::<C>);
          };
          let first = super::prefix_len_class::<C>(head);
          if first != TABLE_PROBE {
            return first;
          }
        }

        let (mut cur, rem) = if TABLE_PROBE == CHUNK {
          let Some(r) = input.get(CHUNK..) else {
            return super::cold_prefix_len_with(input, super::prefix_len_class::<C>);
          };
          (CHUNK, r)
        } else {
          (0usize, input)
        };

        let (chunks, _) = rem.as_chunks::<CHUNK>();
        if let Some((first_chunk, tail_chunks)) = chunks.split_first() {
          let bits = table_match_mask::<C>(load_chunk(first_chunk));
          if bits != !0u64 {
            return cur + (!bits).trailing_zeros() as usize;
          }
          cur += CHUNK;

          let (quads, rest) = tail_chunks.as_chunks::<4>();
          for [b0, b1, b2, b3] in quads {
            let m0 = table_match_mask::<C>(load_chunk(b0));
            let m1 = table_match_mask::<C>(load_chunk(b1));
            let m2 = table_match_mask::<C>(load_chunk(b2));
            let m3 = table_match_mask::<C>(load_chunk(b3));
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
            let bits = table_match_mask::<C>(load_chunk(b));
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
          return super::cold_prefix_len_with(input, super::prefix_len_class::<C>);
        };
        let bits = table_match_mask::<C>(load_chunk(last));
        let already = cur - overlap_start;
        let non_match = (!bits) & ((!0u64) << already);
        if non_match != 0 {
          overlap_start + non_match.trailing_zeros() as usize
        } else {
          len
        }
      } else {
        skip_ascii_class!(@while input, super::prefix_len_class::<C>, class_mask::<C>)
      }
    }
  };
  (generic_until $name:ident) => {
    #[inline]
    #[target_feature(enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr")]
    pub(super) fn $name<C: crate::ClassSpec>(input: &[u8]) -> Option<usize> {
      if C::TABLE.use_table(C::COST, TABLE_MIN, TABLE_MIN_UNIVERSAL) {
        let len = input.len();
        if len < CHUNK {
          return super::find_class::<C>(input);
        }
        if TABLE_PROBE > 0 {
          let Some(head) = input.get(..TABLE_PROBE) else {
            return super::cold_find_with(input, super::find_class::<C>);
          };
          if let Some(hit) = super::find_class::<C>(head) {
            return Some(hit);
          }
        }

        let (mut cur, rem) = if TABLE_PROBE == CHUNK {
          let Some(r) = input.get(CHUNK..) else {
            return super::cold_find_with(input, super::find_class::<C>);
          };
          (CHUNK, r)
        } else {
          (0usize, input)
        };

        let (chunks, _) = rem.as_chunks::<CHUNK>();
        if let Some((first_chunk, tail_chunks)) = chunks.split_first() {
          let bits = table_match_mask::<C>(load_chunk(first_chunk));
          if bits != 0 {
            return Some(cur + bits.trailing_zeros() as usize);
          }
          cur += CHUNK;

          let (quads, rest) = tail_chunks.as_chunks::<4>();
          for [b0, b1, b2, b3] in quads {
            let m0 = table_match_mask::<C>(load_chunk(b0));
            let m1 = table_match_mask::<C>(load_chunk(b1));
            let m2 = table_match_mask::<C>(load_chunk(b2));
            let m3 = table_match_mask::<C>(load_chunk(b3));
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
            let bits = table_match_mask::<C>(load_chunk(b));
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
          return super::cold_find_with(input, super::find_class::<C>);
        };
        let bits = table_match_mask::<C>(load_chunk(last));
        let already = cur - overlap_start;
        let hit = bits & ((!0u64) << already);
        if hit != 0 {
          Some(overlap_start + hit.trailing_zeros() as usize)
        } else {
          None
        }
      } else {
        skip_ascii_class!(@until input, super::find_class::<C>, class_mask::<C>)
      }
    }
  };
  (@while $input:ident, $prefix_len:expr, $mask:expr) => {{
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

    let (chunks, _) = rem.as_chunks::<CHUNK>();
    if let Some((first_chunk, tail_chunks)) = chunks.split_first() {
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
  (@until $input:ident, $find:expr, $mask:expr) => {{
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

    let (chunks, _) = rem.as_chunks::<CHUNK>();
    if let Some((first_chunk, tail_chunks)) = chunks.split_first() {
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
fn table_match_mask<C: crate::ClassSpec>(chunk: __m512i) -> u64 {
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
fn class_mask<C: crate::ClassSpec>(chunk: __m512i) -> u64 {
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
pub(super) fn count_matches<Nd>(input: &[u8], needles: Nd) -> usize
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
pub(super) fn find_last<Nd>(input: &[u8], needles: Nd) -> Option<usize>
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
pub(super) fn skip_until<Nd>(input: &[u8], needles: Nd) -> Option<usize>
where
  Nd: Needles,
{
  // Made once: this kernel runs with the tier, so the proof is free.
  let avx512 = Avx512::new();
  let len = input.len();
  if len < CHUNK {
    return needles.tail_find(input);
  }
  if NEEDLE_PROBE > 0 {
    let Some(head) = input.get(..NEEDLE_PROBE) else {
      return super::cold_tail_find(input, &needles);
    };
    if let Some(hit) = crate::needles::probe_find(&needles, head) {
      return Some(hit);
    }
  }

  let (mut cur, rem) = if NEEDLE_PROBE == CHUNK {
    let Some(r) = input.get(CHUNK..) else {
      return super::cold_tail_find(input, &needles);
    };
    (CHUNK, r)
  } else {
    (0usize, input)
  };

  // The needle set, read once for every chunk this call scans.
  let set = NeedleSet::of(&needles);
  let (chunks, _) = rem.as_chunks::<CHUNK>();
  if let Some((first_chunk, tail_chunks)) = chunks.split_first() {
    let bits = eq_any_mask_avx512(avx512, set, load_chunk(first_chunk));
    if bits != 0 {
      return Some(cur + bits.trailing_zeros() as usize);
    }
    cur += CHUNK;

    let (quads, rest) = tail_chunks.as_chunks::<4>();
    for [b0, b1, b2, b3] in quads {
      let m0 = eq_any_mask_avx512(avx512, set, load_chunk(b0));
      let m1 = eq_any_mask_avx512(avx512, set, load_chunk(b1));
      let m2 = eq_any_mask_avx512(avx512, set, load_chunk(b2));
      let m3 = eq_any_mask_avx512(avx512, set, load_chunk(b3));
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
      let bits = eq_any_mask_avx512(avx512, set, load_chunk(b));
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
    return super::cold_tail_find(input, &needles);
  };
  let bits = eq_any_mask_avx512(avx512, set, load_chunk(last));
  let already = cur - overlap_start;
  let scan_mask = (!0u64) << already;
  let hit_bits = bits & scan_mask;
  if hit_bits != 0 {
    Some(overlap_start + hit_bits.trailing_zeros() as usize)
  } else {
    None
  }
}

#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
pub(super) fn skip_while<Nd>(input: &[u8], needles: Nd) -> usize
where
  Nd: Needles,
{
  // Made once: this kernel runs with the tier, so the proof is free.
  let avx512 = Avx512::new();
  let len = input.len();
  if len < CHUNK {
    return needles.prefix_len(input);
  }
  if NEEDLE_PROBE > 0 {
    let Some(head) = input.get(..NEEDLE_PROBE) else {
      return super::cold_prefix_len(input, &needles);
    };
    let first = needles.prefix_len(head);
    if first != NEEDLE_PROBE {
      return first;
    }
  }

  let (mut cur, rem) = if NEEDLE_PROBE == CHUNK {
    let Some(r) = input.get(CHUNK..) else {
      return super::cold_prefix_len(input, &needles);
    };
    (CHUNK, r)
  } else {
    (0usize, input)
  };

  // The needle set, read once for every chunk this call scans.
  let set = NeedleSet::of(&needles);
  let (chunks, _) = rem.as_chunks::<CHUNK>();
  if let Some((first_chunk, tail_chunks)) = chunks.split_first() {
    let bits = eq_any_mask_avx512(avx512, set, load_chunk(first_chunk));
    if bits != !0u64 {
      return cur + (!bits).trailing_zeros() as usize;
    }
    cur += CHUNK;

    let (quads, rest) = tail_chunks.as_chunks::<4>();
    for [b0, b1, b2, b3] in quads {
      let m0 = eq_any_mask_avx512(avx512, set, load_chunk(b0));
      let m1 = eq_any_mask_avx512(avx512, set, load_chunk(b1));
      let m2 = eq_any_mask_avx512(avx512, set, load_chunk(b2));
      let m3 = eq_any_mask_avx512(avx512, set, load_chunk(b3));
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
      let bits = eq_any_mask_avx512(avx512, set, load_chunk(b));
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
    return super::cold_prefix_len(input, &needles);
  };
  let bits = eq_any_mask_avx512(avx512, set, load_chunk(last));
  let already = cur - overlap_start;
  let scan_mask = (!0u64) << already;
  let non_match = (!bits) & scan_mask;
  if non_match != 0 {
    overlap_start + non_match.trailing_zeros() as usize
  } else {
    len
  }
}
