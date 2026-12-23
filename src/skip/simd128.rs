//! WebAssembly SIMD128 (128-bit) implementations of `skip_until`, `skip_while`,
//! and the specialized ASCII-class scanners.
//!
//! WASM SIMD128 is structurally similar to SSE2: 16-byte chunks, per-lane
//! 0xFF/0x00 match masks, and `i8x16_bitmask` for position extraction (returns
//! a u32 with one bit per lane, matching `_mm_movemask_epi8`). WASM SIMD
//! intrinsics are **safe**; only `load_chunk` holds an `unsafe` block, over a
//! bounds-proved `&[u8; CHUNK]`.
//!
//! The range check uses `i8x16_sub` (wrapping) + `u8x16_lt` (unsigned <),
//! matching NEON's 2-op cost.

use core::arch::wasm32::*;

use crate::Needles;
use crate::class::table::{ClassTable, TableForm, UNIVERSAL_BIT_MASK};
use crate::needles::NeedleSet;
use crate::needles::arch::wasm32::eq_any_mask_simd128;

// The kernels below are forced inline only without debug assertions. A debug
// build gives each inlined copy its own stack space, tens of KiB for one call
// in the caller's frame, so there they stay functions of their own.

const CHUNK: usize = 16;

/// Scalar probe width before the needle vector loop (`skip_until`, `skip_while`).
/// Kept at `CHUNK` because no workflow benchmarks wasm SIMD128.
const NEEDLE_PROBE: usize = super::needle_probe(CHUNK, CHUNK);

const _: () = assert!(CHUNK.checked_sub(NEEDLE_PROBE).is_some());
const _: () = assert!(
  super::NEEDLE_PROBE_OVERRIDE.is_some() || NEEDLE_PROBE == CHUNK,
  "wasm simd128 keeps NEEDLE_PROBE == CHUNK (no wasm timing workflow)."
);

/// Minimum class cost (`bytes + 2 * ranges`) to select the nibble-table path
/// for [`TableForm::Rectangles`]. Kept at `(5, 7)` (unmeasured on wasm).
const TABLE_MIN: usize = super::table_min(5);
/// Minimum class cost to select the nibble-table path for [`TableForm::Universal`].
const TABLE_MIN_UNIVERSAL: usize = super::table_min(7);
/// Scalar probe width before the nibble-table vector loop. Kept at `CHUNK`
/// (unmeasured on wasm).
const TABLE_PROBE: usize = super::table_probe(CHUNK, CHUNK);

const _: () = assert!(CHUNK.checked_sub(TABLE_PROBE).is_some());
const _: () = assert!(
  super::TABLE_MIN_OVERRIDE.is_some() || (TABLE_MIN == 5 && TABLE_MIN_UNIVERSAL == 7),
  "wasm simd128 keeps table cost bars at (5, 7) (no wasm timing workflow)."
);
const _: () = assert!(
  super::TABLE_PROBE_OVERRIDE.is_some() || TABLE_PROBE == CHUNK,
  "wasm simd128 keeps TABLE_PROBE == CHUNK (no wasm timing workflow)."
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
// pins the *abstention* -- no workflow times wasm, so this backend probes a
// whole chunk, and it is written `CHUNK` rather than `16` so that adopting a
// narrower probe here is an edit a reviewer sees rather than one integer
// becoming another. A sweep leg deliberately changes the width; see
// `super::CLASS_PROBE_OVERRIDE`.
const _: () = assert!(CLASS_PROBE > 0 && CLASS_PROBE <= CHUNK);

const _: () = assert!(
  super::CLASS_PROBE_OVERRIDE != 0 || CLASS_PROBE == CHUNK,
  "wasm simd128 probes a whole chunk because no workflow times wasm. \
   Narrowing it means claiming a measurement this crate does not have, so it \
   fails here until this line says otherwise -- time it under wasmtime first, \
   the way `test-wasm-simd128` in `.github/workflows/ci.yml` runs the tests."
);

/// Tests whether each byte of `chunk` lies in `[lo, hi]` (2 ops, like NEON).
///
/// The full-range case `lo = 0x00, hi = 0xFF` is special-cased: the bound
/// would wrap to 0 and `u8x16_lt(x, 0)` would always be false.
#[inline(always)]
pub(crate) fn range_mask(chunk: v128, lo: u8, hi: u8) -> v128 {
  let width = hi.wrapping_sub(lo);
  if width == 0xFF {
    return u8x16_splat(0xFF);
  }
  let x = i8x16_sub(chunk, i8x16_splat(lo as i8));
  u8x16_lt(x, u8x16_splat(width.wrapping_add(1)))
}

// ── per-class mask functions ─────────────────────────────────────────────────

#[inline(always)]
fn binary_mask(c: v128) -> v128 {
  range_mask(c, b'0', b'1')
}

#[inline(always)]
fn octal_digit_mask(c: v128) -> v128 {
  range_mask(c, b'0', b'7')
}

#[inline(always)]
fn digit_mask(c: v128) -> v128 {
  range_mask(c, b'0', b'9')
}

#[inline(always)]
fn hex_digit_mask(c: v128) -> v128 {
  let digit = digit_mask(c);
  let lower = v128_or(c, u8x16_splat(0x20));
  let alpha = range_mask(lower, b'a', b'f');
  v128_or(digit, alpha)
}

#[inline(always)]
fn whitespace_mask(c: v128) -> v128 {
  let sp = i8x16_eq(c, i8x16_splat(b' ' as i8));
  let tab = i8x16_eq(c, i8x16_splat(b'\t' as i8));
  let nl = i8x16_eq(c, i8x16_splat(b'\n' as i8));
  let cr = i8x16_eq(c, i8x16_splat(b'\r' as i8));
  v128_or(v128_or(sp, tab), v128_or(nl, cr))
}

#[inline(always)]
fn alpha_mask(c: v128) -> v128 {
  let lower = v128_or(c, u8x16_splat(0x20));
  range_mask(lower, b'a', b'z')
}

#[inline(always)]
fn alphanumeric_mask(c: v128) -> v128 {
  v128_or(alpha_mask(c), digit_mask(c))
}

#[inline(always)]
fn ident_start_mask(c: v128) -> v128 {
  v128_or(alpha_mask(c), i8x16_eq(c, i8x16_splat(b'_' as i8)))
}

#[inline(always)]
fn ident_mask(c: v128) -> v128 {
  v128_or(alphanumeric_mask(c), i8x16_eq(c, i8x16_splat(b'_' as i8)))
}

#[inline(always)]
fn lower_mask(c: v128) -> v128 {
  range_mask(c, b'a', b'z')
}

#[inline(always)]
fn upper_mask(c: v128) -> v128 {
  range_mask(c, b'A', b'Z')
}

/// Every non-ASCII byte already has bit 7 set (`0x80..=0xFF`), and `bitmask`
/// (`i8x16_bitmask`) reads only bit 7 of each lane.
#[inline(always)]
fn non_ascii_mask(c: v128) -> v128 {
  c
}

#[inline(always)]
fn ascii_graphic_mask(c: v128) -> v128 {
  range_mask(c, 0x21, 0x7E)
}

#[inline(always)]
fn ascii_control_mask(c: v128) -> v128 {
  let ctrl = range_mask(c, 0x00, 0x1F);
  let del = i8x16_eq(c, i8x16_splat(0x7F_u8 as i8));
  v128_or(ctrl, del)
}

/// Extracts a 16-bit bitmask (1 bit per lane) from a 0xFF/0x00 mask vector.
#[inline(always)]
fn bitmask(m: v128) -> u32 {
  i8x16_bitmask(m) as u32
}

/// Loads a bounds-proved `CHUNK`-byte array with an unaligned SIMD128 load.
#[inline(always)]
pub(crate) fn load_chunk(bytes: &[u8; CHUNK]) -> v128 {
  // SAFETY: `bytes` is `CHUNK` readable bytes, exactly the width `v128_load`
  // reads, and the load needs no alignment.
  unsafe { v128_load(bytes.as_ptr().cast()) }
}

/// Aligned 4×-unrolled SIMD128 tail for [`skip_ascii`] on inputs longer than
/// `4 * CHUNK` bytes (or `2 * CHUNK` when a full-chunk probe already verified
/// the first chunk).
#[inline]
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
    let bits = bitmask(load_chunk(first));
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
    if bitmask(v128_or(v128_or(c0, c1), v128_or(c2, c3))) != 0 {
      let base = b0.as_ptr().addr().wrapping_sub(base_addr);
      let k0 = bitmask(c0);
      if k0 != 0 {
        return base + k0.trailing_zeros() as usize;
      }
      let k1 = bitmask(c1);
      if k1 != 0 {
        return base + CHUNK + k1.trailing_zeros() as usize;
      }
      let k2 = bitmask(c2);
      if k2 != 0 {
        return base + 2 * CHUNK + k2.trailing_zeros() as usize;
      }
      let k3 = bitmask(c3);
      return base + 3 * CHUNK + k3.trailing_zeros() as usize;
    }
  }

  for b in rest {
    let bits = bitmask(load_chunk(b));
    if bits != 0 {
      return b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize;
    }
  }

  if !tail.is_empty() {
    let Some(last) = input.last_chunk::<CHUNK>() else {
      return super::cold_prefix_len_with(input, super::prefix_len_ascii);
    };
    let bits = bitmask(load_chunk(last));
    if bits != 0 {
      return (len - CHUNK) + bits.trailing_zeros() as usize;
    }
  }
  len
}

// ── skip_ascii_class macro ───────────────────────────────────────────────────

macro_rules! skip_ascii_class {
  (skip_ascii, $prefix_len:ident) => {
    #[cfg_attr(debug_assertions, inline)]
    #[cfg_attr(not(debug_assertions), inline(always))]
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
          let bits = bitmask(load_chunk(last));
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
        if bitmask(v128_or(c0, c1)) == 0 {
          return len;
        }
        let k0 = bitmask(c0);
        if k0 != 0 {
          return k0.trailing_zeros() as usize;
        }
        let k1 = bitmask(c1);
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
        if bitmask(v128_or(v128_or(c0, c1), v128_or(c2, c3))) == 0 {
          return len;
        }
        let k0 = bitmask(c0);
        if k0 != 0 {
          return k0.trailing_zeros() as usize;
        }
        let k1 = bitmask(c1);
        if k1 != 0 {
          return CHUNK + k1.trailing_zeros() as usize;
        }
        let k2 = bitmask(c2);
        if k2 != 0 {
          return (len - 2 * CHUNK) + k2.trailing_zeros() as usize;
        }
        let k3 = bitmask(c3);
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
    #[cfg_attr(debug_assertions, inline)]
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(crate) fn $name(input: &[u8]) -> usize {
      skip_ascii_class!(@while input, super::$prefix_len, $mask; true)
    }
  };
  (generic_while $name:ident) => {
    #[cfg_attr(debug_assertions, inline)]
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(crate) fn $name<C: crate::ClassSpec>(input: &[u8]) -> usize {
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
          let bits = bitmask(table_non_match_mask::<C>(load_chunk(first_chunk)));
          if bits != 0 {
            return cur + bits.trailing_zeros() as usize;
          }
          cur += CHUNK;

          let (quads, rest) = tail_chunks.as_chunks::<4>();
          for [b0, b1, b2, b3] in quads {
            let nm0 = table_non_match_mask::<C>(load_chunk(b0));
            let nm1 = table_non_match_mask::<C>(load_chunk(b1));
            let nm2 = table_non_match_mask::<C>(load_chunk(b2));
            let nm3 = table_non_match_mask::<C>(load_chunk(b3));
            let combined = v128_or(v128_or(nm0, nm1), v128_or(nm2, nm3));
            if bitmask(combined) != 0 {
              let k0 = bitmask(nm0);
              if k0 != 0 {
                return cur + k0.trailing_zeros() as usize;
              }
              let k1 = bitmask(nm1);
              if k1 != 0 {
                return cur + CHUNK + k1.trailing_zeros() as usize;
              }
              let k2 = bitmask(nm2);
              if k2 != 0 {
                return cur + 2 * CHUNK + k2.trailing_zeros() as usize;
              }
              let k3 = bitmask(nm3);
              return cur + 3 * CHUNK + k3.trailing_zeros() as usize;
            }
            cur += 4 * CHUNK;
          }

          for b in rest {
            let bits = bitmask(table_non_match_mask::<C>(load_chunk(b)));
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
          return super::cold_prefix_len_with(input, super::prefix_len_class::<C>);
        };
        let bits = bitmask(table_non_match_mask::<C>(load_chunk(last)));
        let already = cur - overlap_start;
        let non_match = bits & ((!0u32) << already);
        if non_match != 0 {
          overlap_start + non_match.trailing_zeros() as usize
        } else {
          len
        }
      } else {
        skip_ascii_class!(@while input, super::prefix_len_class::<C>, class_mask::<C>; C::COST <= 8)
      }
    }
  };
  (generic_until $name:ident) => {
    #[cfg_attr(debug_assertions, inline)]
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(crate) fn $name<C: crate::ClassSpec>(input: &[u8]) -> Option<usize> {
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
          let bits = bitmask(table_non_match_mask::<C>(load_chunk(first_chunk)));
          if bits != 0xFFFF {
            return Some(cur + ((!bits) & 0xFFFF).trailing_zeros() as usize);
          }
          cur += CHUNK;

          let (quads, rest) = tail_chunks.as_chunks::<4>();
          for [b0, b1, b2, b3] in quads {
            let nm0 = table_non_match_mask::<C>(load_chunk(b0));
            let nm1 = table_non_match_mask::<C>(load_chunk(b1));
            let nm2 = table_non_match_mask::<C>(load_chunk(b2));
            let nm3 = table_non_match_mask::<C>(load_chunk(b3));
            let combined = v128_and(v128_and(nm0, nm1), v128_and(nm2, nm3));
            if bitmask(combined) != 0xFFFF {
              let k0 = bitmask(nm0);
              if k0 != 0xFFFF {
                return Some(cur + ((!k0) & 0xFFFF).trailing_zeros() as usize);
              }
              let k1 = bitmask(nm1);
              if k1 != 0xFFFF {
                return Some(cur + CHUNK + ((!k1) & 0xFFFF).trailing_zeros() as usize);
              }
              let k2 = bitmask(nm2);
              if k2 != 0xFFFF {
                return Some(cur + 2 * CHUNK + ((!k2) & 0xFFFF).trailing_zeros() as usize);
              }
              let k3 = bitmask(nm3);
              return Some(cur + 3 * CHUNK + ((!k3) & 0xFFFF).trailing_zeros() as usize);
            }
            cur += 4 * CHUNK;
          }

          for b in rest {
            let bits = bitmask(table_non_match_mask::<C>(load_chunk(b)));
            if bits != 0xFFFF {
              return Some(cur + ((!bits) & 0xFFFF).trailing_zeros() as usize);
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
        let bits = bitmask(table_non_match_mask::<C>(load_chunk(last)));
        let already = cur - overlap_start;
        let hit = (!bits) & ((!0u32) << already) & 0xFFFF;
        if hit != 0 {
          Some(overlap_start + hit.trailing_zeros() as usize)
        } else {
          None
        }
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
        let bits = bitmask($mask(load_chunk(b)));
        if bits != 0xFFFF {
          return cur + ((!bits) & 0xFFFF).trailing_zeros() as usize;
        }
        cur += CHUNK;
      }
    } else if let Some((first_chunk, tail_chunks)) = chunks.split_first() {
      let bits = bitmask($mask(load_chunk(first_chunk)));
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
        let combined = bitmask(v128_and(v128_and(m0, m1), v128_and(m2, m3)));
        if combined != 0xFFFF {
          let k0 = bitmask(m0);
          if k0 != 0xFFFF {
            return cur + ((!k0) & 0xFFFF).trailing_zeros() as usize;
          }
          let k1 = bitmask(m1);
          if k1 != 0xFFFF {
            return cur + CHUNK + ((!k1) & 0xFFFF).trailing_zeros() as usize;
          }
          let k2 = bitmask(m2);
          if k2 != 0xFFFF {
            return cur + 2 * CHUNK + ((!k2) & 0xFFFF).trailing_zeros() as usize;
          }
          let k3 = bitmask(m3);
          return cur + 3 * CHUNK + ((!k3) & 0xFFFF).trailing_zeros() as usize;
        }
        cur += 4 * CHUNK;
      }

      for b in rest {
        let bits = bitmask($mask(load_chunk(b)));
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
    let bits = bitmask($mask(load_chunk(last)));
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
        let bits = bitmask($mask(load_chunk(b)));
        if bits != 0 {
          return Some(cur + bits.trailing_zeros() as usize);
        }
        cur += CHUNK;
      }
    } else if let Some((first_chunk, tail_chunks)) = chunks.split_first() {
      let bits = bitmask($mask(load_chunk(first_chunk)));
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
        if bitmask(v128_or(v128_or(m0, m1), v128_or(m2, m3))) != 0 {
          let k0 = bitmask(m0);
          if k0 != 0 {
            return Some(cur + k0.trailing_zeros() as usize);
          }
          let k1 = bitmask(m1);
          if k1 != 0 {
            return Some(cur + CHUNK + k1.trailing_zeros() as usize);
          }
          let k2 = bitmask(m2);
          if k2 != 0 {
            return Some(cur + 2 * CHUNK + k2.trailing_zeros() as usize);
          }
          let k3 = bitmask(m3);
          return Some(cur + 3 * CHUNK + k3.trailing_zeros() as usize);
        }
        cur += 4 * CHUNK;
      }

      for b in rest {
        let bits = bitmask($mask(load_chunk(b)));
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
    let bits = bitmask($mask(load_chunk(last)));
    let already = cur - overlap_start;
    let hit = bits & ((!0u32) << already);
    if hit != 0 {
      Some(overlap_start + hit.trailing_zeros() as usize)
    } else {
      None
    }
  }};
}

/// Lanes whose byte is **not** in `C`'s class are `0xFF`, via `u8x16_swizzle`,
/// `u8x16_shr`, and `v128_bitselect`.
#[inline(always)]
fn table_non_match_mask<C: crate::ClassSpec>(chunk: v128) -> v128 {
  let lo_idx = v128_and(chunk, u8x16_splat(0x0F));
  let hi_idx = u8x16_shr(chunk, 4);
  let prod = match C::TABLE.form {
    TableForm::Rectangles => {
      let lo_tbl = load_chunk(&C::TABLE.lo);
      let hi_tbl = load_chunk(&C::TABLE.hi);
      let lo_bits = u8x16_swizzle(lo_tbl, lo_idx);
      let hi_bits = u8x16_swizzle(hi_tbl, hi_idx);
      v128_and(lo_bits, hi_bits)
    }
    TableForm::Universal => {
      let lo_tbl = load_chunk(&C::TABLE.lo);
      let hi_tbl = load_chunk(&C::TABLE.hi);
      let bit_tbl = load_chunk(&UNIVERSAL_BIT_MASK);
      let lo_val = u8x16_swizzle(lo_tbl, lo_idx);
      let hi_val = u8x16_swizzle(hi_tbl, lo_idx);
      let is_high = i8x16_lt(chunk, i8x16_splat(0));
      let col_bits = v128_bitselect(hi_val, lo_val, is_high);
      let bit_mask = u8x16_swizzle(bit_tbl, hi_idx);
      v128_and(col_bits, bit_mask)
    }
  };
  i8x16_eq(prod, u8x16_splat(0))
}

/// Lanes whose byte is in `C`'s class are all-ones: one compare per single
/// byte and one range test per range. `C::CLASS` is a constant here, so both
/// loops unroll and every splat folds.
#[inline(always)]
fn class_mask<C: crate::ClassSpec>(chunk: v128) -> v128 {
  let class = C::CLASS;
  let mut acc = u8x16_splat(0);
  for &byte in class.bytes() {
    acc = v128_or(acc, u8x16_eq(chunk, u8x16_splat(byte)));
  }
  for &(lo, hi) in class.ranges() {
    acc = v128_or(acc, range_mask(chunk, lo, hi));
  }
  acc
}

/// Bit `i` is set when lane `i` of `chunk` is in `C`'s class, by the nibble
/// tables or by compares, as the bars above say.
#[inline(always)]
pub(crate) fn members<C: crate::ClassSpec>(chunk: v128) -> u32 {
  if C::TABLE.use_table(C::COST, TABLE_MIN, TABLE_MIN_UNIVERSAL) {
    bitmask(table_non_match_mask::<C>(chunk)) ^ 0xFFFF
  } else {
    bitmask(class_mask::<C>(chunk))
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

#[cfg_attr(debug_assertions, inline)]
#[cfg_attr(not(debug_assertions), inline(always))]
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
    let m0 = bitmask(eq_any_mask_simd128(set, load_chunk(b0))) & 0xFFFF;
    let m1 = bitmask(eq_any_mask_simd128(set, load_chunk(b1))) & 0xFFFF;
    let m2 = bitmask(eq_any_mask_simd128(set, load_chunk(b2))) & 0xFFFF;
    let m3 = bitmask(eq_any_mask_simd128(set, load_chunk(b3))) & 0xFFFF;
    count += (m0.count_ones() + m1.count_ones() + m2.count_ones() + m3.count_ones()) as usize;
    cur += 4 * CHUNK;
  }

  for b in rest {
    let bits = bitmask(eq_any_mask_simd128(set, load_chunk(b))) & 0xFFFF;
    count += bits.count_ones() as usize;
    cur += CHUNK;
  }

  if cur < len {
    let overlap_start = len - CHUNK;
    let Some(last) = input.last_chunk::<CHUNK>() else {
      return super::cold_count_matches(input, &needles);
    };
    let bits = bitmask(eq_any_mask_simd128(set, load_chunk(last)));
    let already = cur - overlap_start;
    let scan_mask = ((!0u32) << already) & 0xFFFF;
    count += (bits & scan_mask).count_ones() as usize;
  }

  count
}

#[cfg_attr(debug_assertions, inline)]
#[cfg_attr(not(debug_assertions), inline(always))]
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
    let m0 = eq_any_mask_simd128(set, load_chunk(b0));
    let m1 = eq_any_mask_simd128(set, load_chunk(b1));
    let m2 = eq_any_mask_simd128(set, load_chunk(b2));
    let m3 = eq_any_mask_simd128(set, load_chunk(b3));
    if bitmask(v128_or(v128_or(m0, m1), v128_or(m2, m3))) != 0 {
      let k3 = bitmask(m3) & 0xFFFF;
      if k3 != 0 {
        last = Some(cur + 3 * CHUNK + (31 - k3.leading_zeros()) as usize);
      } else {
        let k2 = bitmask(m2) & 0xFFFF;
        if k2 != 0 {
          last = Some(cur + 2 * CHUNK + (31 - k2.leading_zeros()) as usize);
        } else {
          let k1 = bitmask(m1) & 0xFFFF;
          if k1 != 0 {
            last = Some(cur + CHUNK + (31 - k1.leading_zeros()) as usize);
          } else {
            let k0 = bitmask(m0) & 0xFFFF;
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
    let bits = bitmask(eq_any_mask_simd128(set, load_chunk(b))) & 0xFFFF;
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
    let bits = bitmask(eq_any_mask_simd128(set, load_chunk(last_chunk)));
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

#[cfg_attr(debug_assertions, inline)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn skip_until<Nd>(input: &[u8], needles: Nd) -> Option<usize>
where
  Nd: Needles,
{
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
  // Above 8 underlying needles, each chunk runs a linear compare chain; scan
  // one chunk at a time so early hits do not pay extra full reductions.
  if set.bytes().len() > 8 {
    for b in chunks {
      let bits = bitmask(eq_any_mask_simd128(set, load_chunk(b)));
      if bits != 0 {
        return Some(cur + bits.trailing_zeros() as usize);
      }
      cur += CHUNK;
    }
  } else if let Some((first_chunk, tail_chunks)) = chunks.split_first() {
    let bits = bitmask(eq_any_mask_simd128(set, load_chunk(first_chunk)));
    if bits != 0 {
      return Some(cur + bits.trailing_zeros() as usize);
    }
    cur += CHUNK;

    let (quads, rest) = tail_chunks.as_chunks::<4>();
    for [b0, b1, b2, b3] in quads {
      let m0 = eq_any_mask_simd128(set, load_chunk(b0));
      let m1 = eq_any_mask_simd128(set, load_chunk(b1));
      let m2 = eq_any_mask_simd128(set, load_chunk(b2));
      let m3 = eq_any_mask_simd128(set, load_chunk(b3));
      let combined = bitmask(v128_or(v128_or(m0, m1), v128_or(m2, m3)));
      if combined != 0 {
        let k0 = bitmask(m0);
        if k0 != 0 {
          return Some(cur + k0.trailing_zeros() as usize);
        }
        let k1 = bitmask(m1);
        if k1 != 0 {
          return Some(cur + CHUNK + k1.trailing_zeros() as usize);
        }
        let k2 = bitmask(m2);
        if k2 != 0 {
          return Some(cur + 2 * CHUNK + k2.trailing_zeros() as usize);
        }
        let k3 = bitmask(m3);
        return Some(cur + 3 * CHUNK + k3.trailing_zeros() as usize);
      }
      cur += 4 * CHUNK;
    }

    for b in rest {
      let bits = bitmask(eq_any_mask_simd128(set, load_chunk(b)));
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
  let bits = bitmask(eq_any_mask_simd128(set, load_chunk(last)));
  let already = cur - overlap_start;
  let scan_mask = (!0u32) << already;
  let hit_bits = bits & scan_mask & 0xFFFF;
  if hit_bits != 0 {
    Some(overlap_start + hit_bits.trailing_zeros() as usize)
  } else {
    None
  }
}

#[cfg_attr(debug_assertions, inline)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn skip_while<Nd>(input: &[u8], needles: Nd) -> usize
where
  Nd: Needles,
{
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
  // Above 8 underlying needles, each chunk runs a linear compare chain; scan
  // one chunk at a time so early exits do not pay extra full reductions.
  if set.bytes().len() > 8 {
    for b in chunks {
      let bits = bitmask(eq_any_mask_simd128(set, load_chunk(b)));
      if bits != 0xFFFF {
        return cur + ((!bits) & 0xFFFF).trailing_zeros() as usize;
      }
      cur += CHUNK;
    }
  } else if let Some((first_chunk, tail_chunks)) = chunks.split_first() {
    let bits = bitmask(eq_any_mask_simd128(set, load_chunk(first_chunk)));
    if bits != 0xFFFF {
      return cur + ((!bits) & 0xFFFF).trailing_zeros() as usize;
    }
    cur += CHUNK;

    let (quads, rest) = tail_chunks.as_chunks::<4>();
    for [b0, b1, b2, b3] in quads {
      let m0 = eq_any_mask_simd128(set, load_chunk(b0));
      let m1 = eq_any_mask_simd128(set, load_chunk(b1));
      let m2 = eq_any_mask_simd128(set, load_chunk(b2));
      let m3 = eq_any_mask_simd128(set, load_chunk(b3));
      let combined = bitmask(v128_and(v128_and(m0, m1), v128_and(m2, m3)));
      if combined != 0xFFFF {
        let k0 = bitmask(m0);
        if k0 != 0xFFFF {
          return cur + ((!k0) & 0xFFFF).trailing_zeros() as usize;
        }
        let k1 = bitmask(m1);
        if k1 != 0xFFFF {
          return cur + CHUNK + ((!k1) & 0xFFFF).trailing_zeros() as usize;
        }
        let k2 = bitmask(m2);
        if k2 != 0xFFFF {
          return cur + 2 * CHUNK + ((!k2) & 0xFFFF).trailing_zeros() as usize;
        }
        let k3 = bitmask(m3);
        return cur + 3 * CHUNK + ((!k3) & 0xFFFF).trailing_zeros() as usize;
      }
      cur += 4 * CHUNK;
    }

    for b in rest {
      let bits = bitmask(eq_any_mask_simd128(set, load_chunk(b)));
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
    return super::cold_prefix_len(input, &needles);
  };
  let bits = bitmask(eq_any_mask_simd128(set, load_chunk(last)));
  let already = cur - overlap_start;
  let scan_mask = (!0u32) << already;
  let non_match = (!bits) & scan_mask & 0xFFFF;
  if non_match != 0 {
    overlap_start + non_match.trailing_zeros() as usize
  } else {
    len
  }
}

/// Finds the lowest index `i` with `i + 1 < input.len()` such that
/// `input[i] == first && input[i + 1] == second`.
#[cfg_attr(debug_assertions, inline)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn skip_until_pair(input: &[u8], first: u8, second: u8) -> Option<usize> {
  let len = input.len();
  if len <= CHUNK {
    return super::scalar_skip_until_pair(input, first, second);
  }
  let n = len - 1;
  let (Some(a), Some(b)) = (input.get(..n), input.get(1..)) else {
    return super::cold_find_pair(input, first, second);
  };
  let s0 = u8x16_splat(first);
  let s1 = u8x16_splat(second);

  let (Some(a_first), Some(b_first)) = (a.first_chunk::<CHUNK>(), b.first_chunk::<CHUNK>()) else {
    return super::cold_find_pair(input, first, second);
  };
  let bits = bitmask(v128_and(
    u8x16_eq(load_chunk(a_first), s0),
    u8x16_eq(load_chunk(b_first), s1),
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
    let bits = bitmask(v128_and(
      u8x16_eq(load_chunk(a_last), s0),
      u8x16_eq(load_chunk(b_last), s1),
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
  let (a_quads, a_rem) = a_chunks.as_chunks::<4>();
  let (b_quads, b_rem) = b_chunks.as_chunks::<4>();
  for ([a0, a1, a2, a3], [b0, b1, b2, b3]) in a_quads.iter().zip(b_quads.iter()) {
    let m0 = v128_and(u8x16_eq(load_chunk(a0), s0), u8x16_eq(load_chunk(b0), s1));
    let m1 = v128_and(u8x16_eq(load_chunk(a1), s0), u8x16_eq(load_chunk(b1), s1));
    let m2 = v128_and(u8x16_eq(load_chunk(a2), s0), u8x16_eq(load_chunk(b2), s1));
    let m3 = v128_and(u8x16_eq(load_chunk(a3), s0), u8x16_eq(load_chunk(b3), s1));
    if bitmask(v128_or(v128_or(m0, m1), v128_or(m2, m3))) != 0 {
      let k0 = bitmask(m0);
      if k0 != 0 {
        return Some(a0.as_ptr().addr().wrapping_sub(base_addr) + k0.trailing_zeros() as usize);
      }
      let k1 = bitmask(m1);
      if k1 != 0 {
        return Some(a1.as_ptr().addr().wrapping_sub(base_addr) + k1.trailing_zeros() as usize);
      }
      let k2 = bitmask(m2);
      if k2 != 0 {
        return Some(a2.as_ptr().addr().wrapping_sub(base_addr) + k2.trailing_zeros() as usize);
      }
      let k3 = bitmask(m3);
      return Some(a3.as_ptr().addr().wrapping_sub(base_addr) + k3.trailing_zeros() as usize);
    }
  }

  for (ac, bc) in a_rem.iter().zip(b_rem.iter()) {
    let bits = bitmask(v128_and(
      u8x16_eq(load_chunk(ac), s0),
      u8x16_eq(load_chunk(bc), s1),
    ));
    if bits != 0 {
      return Some(ac.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize);
    }
  }

  if !a_tail.is_empty() {
    let (Some(a_last), Some(b_last)) = (a.last_chunk::<CHUNK>(), b.last_chunk::<CHUNK>()) else {
      return super::cold_find_pair(input, first, second);
    };
    let bits = bitmask(v128_and(
      u8x16_eq(load_chunk(a_last), s0),
      u8x16_eq(load_chunk(b_last), s1),
    ));
    if bits != 0 {
      return Some((n - CHUNK) + bits.trailing_zeros() as usize);
    }
  }
  None
}
