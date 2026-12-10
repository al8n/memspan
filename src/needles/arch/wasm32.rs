use core::arch::wasm32::*;

use crate::{Needles, needles::SEAL};

/// Returns a `v128` where each byte lane is `0xFF` if the byte in `chunk`
/// matches any needle, or `0x00` otherwise.
#[inline(always)]
pub(in crate::needles) fn eq_any_mask_dynamic_simd128(chunk: v128, needles: &[u8]) -> v128 {
  let mut acc = i8x16_splat(0);
  for &n in needles {
    acc = v128_or(acc, i8x16_eq(chunk, i8x16_splat(n as i8)));
  }
  acc
}

/// Const-dispatch variant: unrolled balanced OR tree for 0–8 needles.
#[inline(always)]
pub(in crate::needles) fn eq_any_mask_const_simd128<const N: usize>(
  chunk: v128,
  needles: [u8; N],
) -> v128 {
  macro_rules! cmp {
    ($i:expr) => {
      i8x16_eq(chunk, i8x16_splat(needles[$i] as i8))
    };
  }
  match N {
    0 => i8x16_splat(0),
    1 => cmp!(0),
    2 => v128_or(cmp!(0), cmp!(1)),
    3 => v128_or(v128_or(cmp!(0), cmp!(1)), cmp!(2)),
    4 => v128_or(v128_or(cmp!(0), cmp!(1)), v128_or(cmp!(2), cmp!(3))),
    5 => v128_or(
      v128_or(v128_or(cmp!(0), cmp!(1)), v128_or(cmp!(2), cmp!(3))),
      cmp!(4),
    ),
    6 => v128_or(
      v128_or(v128_or(cmp!(0), cmp!(1)), v128_or(cmp!(2), cmp!(3))),
      v128_or(cmp!(4), cmp!(5)),
    ),
    7 => v128_or(
      v128_or(v128_or(cmp!(0), cmp!(1)), v128_or(cmp!(2), cmp!(3))),
      v128_or(v128_or(cmp!(4), cmp!(5)), cmp!(6)),
    ),
    8 => v128_or(
      v128_or(v128_or(cmp!(0), cmp!(1)), v128_or(cmp!(2), cmp!(3))),
      v128_or(v128_or(cmp!(4), cmp!(5)), v128_or(cmp!(6), cmp!(7))),
    ),
    _ => eq_any_mask_dynamic_simd128(chunk, &needles),
  }
}

/// Returns a `v128` where each byte lane is `0xFF` if the byte in `chunk` is not
/// ASCII (`0x80..=0xFF`), or `0x00` otherwise.
///
/// The non-ASCII bytes are exactly the lanes that are negative as `i8`, so one
/// signed compare against zero (`i8x16.lt_s`) is the whole test.
#[inline(always)]
pub(in crate::needles) fn high_bit_mask(chunk: v128) -> v128 {
  i8x16_lt(chunk, i8x16_splat(0))
}

/// The SIMD128 mask of `needles` over `chunk`: `0xFF` in each lane whose byte
/// is a needle, and in each non-ASCII lane when the set says so; `0x00`
/// elsewhere.
///
/// `#[inline(always)]` so that it inlines into the kernel that calls it once
/// per chunk, leaving no call in the vector loop.
#[inline(always)]
pub(crate) fn eq_any_mask_simd128<Nd: Needles + ?Sized>(needles: &Nd, chunk: v128) -> v128 {
  let mask = match needles.bytes(SEAL) {
    [] => eq_any_mask_const_simd128(chunk, []),
    [a] => eq_any_mask_const_simd128(chunk, [*a]),
    [a, b] => eq_any_mask_const_simd128(chunk, [*a, *b]),
    [a, b, c] => eq_any_mask_const_simd128(chunk, [*a, *b, *c]),
    [a, b, c, d] => eq_any_mask_const_simd128(chunk, [*a, *b, *c, *d]),
    [a, b, c, d, e] => eq_any_mask_const_simd128(chunk, [*a, *b, *c, *d, *e]),
    [a, b, c, d, e, f] => eq_any_mask_const_simd128(chunk, [*a, *b, *c, *d, *e, *f]),
    [a, b, c, d, e, f, g] => eq_any_mask_const_simd128(chunk, [*a, *b, *c, *d, *e, *f, *g]),
    [a, b, c, d, e, f, g, h] => eq_any_mask_const_simd128(chunk, [*a, *b, *c, *d, *e, *f, *g, *h]),
    many => eq_any_mask_dynamic_simd128(chunk, many),
  };
  if needles.non_ascii(SEAL) {
    v128_or(mask, high_bit_mask(chunk))
  } else {
    mask
  }
}
