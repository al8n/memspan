use core::arch::aarch64::*;

use crate::Needles;

#[inline(always)]
pub(in crate::needles) fn eq_any_mask_dynamic(chunk: uint8x16_t, needles: &[u8]) -> uint8x16_t {
  let mut any_mask = unsafe { vdupq_n_u8(0) };

  for &needle in needles {
    let target = unsafe { vdupq_n_u8(needle) };
    let cmp = unsafe { vceqq_u8(chunk, target) };
    any_mask = unsafe { vorrq_u8(any_mask, cmp) };
  }

  any_mask
}

#[inline(always)]
pub(in crate::needles) fn eq_any_mask_const<const N: usize>(
  chunk: uint8x16_t,
  needles: [u8; N],
) -> uint8x16_t {
  match N {
    0 => unsafe { vdupq_n_u8(0) },
    1 => {
      let target = unsafe { vdupq_n_u8(needles[0]) };
      unsafe { vceqq_u8(chunk, target) }
    }
    2 => {
      let c0 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[0])) };
      let c1 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[1])) };
      unsafe { vorrq_u8(c0, c1) }
    }
    3 => {
      let c0 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[0])) };
      let c1 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[1])) };
      let c2 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[2])) };
      unsafe { vorrq_u8(vorrq_u8(c0, c1), c2) }
    }
    4 => {
      let c0 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[0])) };
      let c1 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[1])) };
      let c2 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[2])) };
      let c3 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[3])) };
      unsafe { vorrq_u8(vorrq_u8(c0, c1), vorrq_u8(c2, c3)) }
    }
    5 => {
      let c0 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[0])) };
      let c1 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[1])) };
      let c2 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[2])) };
      let c3 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[3])) };
      let c4 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[4])) };
      unsafe { vorrq_u8(vorrq_u8(vorrq_u8(c0, c1), vorrq_u8(c2, c3)), c4) }
    }
    6 => {
      let c0 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[0])) };
      let c1 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[1])) };
      let c2 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[2])) };
      let c3 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[3])) };
      let c4 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[4])) };
      let c5 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[5])) };
      unsafe {
        vorrq_u8(
          vorrq_u8(vorrq_u8(c0, c1), vorrq_u8(c2, c3)),
          vorrq_u8(c4, c5),
        )
      }
    }
    7 => {
      let c0 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[0])) };
      let c1 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[1])) };
      let c2 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[2])) };
      let c3 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[3])) };
      let c4 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[4])) };
      let c5 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[5])) };
      let c6 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[6])) };
      unsafe {
        vorrq_u8(
          vorrq_u8(vorrq_u8(c0, c1), vorrq_u8(c2, c3)),
          vorrq_u8(vorrq_u8(c4, c5), c6),
        )
      }
    }
    8 => {
      let c0 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[0])) };
      let c1 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[1])) };
      let c2 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[2])) };
      let c3 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[3])) };
      let c4 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[4])) };
      let c5 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[5])) };
      let c6 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[6])) };
      let c7 = unsafe { vceqq_u8(chunk, vdupq_n_u8(needles[7])) };
      unsafe {
        vorrq_u8(
          vorrq_u8(vorrq_u8(c0, c1), vorrq_u8(c2, c3)),
          vorrq_u8(vorrq_u8(c4, c5), vorrq_u8(c6, c7)),
        )
      }
    }
    _ => eq_any_mask_dynamic(chunk, &needles),
  }
}

/// Returns a `uint8x16_t` where each byte lane is `0xFF` if the corresponding
/// byte in `chunk` is not ASCII (`0x80..=0xFF`), or `0x00` otherwise.
///
/// The non-ASCII bytes are exactly the lanes that are negative as `i8`, so one
/// compare against zero (`cmlt #0`) is the whole test.
#[inline(always)]
pub(in crate::needles) fn high_bit_mask(chunk: uint8x16_t) -> uint8x16_t {
  unsafe { vcltzq_s8(vreinterpretq_s8_u8(chunk)) }
}

/// The NEON mask of `needles` over `chunk`: `0xFF` in each lane whose byte is a
/// needle, and in each non-ASCII lane when the set says so; `0x00` elsewhere.
///
/// `#[inline(always)]` so that it inlines into the kernel that calls it once
/// per chunk, leaving no call in the vector loop.
#[inline(always)]
pub(crate) fn eq_any_mask_neon<Nd: Needles + ?Sized>(
  needles: &Nd,
  chunk: uint8x16_t,
) -> uint8x16_t {
  let mask = match needles.bytes() {
    [] => eq_any_mask_const(chunk, []),
    [a] => eq_any_mask_const(chunk, [*a]),
    [a, b] => eq_any_mask_const(chunk, [*a, *b]),
    [a, b, c] => eq_any_mask_const(chunk, [*a, *b, *c]),
    [a, b, c, d] => eq_any_mask_const(chunk, [*a, *b, *c, *d]),
    [a, b, c, d, e] => eq_any_mask_const(chunk, [*a, *b, *c, *d, *e]),
    [a, b, c, d, e, f] => eq_any_mask_const(chunk, [*a, *b, *c, *d, *e, *f]),
    [a, b, c, d, e, f, g] => eq_any_mask_const(chunk, [*a, *b, *c, *d, *e, *f, *g]),
    [a, b, c, d, e, f, g, h] => eq_any_mask_const(chunk, [*a, *b, *c, *d, *e, *f, *g, *h]),
    many => eq_any_mask_dynamic(chunk, many),
  };
  if needles.non_ascii() {
    // SAFETY: this module compiles only where `target_feature = "neon"` holds
    // for the whole build (`needles/arch.rs`), so every CPU this code runs on
    // has NEON.
    unsafe { vorrq_u8(mask, high_bit_mask(chunk)) }
  } else {
    mask
  }
}
