//! The NEON intrinsics the NEON kernels use, as safe functions, and the
//! bounds-proved chunk load.
//!
//! This module compiles only under `target_feature = "neon"`, so the whole
//! build assumes a NEON CPU and every call here is sound. Each wrapper holds the
//! one `unsafe` its intrinsic needs: rustc requires it even then, because only a
//! function's own `#[target_feature(enable = "neon")]` counts, not a
//! build-wide one. The kernels stay `#[inline(always)]`, which a
//! `#[target_feature]` function cannot be, and call these instead.

use core::arch::aarch64::{
  self as arch, int8x16_t, uint8x8_t, uint8x16_t, uint8x16x2_t, uint16x8_t, uint32x4_t, uint64x1_t,
  uint64x2_t,
};

/// Loads a bounds-proved 16-byte array with an unaligned NEON load.
#[inline(always)]
pub(crate) fn load_chunk(bytes: &[u8; 16]) -> uint8x16_t {
  // SAFETY: `bytes` is 16 readable bytes, exactly what `vld1q_u8` reads, and
  // it needs no alignment. NEON is on for the whole build (this module's cfg).
  unsafe { arch::vld1q_u8(bytes.as_ptr()) }
}

/// Loads a 16-byte nibble table into a NEON vector.
#[inline(always)]
pub(crate) fn load_table(table: &[u8; 16]) -> uint8x16_t {
  load_chunk(table)
}

/// `vandq_u8`: lane-wise AND.
#[inline(always)]
pub(crate) fn vandq_u8(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
  // SAFETY: NEON is on for the whole build (this module's cfg).
  unsafe { arch::vandq_u8(a, b) }
}

/// `vceqq_u8`: lane-wise equality, `0xFF` where equal.
#[inline(always)]
pub(crate) fn vceqq_u8(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
  // SAFETY: NEON is on for the whole build (this module's cfg).
  unsafe { arch::vceqq_u8(a, b) }
}

/// `vcltq_u8`: lane-wise unsigned `a < b`, `0xFF` where true.
#[inline(always)]
pub(crate) fn vcltq_u8(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
  // SAFETY: NEON is on for the whole build (this module's cfg).
  unsafe { arch::vcltq_u8(a, b) }
}

/// `vcltzq_s8`: lane-wise signed `a < 0`, `0xFF` where true.
#[inline(always)]
pub(crate) fn vcltzq_s8(a: int8x16_t) -> uint8x16_t {
  // SAFETY: NEON is on for the whole build (this module's cfg).
  unsafe { arch::vcltzq_s8(a) }
}

/// `vdupq_n_u8`: `value` in every lane.
#[inline(always)]
pub(crate) fn vdupq_n_u8(value: u8) -> uint8x16_t {
  // SAFETY: NEON is on for the whole build (this module's cfg).
  unsafe { arch::vdupq_n_u8(value) }
}

/// `vget_lane_u64`: lane `N` of a one-lane vector.
#[inline(always)]
pub(crate) fn vget_lane_u64<const N: i32>(v: uint64x1_t) -> u64 {
  // SAFETY: NEON is on for the whole build (this module's cfg). The intrinsic
  // checks `N` at compile time.
  unsafe { arch::vget_lane_u64::<N>(v) }
}

/// `vorrq_u8`: lane-wise OR.
#[inline(always)]
pub(crate) fn vorrq_u8(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
  // SAFETY: NEON is on for the whole build (this module's cfg).
  unsafe { arch::vorrq_u8(a, b) }
}

/// `vreinterpret_u64_u8`: the same 64 bits, as one `u64` lane.
#[inline(always)]
pub(crate) fn vreinterpret_u64_u8(a: uint8x8_t) -> uint64x1_t {
  // SAFETY: NEON is on for the whole build (this module's cfg).
  unsafe { arch::vreinterpret_u64_u8(a) }
}

/// `vreinterpretq_s8_u8`: the same 128 bits, as signed bytes.
#[inline(always)]
pub(crate) fn vreinterpretq_s8_u8(a: uint8x16_t) -> int8x16_t {
  // SAFETY: NEON is on for the whole build (this module's cfg).
  unsafe { arch::vreinterpretq_s8_u8(a) }
}

/// `vreinterpretq_u16_u8`: the same 128 bits, as eight `u16` lanes.
#[inline(always)]
pub(crate) fn vreinterpretq_u16_u8(a: uint8x16_t) -> uint16x8_t {
  // SAFETY: NEON is on for the whole build (this module's cfg).
  unsafe { arch::vreinterpretq_u16_u8(a) }
}

/// `vshrn_n_u16`: each `u16` lane shifted right by `N` and narrowed to a byte.
#[inline(always)]
pub(crate) fn vshrn_n_u16<const N: i32>(a: uint16x8_t) -> uint8x8_t {
  // SAFETY: NEON is on for the whole build (this module's cfg). The intrinsic
  // checks `N` at compile time.
  unsafe { arch::vshrn_n_u16::<N>(a) }
}

/// `vqtbl1q_u8`: 16-byte table lookup; indices >= 16 produce 0.
#[inline(always)]
pub(crate) fn vqtbl1q_u8(t: uint8x16_t, idx: uint8x16_t) -> uint8x16_t {
  // SAFETY: NEON is on for the whole build (this module's cfg).
  unsafe { arch::vqtbl1q_u8(t, idx) }
}

/// `vqtbl2q_u8`: 32-byte table lookup across two vectors; indices >= 32 produce 0.
#[inline(always)]
pub(crate) fn vqtbl2q_u8(t: uint8x16x2_t, idx: uint8x16_t) -> uint8x16_t {
  // SAFETY: NEON is on for the whole build (this module's cfg).
  unsafe { arch::vqtbl2q_u8(t, idx) }
}

/// `vshrq_n_u8`: lane-wise unsigned right shift by compile-time `N`.
#[inline(always)]
pub(crate) fn vshrq_n_u8<const N: i32>(a: uint8x16_t) -> uint8x16_t {
  // SAFETY: NEON is on for the whole build (this module's cfg). The intrinsic
  // checks `N` at compile time.
  unsafe { arch::vshrq_n_u8::<N>(a) }
}

/// `vtstq_u8`: lane-wise `(a & b) != 0`, producing `0xFF` where non-zero and
/// `0x00` where zero.
#[inline(always)]
pub(crate) fn vtstq_u8(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
  // SAFETY: NEON is on for the whole build (this module's cfg).
  unsafe { arch::vtstq_u8(a, b) }
}

/// `vgetq_lane_u64`: lane `N` of a two-lane `u64` vector.
#[inline(always)]
pub(crate) fn vgetq_lane_u64<const N: i32>(v: uint64x2_t) -> u64 {
  // SAFETY: NEON is on for the whole build (this module's cfg). The intrinsic
  // checks `N` at compile time.
  unsafe { arch::vgetq_lane_u64::<N>(v) }
}

/// `vpmaxq_u8`: pairwise unsigned maximum of adjacent bytes across two vectors.
#[inline(always)]
pub(crate) fn vpmaxq_u8(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
  // SAFETY: NEON is on for the whole build (this module's cfg).
  unsafe { arch::vpmaxq_u8(a, b) }
}

/// `vreinterpretq_u64_u8`: the same 128 bits, as two `u64` lanes.
#[inline(always)]
pub(crate) fn vreinterpretq_u64_u8(a: uint8x16_t) -> uint64x2_t {
  // SAFETY: NEON is on for the whole build (this module's cfg).
  unsafe { arch::vreinterpretq_u64_u8(a) }
}

/// `vsubq_u8`: lane-wise wrapping subtraction.
#[inline(always)]
pub(crate) fn vsubq_u8(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
  // SAFETY: NEON is on for the whole build (this module's cfg).
  unsafe { arch::vsubq_u8(a, b) }
}

/// `vpaddq_u8`: sums of adjacent bytes, those of `a` below those of `b`.
#[inline(always)]
pub(crate) fn vpaddq_u8(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
  // SAFETY: NEON is on for the whole build (this module's cfg).
  unsafe { arch::vpaddq_u8(a, b) }
}

/// `vreinterpretq_u32_u8`: the same 128 bits, as four `u32` lanes.
#[inline(always)]
pub(crate) fn vreinterpretq_u32_u8(a: uint8x16_t) -> uint32x4_t {
  // SAFETY: NEON is on for the whole build (this module's cfg).
  unsafe { arch::vreinterpretq_u32_u8(a) }
}

/// `vgetq_lane_u32`: lane `N` of a four-lane `u32` vector.
#[inline(always)]
pub(crate) fn vgetq_lane_u32<const N: i32>(v: uint32x4_t) -> u32 {
  // SAFETY: NEON is on for the whole build (this module's cfg). The intrinsic
  // checks `N` at compile time.
  unsafe { arch::vgetq_lane_u32::<N>(v) }
}

/// Gives `lanes` back and hides from LLVM what made them, so that it cannot
/// merge that instruction with the ones that follow.
#[inline(always)]
pub(crate) fn opaque(lanes: uint8x16_t) -> uint8x16_t {
  // Miri runs no assembly, and has nothing to hide from.
  #[cfg(not(miri))]
  let lanes = {
    let mut lanes = lanes;
    // SAFETY: the assembly is a comment. It reads and writes no memory, and
    // changes no flag and no register: `lanes` comes out as it went in.
    unsafe {
      core::arch::asm!(
        "/* {0:v} */",
        inout(vreg) lanes,
        options(pure, nomem, nostack, preserves_flags)
      );
    }
    lanes
  };
  lanes
}
