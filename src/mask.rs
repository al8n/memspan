//! The mask step: a block of bytes in, one bit for each byte out, and the set
//! bits of such a mask as positions.
//!
//! A search answers one position, and the next search waits for it. Here a
//! whole block is answered at once, and no block waits for the one before it.
//! [`Scanner`](crate::Scanner) hands these out, one set for each tier.

use crate::{ClassSpec, ClassTriple, class::table::class_contains};

/// Bit `i` is set when `block[i]` is in `C`'s class, byte by byte.
#[inline(always)]
pub(crate) fn class_mask_scalar<C: ClassSpec, const N: usize>(block: &[u8; N]) -> u64 {
  const { assert!(N <= 64) };
  let mut mask = 0;
  for (i, &byte) in block.iter().enumerate() {
    mask |= u64::from(class_contains::<C>(byte)) << i;
  }
  mask
}

#[inline(always)]
pub(crate) fn class_masks_scalar<T: ClassTriple>(block: &[u8; 64]) -> [u64; 3] {
  let mut masks = [0; 3];
  for (i, &byte) in block.iter().enumerate() {
    masks[0] |= u64::from(class_contains::<T::First>(byte)) << i;
    masks[1] |= u64::from(class_contains::<T::Second>(byte)) << i;
    masks[2] |= u64::from(class_contains::<T::Third>(byte)) << i;
  }
  masks
}

/// The coefficient at bit `i` of a carry-less product with all ones is the
/// XOR of bits `0..=i` of the other operand. Only the low half is needed.
#[cfg(all(
  target_arch = "x86_64",
  target_feature = "sse2",
  target_feature = "pclmulqdq"
))]
#[inline(always)]
pub(crate) fn prefix_xor_baseline(mask: u64) -> u64 {
  use core::arch::x86_64::*;

  // SAFETY: this build enables both SSE2 and PCLMULQDQ for every function.
  unsafe {
    let input = _mm_cvtsi64_si128(mask as i64);
    _mm_cvtsi128_si64(_mm_clmulepi64_si128::<0>(input, _mm_set1_epi64x(-1))) as u64
  }
}

/// The slots that [`positions`] fills before it looks whether bits are left.
///
/// Measured as the whole time of an HTTP/1.1 head parser, on EPYC 7763,
/// EPYC 9V45, Xeon 8573C, Xeon 6975P-C and Neoverse-N2. Eight took 2% to 5%
/// more than six. Four took up to 3% more where the heads vary: over half of
/// their blocks have more than four bits, and at most one in 50 more than six.
const ALWAYS: usize = 6;

/// Writes `base + i` for each set bit `i` of `mask`, lowest first, and returns
/// how many bits are set.
///
/// The first [`ALWAYS`] slots are written whatever the mask. Up to that many
/// bits cost no branch that depends on their number.
#[inline(always)]
pub(crate) fn positions(mask: u64, base: u16, out: &mut [u16; 64]) -> usize {
  let mut bits = Bits::new(mask);
  if let Some((always, others)) = out.split_first_chunk_mut::<ALWAYS>() {
    for slot in always {
      store_alone(slot, base.wrapping_add(bits.take_lowest()));
    }
    let mut others = others.iter_mut();
    while bits.any()
      && let Some(slot) = others.next()
    {
      *slot = base.wrapping_add(bits.take_lowest());
    }
  }
  mask.count_ones() as usize
}

/// Stores `x` with an instruction of its own.
///
/// LLVM would gather neighbouring positions in a vector register to store them
/// together, and that costs more than the stores it saves.
#[inline(always)]
fn store_alone(slot: &mut u16, x: u16) {
  // SAFETY: a `&mut u16` is aligned, and valid for a write of two bytes.
  unsafe { core::ptr::write_volatile(slot, x) }
}

/// The bits of a mask that are still to come.
///
/// aarch64 counts zeros from the top only. There the mask is turned around
/// once, and its lowest bit is the top one.
struct Bits(u64);

impl Bits {
  const TURNED: bool = cfg!(target_arch = "aarch64");

  #[inline(always)]
  fn new(mask: u64) -> Self {
    Self(if Self::TURNED {
      mask.reverse_bits()
    } else {
      mask
    })
  }

  #[inline(always)]
  fn any(&self) -> bool {
    self.0 != 0
  }

  /// Takes the lowest bit out and returns its number, or 64 when none is left.
  #[inline(always)]
  fn take_lowest(&mut self) -> u16 {
    let number = if Self::TURNED {
      let number = self.0.leading_zeros();
      self.0 &= !(1u64 << 63).wrapping_shr(number);
      number
    } else {
      let number = self.0.trailing_zeros();
      self.0 &= self.0.wrapping_sub(1);
      number
    };
    number as u16
  }
}

// These kernels produce a u32 with one bit per lane. Expand in the kernel
// itself so the load and all three comparisons share its target features.
#[cfg(any(
  all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
  ),
  all(target_arch = "wasm32", target_feature = "simd128")
))]
macro_rules! masks_by_chunk {
  ($block:ident, $classes:ident, $width:literal) => {{
    let mut masks = [0; 3];
    for (i, bytes) in $block.as_chunks::<$width>().0.iter().enumerate() {
      let chunk = load_chunk(bytes);
      let shift = i * $width;
      masks[0] |= u64::from(members::<$classes::First>(chunk)) << shift;
      masks[1] |= u64::from(members::<$classes::Second>(chunk)) << shift;
      masks[2] |= u64::from(members::<$classes::Third>(chunk)) << shift;
    }
    masks
  }};
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
pub(crate) mod sse2 {
  use crate::{
    ClassSpec,
    skip::sse2::{load_chunk, members},
  };

  #[inline]
  #[target_feature(enable = "sse2")]
  pub(crate) fn class_mask<C: ClassSpec>(block: &[u8; 64]) -> u64 {
    let ([low, high], _) = block.as_chunks::<32>() else {
      return 0; // not reached: 64 bytes are two halves
    };
    u64::from(class_mask_32::<C>(low)) | u64::from(class_mask_32::<C>(high)) << 32
  }

  #[inline]
  #[target_feature(enable = "sse2")]
  pub(crate) fn class_masks<T: crate::ClassTriple>(block: &[u8; 64]) -> [u64; 3] {
    masks_by_chunk!(block, T, 16)
  }

  #[inline]
  #[target_feature(enable = "sse2")]
  pub(crate) fn class_mask_32<C: ClassSpec>(block: &[u8; 32]) -> u32 {
    let ([low, high], _) = block.as_chunks::<16>() else {
      return 0; // not reached: 32 bytes are two halves
    };
    members::<C>(load_chunk(low)) | members::<C>(load_chunk(high)) << 16
  }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) mod avx2 {
  use crate::{
    ClassSpec,
    skip::avx2::{load_chunk, members},
  };

  #[inline]
  #[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
  pub(crate) fn class_mask<C: ClassSpec>(block: &[u8; 64]) -> u64 {
    let ([low, high], _) = block.as_chunks::<32>() else {
      return 0; // not reached: 64 bytes are two halves
    };
    u64::from(class_mask_32::<C>(low)) | u64::from(class_mask_32::<C>(high)) << 32
  }

  #[inline]
  #[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
  pub(crate) fn class_masks<T: crate::ClassTriple>(block: &[u8; 64]) -> [u64; 3] {
    masks_by_chunk!(block, T, 32)
  }

  #[inline]
  #[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
  pub(crate) fn class_mask_32<C: ClassSpec>(block: &[u8; 32]) -> u32 {
    members::<C>(load_chunk(block))
  }

  /// [`positions`](super::positions) with this tier's instructions for counting
  /// zeros and clearing the lowest bit, wherever it is called from.
  #[inline]
  #[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
  pub(crate) fn positions(mask: u64, base: u16, out: &mut [u16; 64]) -> usize {
    super::positions(mask, base, out)
  }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) mod avx512 {
  use core::arch::x86_64::*;

  use crate::{
    ClassSpec,
    skip::avx512::{load_chunk, members},
  };

  #[inline]
  #[target_feature(
    enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
  )]
  pub(crate) fn class_mask<C: ClassSpec>(block: &[u8; 64]) -> u64 {
    members::<C>(load_chunk(block))
  }

  #[inline]
  #[target_feature(
    enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
  )]
  pub(crate) fn class_masks<T: crate::ClassTriple>(block: &[u8; 64]) -> [u64; 3] {
    let chunk = load_chunk(block);
    [
      members::<T::First>(chunk),
      members::<T::Second>(chunk),
      members::<T::Third>(chunk),
    ]
  }

  /// The Ice Lake set includes PCLMULQDQ even when the build's baseline does not.
  #[inline]
  #[target_feature(
    enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
  )]
  pub(crate) fn prefix_xor(mask: u64) -> u64 {
    let input = _mm_cvtsi64_si128(mask as i64);
    _mm_cvtsi128_si64(_mm_clmulepi64_si128::<0>(input, _mm_set1_epi64x(-1))) as u64
  }

  /// As [`positions`](super::positions). All numbers come from one instruction,
  /// and most blocks have no more than the 16 that one store holds. The others get
  /// a call: with their stores in here, LLVM would inline this function in one
  /// place of a region and call it in the next.
  #[inline]
  #[target_feature(
    enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
  )]
  pub(crate) fn positions(mask: u64, base: u16, out: &mut [u16; 64]) -> usize {
    let count = mask.count_ones() as usize;
    if count > 16 {
      store_64(mask, base, out);
    } else if let Some(out) = out.first_chunk_mut::<16>() {
      let numbers = _mm256_cvtepu8_epi16(_mm512_castsi512_si128(numbers_of_bits(mask)));
      let sums = _mm256_add_epi16(numbers, _mm256_set1_epi16(base as i16));
      // SAFETY: `out` is 32 writable bytes, exactly what this store writes, and
      // it needs no alignment.
      unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), sums) }
    }
    count
  }

  /// [`positions`] for any mask. `extern "C"`, because a function of that kind does
  /// not unwind, and a caller in another crate knows it without the body.
  #[cold]
  #[inline(never)]
  #[target_feature(
    enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
  )]
  extern "C" fn store_64(mask: u64, base: u16, out: &mut [u16; 64]) {
    let numbers = numbers_of_bits(mask);
    let base = _mm512_set1_epi16(base as i16);
    if let ([first, second], _) = out.as_chunks_mut::<32>() {
      store_32(_mm512_castsi512_si256(numbers), base, first);
      store_32(_mm512_extracti64x4_epi64::<1>(numbers), base, second);
    }
  }

  /// Stores each of the 32 numbers, plus its lane of `base`.
  #[inline]
  #[target_feature(
    enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
  )]
  fn store_32(numbers: __m256i, base: __m512i, out: &mut [u16; 32]) {
    let sums = _mm512_add_epi16(_mm512_cvtepu8_epi16(numbers), base);
    // SAFETY: `out` is 64 writable bytes, exactly what this store writes, and it
    // needs no alignment.
    unsafe { _mm512_storeu_si512(out.as_mut_ptr().cast(), sums) }
  }

  /// 0, 1, 2 and so on to 63.
  const NUMBERS: [u8; 64] = {
    let mut numbers = [0; 64];
    let mut i = 0;
    while i < 64 {
      numbers[i] = i as u8;
      i += 1;
    }
    numbers
  };

  /// The numbers of the set bits of `mask`, lowest first, one in each byte, and
  /// zeros behind them.
  #[inline]
  #[target_feature(
    enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
  )]
  fn numbers_of_bits(mask: u64) -> __m512i {
    if cfg!(miri) {
      // Miri does not know `vpcompressb`. The tests below hold the loop against
      // the instruction.
      return load_chunk(&numbers_by_loop(mask));
    }
    // Into a register, and stored from there: the form of this instruction that
    // writes to memory is many times slower on Zen 4.
    _mm512_maskz_compress_epi8(mask, load_chunk(&NUMBERS))
  }

  /// [`numbers_of_bits`], one bit at a time.
  fn numbers_by_loop(mask: u64) -> [u8; 64] {
    let mut bits = super::Bits::new(mask);
    let mut numbers = [0; 64];
    for slot in &mut numbers {
      if !bits.any() {
        break;
      }
      *slot = bits.take_lowest() as u8;
    }
    numbers
  }

  #[cfg(all(test, not(miri)))]
  mod tests {
    use super::*;
    use crate::{Tier, TierKind};

    /// The instruction's answer, in memory.
    #[target_feature(
      enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
    )]
    fn numbers_by_instruction(mask: u64) -> [u8; 64] {
      let mut numbers = [0; 64];
      // SAFETY: `numbers` is 64 writable bytes, exactly what this store writes,
      // and it needs no alignment.
      unsafe { _mm512_storeu_si512(numbers.as_mut_ptr().cast(), numbers_of_bits(mask)) }
      numbers
    }

    // On a machine without AVX-512 this passes without a look at anything. CI's
    // `test-sde-icl`, on Intel's emulator, is where it always looks.
    #[test]
    fn the_loop_for_miri_equals_the_instruction() {
      if Tier::current().kind() != TierKind::Avx512 {
        return;
      }
      let check = |mask: u64| {
        // SAFETY: `Tier::current()` is the AVX-512 tier, which proves the
        // features this function enables.
        let got = unsafe { numbers_by_instruction(mask) };
        assert_eq!(got, numbers_by_loop(mask), "mask {mask:#018x}");
      };
      check(0);
      for low in 0..64 {
        for high in low..64 {
          check(1 << low | 1 << high);
          check((u64::MAX >> (63 - high)) & (u64::MAX << low));
        }
      }
      let mut state = 0x9E37_79B9_7F4A_7C15u64;
      for _ in 0..100_000 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        check(state);
        check(state & state.rotate_left(21));
      }
    }
  }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) mod neon {
  use core::arch::aarch64::uint8x16_t;

  use crate::{
    ClassSpec,
    class::table::UNIVERSAL_BIT_MASK,
    neon_safe::{
      load_chunk, load_table, vandq_u8, vgetq_lane_u32, vgetq_lane_u64, vpaddq_u8,
      vreinterpretq_u32_u8, vreinterpretq_u64_u8,
    },
    skip::neon::members,
  };

  /// Lane `i` holds bit `i % 8`.
  const WEIGHTS: [u8; 16] = UNIVERSAL_BIT_MASK;

  // Eight neighbouring lanes add up to one byte of the mask, their bits in order.
  const _: () = {
    let mut i = 0;
    while i < 16 {
      assert!(WEIGHTS[i] == 1 << (i % 8));
      i += 1;
    }
  };

  /// The weights of the lanes whose byte is in `C`'s class.
  #[inline(always)]
  fn weights<C: ClassSpec>(chunk: uint8x16_t) -> uint8x16_t {
    vandq_u8(members::<C>(chunk), load_table(&WEIGHTS))
  }

  // Three rounds of pairwise sums bring eight weights into one byte, and the
  // bytes stay in the order of their lanes.
  #[inline(always)]
  fn mask_from_chunks<C: ClassSpec>(
    a: uint8x16_t,
    b: uint8x16_t,
    c: uint8x16_t,
    d: uint8x16_t,
  ) -> u64 {
    let ab = vpaddq_u8(weights::<C>(a), weights::<C>(b));
    let cd = vpaddq_u8(weights::<C>(c), weights::<C>(d));
    let sums = vpaddq_u8(ab, cd);
    vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(sums, sums)))
  }

  #[cfg_attr(debug_assertions, inline)]
  #[cfg_attr(not(debug_assertions), inline(always))]
  pub(crate) fn class_mask<C: ClassSpec>(block: &[u8; 64]) -> u64 {
    let ([a, b, c, d], _) = block.as_chunks::<16>() else {
      return 0; // not reached: 64 bytes are four quarters
    };
    mask_from_chunks::<C>(load_chunk(a), load_chunk(b), load_chunk(c), load_chunk(d))
  }

  #[cfg_attr(debug_assertions, inline)]
  #[cfg_attr(not(debug_assertions), inline(always))]
  pub(crate) fn class_masks<T: crate::ClassTriple>(block: &[u8; 64]) -> [u64; 3] {
    let ([a, b, c, d], _) = block.as_chunks::<16>() else {
      return [0; 3]; // not reached: 64 bytes are four quarters
    };
    let (a, b, c, d) = (load_chunk(a), load_chunk(b), load_chunk(c), load_chunk(d));
    [
      mask_from_chunks::<T::First>(a, b, c, d),
      mask_from_chunks::<T::Second>(a, b, c, d),
      mask_from_chunks::<T::Third>(a, b, c, d),
    ]
  }

  #[cfg_attr(debug_assertions, inline)]
  #[cfg_attr(not(debug_assertions), inline(always))]
  pub(crate) fn class_mask_32<C: ClassSpec>(block: &[u8; 32]) -> u32 {
    let ([a, b], _) = block.as_chunks::<16>() else {
      return 0; // not reached: 32 bytes are two halves
    };
    let sums = vpaddq_u8(weights::<C>(load_chunk(a)), weights::<C>(load_chunk(b)));
    let sums = vpaddq_u8(sums, sums);
    vgetq_lane_u32::<0>(vreinterpretq_u32_u8(vpaddq_u8(sums, sums)))
  }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) mod simd128 {
  use crate::{
    ClassSpec,
    skip::simd128::{load_chunk, members},
  };

  #[cfg_attr(debug_assertions, inline)]
  #[cfg_attr(not(debug_assertions), inline(always))]
  pub(crate) fn class_mask<C: ClassSpec>(block: &[u8; 64]) -> u64 {
    let ([low, high], _) = block.as_chunks::<32>() else {
      return 0; // not reached: 64 bytes are two halves
    };
    u64::from(class_mask_32::<C>(low)) | u64::from(class_mask_32::<C>(high)) << 32
  }

  #[cfg_attr(debug_assertions, inline)]
  #[cfg_attr(not(debug_assertions), inline(always))]
  pub(crate) fn class_masks<T: crate::ClassTriple>(block: &[u8; 64]) -> [u64; 3] {
    masks_by_chunk!(block, T, 16)
  }

  #[cfg_attr(debug_assertions, inline)]
  #[cfg_attr(not(debug_assertions), inline(always))]
  pub(crate) fn class_mask_32<C: ClassSpec>(block: &[u8; 32]) -> u32 {
    let ([low, high], _) = block.as_chunks::<16>() else {
      return 0; // not reached: 32 bytes are two halves
    };
    members::<C>(load_chunk(low)) | members::<C>(load_chunk(high)) << 16
  }
}
