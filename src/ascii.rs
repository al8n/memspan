//! ASCII bytes as text.
//!
//! [`core::str::from_utf8`] reads words from the first aligned address on, and walks
//! the bytes around them one by one. A field's name or a request line is little more
//! than such bytes. The kernels here load the first and the last bytes instead, and
//! let the loads overlap: up to four baseline vectors, that is without a loop.
//!
//! **A wrong kernel here is undefined behaviour.** Everywhere else in this crate a
//! wrong kernel gives a wrong number. Here [`text`] makes a `str` of what it let pass.

#[cfg(memspan_tier_probe)]
use crate::__tier_probe::{Tier as Probe, hit};
use crate::{Tier, tier::Proven};

/// `input` as text, if every byte of it is ASCII.
///
/// For ASCII this is [`core::str::from_utf8`], at a lower cost: the more so, the
/// shorter the input is. Any other input gives `None`, and that includes other UTF-8.
///
/// Runs at [`Tier::current`]; [`ascii_str_with`] takes the tier, and
/// [`Scanner::ascii_str`](crate::Scanner::ascii_str) has it.
///
/// # Examples
///
/// ```
/// assert_eq!(memspan::ascii_str(b"content-type"), Some("content-type"));
/// assert_eq!(memspan::ascii_str(b""), Some(""));
/// assert_eq!(memspan::ascii_str("café".as_bytes()), None);
/// ```
#[inline(always)]
pub fn ascii_str(input: &[u8]) -> Option<&str> {
  ascii_str_from::<true, _>(Proven::current, input)
}

/// [`ascii_str`] at an explicit [`Tier`]: the same answer, from only the kernels
/// `tier` proves. Take the tier once, with [`Tier::current`], to keep the CPU
/// detection out of a hot loop.
#[inline(always)]
pub fn ascii_str_with(tier: Tier, input: &[u8]) -> Option<&str> {
  ascii_str_from::<false, _>(move || tier.proven(), input)
}

#[inline(always)]
fn ascii_str_from<const PLAIN: bool, T: FnOnce() -> Proven>(tier: T, input: &[u8]) -> Option<&str> {
  if !is_ascii::<PLAIN, T>(tier, input) {
    return None;
  }
  // SAFETY: `is_ascii` runs one kernel over `input`, and each kernel looks at every
  // byte and says `true` only if none has its top bit set.
  Some(unsafe { text(input) })
}

/// `input` as text, unchecked but for debug builds.
///
/// # Safety
///
/// Every byte of `input` is below 0x80.
#[inline(always)]
unsafe fn text(input: &[u8]) -> &str {
  debug_assert!(
    core::str::from_utf8(input).is_ok(),
    "a kernel took a byte above 0x7F for ASCII"
  );
  // SAFETY: a byte below 0x80 is a whole character in UTF-8, and the caller promises
  // that there are no others.
  unsafe { core::str::from_utf8_unchecked(input) }
}

/// Whether every byte of `input` is below 0x80. Asks for the tier only where a kernel
/// needs it.
#[inline(always)]
fn is_ascii<const PLAIN: bool, T: FnOnce() -> Proven>(tier: T, input: &[u8]) -> bool {
  if input.len() < 16 {
    return scalar(input);
  }
  cfg_select! {
    all(target_arch = "aarch64", target_feature = "neon") => {
      if !tier().neon() {
        return scalar(input);
      }
      #[cfg(memspan_tier_probe)]
      hit(Probe::Neon);
      if input.len() <= 64 {
        neon::four_vectors(input)
      } else {
        neon::blocks(input)
      }
    }
    all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2") => {
      // Up to 64 bytes, four loads inline at every tier: a longer vector does not make
      // up for a call.
      #[cfg(target_arch = "x86_64")]
      if PLAIN
        && input.len() <= 64
        && !cfg!(memspan_force_scalar)
        && !cfg!(memspan_disable_sse2)
      {
        #[cfg(memspan_tier_probe)]
        hit(Probe::Sse2);
        // SAFETY: SSE2 is on for the whole build (this arm's cfg), and this kernel is
        // compiled with nothing else.
        return unsafe { sse2::four_vectors(input) };
      }
      let proof = tier();
      #[cfg(target_arch = "x86_64")]
      if input.len() > 64 {
        if proof.avx512() {
          #[cfg(memspan_tier_probe)]
          hit(Probe::Avx512);
          // SAFETY: `proof.avx512()` holds only for an AVX-512 tier's proof
          // (`Proven`), and that tier proves the Ice Lake set, the features this
          // kernel is compiled with (`Tier`'s invariant).
          return unsafe { avx512::any_length(input) };
        }
        if proof.avx2() {
          #[cfg(memspan_tier_probe)]
          hit(Probe::Avx2);
          // SAFETY: `proof.avx2()` holds only for an AVX2 or an AVX-512 tier's proof,
          // and both prove the x86-64-v3 set, the features this kernel is compiled
          // with (`Tier`'s invariant).
          return unsafe { avx2::any_length(input) };
        }
      }
      if !proof.sse2() || cfg!(memspan_disable_sse2) {
        return scalar(input);
      }
      #[cfg(memspan_tier_probe)]
      hit(Probe::Sse2);
      if input.len() <= 64 {
        // SAFETY: `proof.sse2()` holds here, and every tier with SSE2's bit proves
        // SSE2, the feature both kernels are compiled with (`Tier`'s invariant).
        unsafe { sse2::four_vectors(input) }
      } else {
        // SAFETY: as above.
        unsafe { sse2::blocks(input) }
      }
    }
    all(target_arch = "wasm32", target_feature = "simd128") => {
      if !tier().simd128() {
        return scalar(input);
      }
      #[cfg(memspan_tier_probe)]
      hit(Probe::Simd128);
      if input.len() <= 64 {
        simd128::four_vectors(input)
      } else {
        simd128::blocks(input)
      }
    }
    _ => {
      let _ = tier;
      scalar(input)
    }
  }
}

/// The scalar tier's kernel, for any length. Below 16 bytes it is every tier's.
#[inline(always)]
fn scalar(input: &[u8]) -> bool {
  const TOP_BITS: u64 = 0x8080_8080_8080_8080;

  #[cfg(memspan_tier_probe)]
  hit(Probe::Scalar);
  let ends = if let (Some(first), Some(last)) = (input.first_chunk(), input.last_chunk()) {
    u64::from_ne_bytes(*first) | u64::from_ne_bytes(*last)
  } else if let (Some(first), Some(last)) = (input.first_chunk(), input.last_chunk()) {
    u64::from(u32::from_ne_bytes(*first) | u32::from_ne_bytes(*last))
  } else if let (Some(first), Some(middle), Some(last)) =
    (input.first(), input.get(input.len() / 2), input.last())
  {
    // One, two or three bytes.
    u64::from(first | middle | last)
  } else {
    0
  };
  if ends & TOP_BITS != 0 {
    return false;
  }
  // The two words at the ends leave nothing out of 16 bytes.
  if input.len() > 16 {
    for word in input.as_chunks().0 {
      if u64::from_ne_bytes(*word) & TOP_BITS != 0 {
        return false;
      }
    }
  }
  true
}

/// A tier's kernels, by vectors of `$width` bytes. Each is right for every length,
/// and good for the lengths that it names.
#[allow(unused_macros, reason = "a target without vectors has no such tier")]
macro_rules! kernels {
  (
    $(#[$attribute:meta])*
    $vector:ty, $width:literal, $load:path, $zero:path, $or:path, $is_ascii:path
  ) => {
    const TWO: usize = 2 * $width;
    const FOUR: usize = 4 * $width;

    /// All of the block's vectors, one over the other.
    $(#[$attribute])*
    fn merged<const N: usize>(block: &[u8; N]) -> $vector {
      const { assert!(N % $width == 0, "the bytes behind the last vector would go unseen") };
      let mut bits = $zero();
      for vector in block.as_chunks().0 {
        bits = $or(bits, $load(vector));
      }
      bits
    }

    /// One to four vectors: the first and the last one, or the first and the last
    /// two. They overlap in the middle.
    $(#[$attribute])*
    pub(super) fn four_vectors(input: &[u8]) -> bool {
      if input.len() <= TWO {
        if let (Some(first), Some(last)) = (input.first_chunk(), input.last_chunk()) {
          return $is_ascii($or($load(first), $load(last)));
        }
      } else if input.len() <= FOUR
        && let (Some(first), Some(last)) = (input.first_chunk::<TWO>(), input.last_chunk::<TWO>())
      {
        return $is_ascii($or(merged(first), merged(last)));
      }
      super::scalar(input)
    }

    /// Four vectors and more: blocks of four, and the last four, which overlap the
    /// last block.
    $(#[$attribute])*
    pub(super) fn blocks(input: &[u8]) -> bool {
      let Some(last) = input.last_chunk::<FOUR>() else {
        return super::scalar(input);
      };
      for block in input.as_chunks::<FOUR>().0 {
        if !$is_ascii(merged(block)) {
          return false;
        }
      }
      $is_ascii(merged(last))
    }
  };
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
mod sse2 {
  #[cfg(target_arch = "x86")]
  use core::arch::x86::*;
  #[cfg(target_arch = "x86_64")]
  use core::arch::x86_64::*;

  use crate::skip::sse2::load_chunk;

  #[inline]
  #[target_feature(enable = "sse2")]
  fn is_ascii(bits: __m128i) -> bool {
    _mm_movemask_epi8(bits) == 0
  }

  kernels! {
    #[inline]
    #[target_feature(enable = "sse2")]
    __m128i, 16, load_chunk, _mm_setzero_si128, _mm_or_si128, is_ascii
  }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod avx2 {
  use core::arch::x86_64::*;

  use crate::skip::avx2::load_chunk;

  #[inline]
  #[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
  fn is_ascii(bits: __m256i) -> bool {
    _mm256_movemask_epi8(bits) == 0
  }

  kernels! {
    #[inline]
    #[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
    __m256i, 32, load_chunk, _mm256_setzero_si256, _mm256_or_si256, is_ascii
  }

  #[inline]
  #[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
  pub(super) fn any_length(input: &[u8]) -> bool {
    if input.len() <= FOUR {
      four_vectors(input)
    } else {
      blocks(input)
    }
  }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod avx512 {
  use core::arch::x86_64::*;

  use crate::skip::avx512::load_chunk;

  #[inline]
  #[target_feature(
    enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
  )]
  fn is_ascii(bits: __m512i) -> bool {
    _mm512_movepi8_mask(bits) == 0
  }

  kernels! {
    #[inline]
    #[target_feature(
      enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
    )]
    __m512i, 64, load_chunk, _mm512_setzero_si512, _mm512_or_si512, is_ascii
  }

  #[inline]
  #[target_feature(
    enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
  )]
  pub(super) fn any_length(input: &[u8]) -> bool {
    if input.len() <= FOUR {
      four_vectors(input)
    } else {
      blocks(input)
    }
  }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon {
  use core::arch::aarch64::uint8x16_t;

  use crate::neon_safe::{
    load_chunk, vdupq_n_u8, vgetq_lane_u64, vorrq_u8, vpmaxq_u8, vreinterpretq_u64_u8,
  };

  #[inline(always)]
  fn zero() -> uint8x16_t {
    vdupq_n_u8(0)
  }

  #[inline(always)]
  fn is_ascii(bits: uint8x16_t) -> bool {
    // The greater of two neighbours has a top bit if either has.
    let greater = vreinterpretq_u64_u8(vpmaxq_u8(bits, bits));
    vgetq_lane_u64::<0>(greater) & 0x8080_8080_8080_8080 == 0
  }

  kernels! {
    #[inline]
    uint8x16_t, 16, load_chunk, zero, vorrq_u8, is_ascii
  }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd128 {
  use core::arch::wasm32::*;

  use crate::skip::simd128::load_chunk;

  #[inline(always)]
  fn zero() -> v128 {
    u8x16_splat(0)
  }

  #[inline(always)]
  fn is_ascii(bits: v128) -> bool {
    u8x16_bitmask(bits) == 0
  }

  kernels! {
    #[inline]
    v128, 16, load_chunk, zero, v128_or, is_ascii
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  /// One byte above 0x7F in every place, and none, in every length up to beyond two
  /// blocks of 128 bytes and one of 256. Miri gets the ends of the vectors.
  fn check(kernel: impl Fn(&[u8]) -> bool) {
    let mut input = [b'a'; 300];
    for len in (0..=input.len()).filter(|len| !cfg!(miri) || len % 32 < 2 || len % 32 > 30) {
      assert!(kernel(&input[..len]), "{len} bytes");
      for at in (0..len).filter(|at| !cfg!(miri) || at % 16 == len % 16 || len - at < 3) {
        input[at] = 0x80;
        assert!(!kernel(&input[..len]), "byte {at} of {len}");
        input[at] = b'a';
      }
    }
  }

  /// Also for the lengths that [`is_ascii`] gives to another kernel.
  #[test]
  fn each_kernel_is_right_for_every_length() {
    check(scalar);

    #[cfg(all(
      any(target_arch = "x86", target_arch = "x86_64"),
      target_feature = "sse2"
    ))]
    if Proven::current().sse2() {
      // SAFETY: the CPU's own tier proves SSE2.
      check(|input| unsafe { sse2::four_vectors(input) });
      // SAFETY: as above.
      check(|input| unsafe { sse2::blocks(input) });
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if Proven::current().avx2() {
      // SAFETY: the CPU's own tier proves the x86-64-v3 set.
      check(|input| unsafe { avx2::four_vectors(input) });
      // SAFETY: as above.
      check(|input| unsafe { avx2::blocks(input) });
      // SAFETY: as above.
      check(|input| unsafe { avx2::any_length(input) });
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if Proven::current().avx512() {
      // SAFETY: the CPU's own tier proves the Ice Lake set.
      check(|input| unsafe { avx512::four_vectors(input) });
      // SAFETY: as above.
      check(|input| unsafe { avx512::blocks(input) });
      // SAFETY: as above.
      check(|input| unsafe { avx512::any_length(input) });
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if Proven::current().neon() {
      check(neon::four_vectors);
      check(neon::blocks);
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
      check(simd128::four_vectors);
      check(simd128::blocks);
    }
  }
}
