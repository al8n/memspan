//! `ascii_str` at every tier this host has, against its definition.

mod common;

use std::fmt::Debug;

use common::end_aligned;
use memspan::{Scanner, Tier, TierKind, WithTier};

const KINDS: [TierKind; 6] = [
  TierKind::Scalar,
  TierKind::Sse2,
  TierKind::Avx2,
  TierKind::Avx512,
  TierKind::Neon,
  TierKind::Simd128,
];

/// Beyond two blocks of the widest kernel, which are 256 bytes each.
const LONGEST: usize = 514;

#[cfg(feature = "std")]
fn detected() -> Option<Tier> {
  Some(Tier::detect())
}

#[cfg(not(feature = "std"))]
fn detected() -> Option<Tier> {
  None
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
macro_rules! all_detected {
  ($($feature:tt),+ $(,)?) => {
    true $(&& std::arch::is_x86_feature_detected!($feature))+
  };
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
fn assumed() -> Vec<Tier> {
  let mut out = Vec::new();
  let has_v3 = all_detected!(
    "avx",
    "avx2",
    "bmi1",
    "bmi2",
    "cmpxchg16b",
    "f16c",
    "fma",
    "fxsr",
    "lzcnt",
    "movbe",
    "popcnt",
    "sse",
    "sse2",
    "sse3",
    "sse4.1",
    "sse4.2",
    "ssse3",
    "xsave",
  );
  if has_v3 {
    // SAFETY: all 18 features of `x86-64-v3` were just confirmed via
    // `is_x86_feature_detected!` on the CPU running this test.
    out.push(unsafe { Tier::assume_x86_64_v3() });
  }
  let has_ice_lake = has_v3
    && all_detected!(
      "aes",
      "avx512bitalg",
      "avx512bw",
      "avx512cd",
      "avx512dq",
      "avx512f",
      "avx512ifma",
      "avx512vbmi",
      "avx512vbmi2",
      "avx512vl",
      "avx512vnni",
      "avx512vpopcntdq",
      "gfni",
      "pclmulqdq",
      "vaes",
      "vpclmulqdq",
    );
  if has_ice_lake {
    // SAFETY: all 34 features of the Ice Lake set were just confirmed via
    // `is_x86_feature_detected!` on the CPU running this test.
    out.push(unsafe { Tier::assume_ice_lake() });
  }
  out
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
fn assumed() -> Vec<Tier> {
  Vec::new()
}

/// Every tier this host can run, including `detect` and guarded `assume_*`.
fn tiers() -> Vec<Tier> {
  let roots = [Tier::scalar(), Tier::baseline(), Tier::current()]
    .into_iter()
    .chain(detected())
    .chain(assumed());
  let mut tiers = Vec::new();
  for root in roots {
    for tier in std::iter::once(root).chain(KINDS.map(|kind| root.at_most(kind))) {
      if !tiers.contains(&tier) {
        tiers.push(tier);
      }
    }
  }
  tiers
}

fn end_aligned_with_prefix(input: &[u8], offset: usize, prefix_byte: u8) -> Box<[u8]> {
  let mut copy = vec![prefix_byte; offset + input.len()];
  copy[offset..].copy_from_slice(input);
  copy.into_boxed_slice()
}

struct Scoped<'a>(&'a [u8]);

impl<'a> WithTier for Scoped<'a> {
  type Output = Option<&'a str>;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> Option<&'a str> {
    scan.ascii_str(self.0)
  }
}

/// Asks in every way. The answer is `input` itself, or nothing.
fn check(tiers: &[Tier], input: &[u8]) {
  let want = input.iter().all(|&byte| byte < 0x80);
  let check = |got: Option<&str>, how: &dyn Debug| {
    let got = got.map(|text| text.as_bytes().as_ptr_range());
    let want = want.then_some(input.as_ptr_range());
    assert_eq!(got, want, "{how:?}, {} bytes: {input:x?}", input.len());
  };
  check(memspan::ascii_str(input), &"ascii_str");
  for tier in tiers {
    check(memspan::ascii_str_with(*tier, input), tier);
    check(tier.dispatch(Scoped(input)), tier);
  }
}

/// Every length, or for Miri those around a vector's or a block's end.
fn lengths() -> impl Iterator<Item = usize> {
  (0..=LONGEST).filter(|len| !cfg!(miri) || len % 64 < 3 || len % 64 > 62 || *len < 40)
}

/// One byte above 0x7F in every place, and none.
#[test]
fn one_byte_decides() {
  let tiers = tiers();
  let ascii: Vec<u8> = (0..LONGEST).map(|at| (at * 37 % 128) as u8).collect();
  for len in lengths() {
    let offset = len % 16;
    let mut input = end_aligned(&ascii[..len], offset);
    let input = &mut input[offset..];
    check(&tiers, input);
    for at in (0..len).filter(|at| !cfg!(miri) || at % 16 == len % 16 || len - at < 3) {
      let byte = input[at];
      input[at] = [0x80, 0xC3, 0xFF][at % 3];
      check(&tiers, input);
      input[at] = byte;
    }
  }
}

#[test]
fn every_byte_value() {
  let tiers = tiers();
  for byte in (0..=u8::MAX).filter(|byte| !cfg!(miri) || byte % 32 < 2 || byte % 32 > 30) {
    for len in [1, 3, 4, 8, 16, 32, 64, 65, 129, 257] {
      check(&tiers, &end_aligned(&vec![byte; len], 0));
    }
  }
}

/// Valid UTF-8 with other characters is text, but not ASCII.
#[test]
fn other_characters_are_refused() {
  let tiers = tiers();
  for character in ['\u{80}', 'é', '€', '🦀'] {
    for before in [0, 1, 14, 62, 127, 300] {
      for after in [0, 1, 40, 200] {
        let text = format!("{}{character}{}", "a".repeat(before), "z".repeat(after));
        check(&tiers, &end_aligned(text.as_bytes(), 0));
      }
    }
  }
}

/// Unaligned starts across 0..64 with a non-ASCII prefix (`0xFF`) before
/// `input[0]` and explicit overlap-seam positions under Miri, including the
/// 17..=24 interior byte `at = 8` checked by `scalar()`'s `as_chunks::<8>()`.
#[test]
fn unaligned_offsets_with_non_ascii_prefix_and_overlap_seams() {
  let tiers = tiers();
  let ascii: Vec<u8> = (0..LONGEST).map(|at| (at * 37 % 128) as u8).collect();
  let offsets: Vec<usize> = if cfg!(miri) {
    vec![0, 1, 7, 15, 16, 31, 32, 63]
  } else {
    (0..64).collect()
  };
  let lens: &[usize] = if cfg!(miri) {
    &[
      0, 1, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 48, 63, 64, 65, 128, 129, 256, 257, 512, 513,
    ]
  } else {
    &[
      0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 18, 24, 31, 32, 33, 47, 48, 49, 63, 64, 65, 96, 127, 128,
      129, 192, 255, 256, 257, 320, 512, 513, 514,
    ]
  };

  for &offset in &offsets {
    for &len in lens {
      let mut backing = end_aligned_with_prefix(&ascii[..len], offset, 0xFF);
      check(&tiers, &backing[offset..]);

      let mut spots = Vec::new();
      for p in [
        0usize,
        1,
        7,
        8,
        9,
        15,
        16,
        17,
        31,
        32,
        47,
        48,
        63,
        64,
        127,
        128,
        191,
        192,
        255,
        256,
        511,
        512,
        len.saturating_sub(2),
        len.saturating_sub(1),
      ] {
        if p < len && !spots.contains(&p) {
          spots.push(p);
        }
      }
      for at in spots {
        let saved = backing[offset + at];
        backing[offset + at] = [0x80, 0xC3, 0xFF][at % 3];
        check(&tiers, &backing[offset..]);
        backing[offset + at] = saved;
      }
    }
  }

  // Every byte index in 17..=24 (scalar 8-byte chunk + overlap boundary),
  // even under Miri.
  for offset in [0usize, 1, 15] {
    for len in 17..=24 {
      let mut backing = end_aligned_with_prefix(&ascii[..len], offset, 0xFF);
      check(&tiers, &backing[offset..]);
      for at in 0..len {
        let saved = backing[offset + at];
        backing[offset + at] = 0x80;
        check(&tiers, &backing[offset..]);
        backing[offset + at] = saved;
      }
    }
  }
}
