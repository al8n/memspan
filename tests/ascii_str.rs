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

/// The current tier and all below it, each once.
fn tiers() -> Vec<Tier> {
  let mut tiers = Vec::new();
  for root in [Tier::scalar(), Tier::baseline(), Tier::current()] {
    for tier in KINDS.map(|kind| root.at_most(kind)) {
      if !tiers.contains(&tier) {
        tiers.push(tier);
      }
    }
  }
  tiers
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
