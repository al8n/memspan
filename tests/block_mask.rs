//! `Scanner::class_mask`, `class_mask_32` and `positions` at every tier this
//! host has, each against a plain loop.
//!
//! Every block and every table of positions is a heap allocation of its own, so
//! a load or store past its end leaves the allocation, where Miri,
//! AddressSanitizer and memcheck see it.

use std::marker::PhantomData;

use memspan::{Class, ClassSpec, Scanner, Tier, TierKind, WithTier};

const KINDS: [TierKind; 6] = [
  TierKind::Scalar,
  TierKind::Sse2,
  TierKind::Avx2,
  TierKind::Avx512,
  TierKind::Neon,
  TierKind::Simd128,
];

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

struct Mask64<'a, C>(&'a [u8; 64], PhantomData<C>);

impl<C: ClassSpec> WithTier for Mask64<'_, C> {
  type Output = u64;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> u64 {
    scan.class_mask::<C>(self.0)
  }
}

struct Mask32<'a, C>(&'a [u8; 32], PhantomData<C>);

impl<C: ClassSpec> WithTier for Mask32<'_, C> {
  type Output = u32;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> u32 {
    scan.class_mask_32::<C>(self.0)
  }
}

struct ThreeMasks<'a, A, B, C>(&'a [u8; 64], PhantomData<(A, B, C)>);

impl<A: ClassSpec, B: ClassSpec, C: ClassSpec> WithTier for ThreeMasks<'_, A, B, C> {
  type Output = [u64; 3];

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> Self::Output {
    scan.class_masks::<(A, B, C)>(self.0)
  }
}

struct PrefixXor(u64);

impl WithTier for PrefixXor {
  type Output = u64;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> u64 {
    scan.prefix_xor(self.0)
  }
}

struct Positions<'a> {
  mask: u64,
  base: u16,
  out: &'a mut [u16; 64],
}

impl WithTier for Positions<'_> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    scan.positions(self.mask, self.base, self.out)
  }
}

/// Membership by the parts a class was written with.
fn is_member<C: ClassSpec>(byte: u8) -> bool {
  C::CLASS.bytes().contains(&byte)
    || C::CLASS
      .ranges()
      .iter()
      .any(|&(lo, hi)| (lo..=hi).contains(&byte))
}

fn mask_of<C: ClassSpec>(block: &[u8; 64]) -> u64 {
  let bits = block.iter().enumerate();
  bits.fold(0, |mask, (i, &byte)| {
    mask | u64::from(is_member::<C>(byte)) << i
  })
}

/// Blocks in which, taken together, every byte value stands in every place: of
/// one value each, and with two kinds of neighbours. Miri gets a sample.
#[allow(
  clippy::vec_box,
  reason = "a read past a block's end has to leave its allocation, or the memory tools miss it"
)]
fn blocks() -> Vec<Box<[u8; 64]>> {
  let mut blocks = Vec::new();
  for start in (0..=255u8).step_by(if cfg!(miri) { 51 } else { 1 }) {
    for step in [0u8, 1, 37] {
      blocks.push(Box::new(std::array::from_fn(|i| {
        start.wrapping_add(step.wrapping_mul(i as u8))
      })));
    }
  }
  blocks
}

fn check_class<C: ClassSpec>(name: &str) {
  let tiers = tiers();
  for block in blocks() {
    let want = mask_of::<C>(&block);
    let halves = block.as_chunks::<32>().0;
    #[allow(
      clippy::vec_box,
      reason = "a read past a half's end has to leave its allocation, or the memory tools miss it"
    )]
    let halves: Vec<Box<[u8; 32]>> = halves.iter().map(|&half| Box::new(half)).collect();
    for &tier in &tiers {
      let got = tier.dispatch(Mask64::<C>(&block, PhantomData));
      assert_eq!(got, want, "{name} at {tier:?} in {block:x?}");

      for (half, want) in halves.iter().zip([want as u32, (want >> 32) as u32]) {
        let got = tier.dispatch(Mask32::<C>(half, PhantomData));
        assert_eq!(got, want, "{name} at {tier:?} in {half:x?}");
      }
    }
  }
}

macro_rules! classes {
  ($($name:ident: $bytes:expr, $ranges:expr;)+) => {
    $(
      struct $name;

      impl ClassSpec for $name {
        const CLASS: Class = match Class::new($bytes, $ranges) {
          Some(class) => class,
          None => panic!("a range has lo > hi"),
        };
      }
    )+

    #[test]
    fn a_mask_has_the_bits_of_its_class() {
      $(check_class::<$name>(stringify!($name));)+
    }
  };
}

// Cheap classes take compares at every tier, `FiveBytes` and the costlier ones
// nibble tables where the tier has a byte shuffle, and `NineRows` the second
// form of those tables. The others stand at the ends of the byte range.
classes! {
  OneByte: b":", &[];
  FourBytes: b" \t\r\n", &[];
  TwoRanges: b"", &[(b'a', b'z'), (b'0', b'9')];
  FiveBytes: b" \t,;\"", &[];
  Tchar: b"!#$%&'*+-.^_`|~", &[(b'0', b'9'), (b'A', b'Z'), (b'a', b'z')];
  FieldContent: b"\t", &[(b' ', b'~'), (0x80, 0xFF)];
  Overlapping: b"k", &[(b'a', b'm'), (b'h', b'z'), (b'j', b'p')];
  EightRows: b"\x00\x11\x22\x33\x44\x55\x66\x77", &[];
  NineRows: b"\x00\x11\x22\x33\x44\x55\x66\x77\x88", &[];
  LowEnd: b"", &[(0x00, 0x0F)];
  HighEnd: b"\x80", &[(0xF0, 0xFF)];
  Empty: b"", &[];
  Every: b"", &[(0x00, 0xFF)];
}

fn check_three<A: ClassSpec, B: ClassSpec, C: ClassSpec>() {
  let tiers = tiers();
  for block in blocks() {
    let want = [
      mask_of::<A>(&block),
      mask_of::<B>(&block),
      mask_of::<C>(&block),
    ];
    for &tier in &tiers {
      assert_eq!(
        tier.dispatch(ThreeMasks::<A, B, C>(&block, PhantomData)),
        want,
        "three masks at {tier:?} in {block:x?}"
      );
    }
  }
}

#[test]
fn three_masks_hold_each_class_at_every_tier() {
  check_three::<Empty, Every, HighEnd>();
  check_three::<OneByte, FourBytes, TwoRanges>();
  check_three::<FiveBytes, Tchar, FieldContent>();
  check_three::<Overlapping, EightRows, NineRows>();
  check_three::<HighEnd, LowEnd, Overlapping>();
  check_three::<NineRows, NineRows, NineRows>();
}

fn prefix_xor_oracle(mask: u64) -> u64 {
  let mut parity = 0;
  let mut answer = 0;
  for bit in 0..64 {
    parity ^= (mask >> bit) & 1;
    answer |= parity << bit;
  }
  answer
}

#[test]
fn prefix_xor_is_low_to_high_inclusive_parity() {
  let mut masks = vec![0, u64::MAX, 0x5555_5555_5555_5555, 0xaaaa_aaaa_aaaa_aaaa];
  for bit in 0..64 {
    masks.push(1u64 << bit);
    for other in (bit + 1..64).step_by(if cfg!(miri) { 11 } else { 1 }) {
      masks.push((1u64 << bit) | (1u64 << other));
    }
  }
  let mut state = 0x9e37_79b9_7f4a_7c15u64;
  for _ in 0..if cfg!(miri) { 20 } else { 5000 } {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    masks.push(state);
  }
  for tier in tiers() {
    for &mask in &masks {
      assert_eq!(
        tier.dispatch(PrefixXor(mask)),
        prefix_xor_oracle(mask),
        "{mask:#018x} at {tier:?}"
      );
    }
  }
}

fn check_positions(tier: Tier, mask: u64, base: u16) {
  const GUARD: u16 = 0xAAAA;
  let want: Vec<u16> = (0..64u16)
    .filter(|&bit| (mask >> bit) & 1 == 1)
    .map(|bit| base.wrapping_add(bit))
    .collect();

  let mut out = Box::new([GUARD; 64]);
  let count = tier.dispatch(Positions {
    mask,
    base,
    out: &mut out,
  });
  assert_eq!(out[..count], want, "{mask:#018x} + {base} at {tier:?}");

  // The slots around the table are not its own.
  let mut slots = [GUARD; 192];
  if let Some(out) = slots[64..].first_chunk_mut() {
    tier.dispatch(Positions { mask, base, out });
  }
  assert_eq!(slots[64..][..count], want);
  let mut around = slots[..64].iter().chain(&slots[128..]);
  assert!(
    around.all(|&slot| slot == GUARD),
    "{mask:#018x} + {base} at {tier:?} wrote around the table"
  );
}

#[test]
fn positions_are_the_set_bits_in_order() {
  // The last one wraps around within the block.
  const BASES: [u16; 4] = [0, 64, 0x3FC0, 0xFFE0];
  let mut masks = vec![0, u64::MAX];
  for low in (0..64).step_by(if cfg!(miri) { 21 } else { 1 }) {
    for high in low..64 {
      if cfg!(miri) && high % 7 != 0 {
        continue;
      }
      masks.push(1 << low | 1 << high);
      masks.push((u64::MAX >> (63 - high)) & (u64::MAX << low));
    }
  }
  let mut state = 0x9E37_79B9_7F4A_7C15u64;
  for _ in 0..if cfg!(miri) { 20 } else { 5000 } {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    let sparse = state & state.rotate_left(21);
    masks.extend([state, sparse, sparse & state.rotate_left(42)]);
  }
  for tier in tiers() {
    for (&mask, &base) in masks.iter().zip(BASES.iter().cycle()) {
      check_positions(tier, mask, base);
    }
  }
}

/// Every index of `C`'s bytes in a text's whole blocks.
struct Indices<'a, C>(&'a [u8], PhantomData<C>);

impl<C: ClassSpec> WithTier for Indices<'_, C> {
  type Output = Vec<u16>;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> Vec<u16> {
    let mut found = Vec::new();
    let mut out = [0; 64];
    let mut base = 0;
    for block in self.0.as_chunks::<64>().0 {
      let count = scan.positions(scan.class_mask::<C>(block), base, &mut out);
      found.extend(&out[..count]);
      base += 64;
    }
    found
  }
}

#[test]
fn both_steps_find_every_index_of_a_text() {
  fn check<C: ClassSpec>(text: &[u8]) {
    let want: Vec<u16> = (0u16..)
      .zip(text)
      .filter(|&(_, &byte)| is_member::<C>(byte))
      .map(|(at, _)| at)
      .collect();
    for tier in tiers() {
      let got = tier.dispatch(Indices::<C>(text, PhantomData));
      assert_eq!(got, want, "{tier:?}");
    }
  }

  let head = b"GET /index.html?q=1 HTTP/1.1\r\nHost: example.com\r\nAccept: */*\r\n\
    User-Agent: Mozilla/5.0 (X11; Linux x86_64)\r\nCookie: a=b; c=d; theme=dark\r\n\r\n";
  let text: Vec<u8> = head.iter().copied().cycle().take(64 * 16).collect();
  check::<OneByte>(&text);
  check::<FourBytes>(&text);
  check::<Tchar>(&text);
  check::<Every>(&text);
}
