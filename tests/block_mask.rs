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

struct Cost25;
impl ClassSpec for Cost25 {
  const CLASS: Class = match Class::new(b"abcdefghijklmnopqrstuvwxy", &[]) {
    Some(class) => class,
    None => panic!("invalid Cost25"),
  };
}

fn check_unaligned_class<C: ClassSpec>(name: &str, tiers: &[Tier], offsets: &[usize]) {
  let sample: [u8; 64] = std::array::from_fn(|i| (i as u8).wrapping_mul(37).wrapping_add(5));
  let want64 = mask_of::<C>(&sample);
  let want32_lo = want64 as u32;
  let want32_hi = (want64 >> 32) as u32;

  for &offset in offsets {
    // End-aligned heap slice with poisoned bytes before `offset`.
    let mut buf64 = vec![0xFFu8; offset + 64].into_boxed_slice();
    for (i, slot) in buf64[..offset].iter_mut().enumerate() {
      *slot = [0x00, 0xFF, b':', b'a'][i % 4];
    }
    buf64[offset..].copy_from_slice(&sample);
    let block64 = buf64[offset..].first_chunk::<64>().unwrap();

    let mut buf32_lo = vec![0xFFu8; offset + 32].into_boxed_slice();
    buf32_lo[offset..].copy_from_slice(&sample[..32]);
    let block32_lo = buf32_lo[offset..].first_chunk::<32>().unwrap();

    let mut buf32_hi = vec![0x00u8; offset + 32].into_boxed_slice();
    buf32_hi[offset..].copy_from_slice(&sample[32..]);
    let block32_hi = buf32_hi[offset..].first_chunk::<32>().unwrap();

    for &tier in tiers {
      assert_eq!(
        tier.dispatch(Mask64::<C>(block64, PhantomData)),
        want64,
        "{name} class_mask unaligned offset={offset} at {tier:?}"
      );
      assert_eq!(
        tier.dispatch(Mask32::<C>(block32_lo, PhantomData)),
        want32_lo,
        "{name} class_mask_32 lo unaligned offset={offset} at {tier:?}"
      );
      assert_eq!(
        tier.dispatch(Mask32::<C>(block32_hi, PhantomData)),
        want32_hi,
        "{name} class_mask_32 hi unaligned offset={offset} at {tier:?}"
      );
    }
  }
}

#[test]
fn unaligned_class_masks_with_poisoned_prefix() {
  let tiers = tiers();
  let offsets: Vec<usize> = if cfg!(miri) {
    vec![0, 1, 3, 7, 15, 16, 31, 32, 63]
  } else {
    (0..64).collect()
  };
  check_unaligned_class::<OneByte>("OneByte", &tiers, &offsets);
  check_unaligned_class::<FourBytes>("FourBytes", &tiers, &offsets);
  check_unaligned_class::<Tchar>("Tchar", &tiers, &offsets);
  check_unaligned_class::<EightRows>("EightRows", &tiers, &offsets);
  check_unaligned_class::<NineRows>("NineRows", &tiers, &offsets);
  check_unaligned_class::<Cost25>("Cost25", &tiers, &offsets);
  check_unaligned_class::<Empty>("Empty", &tiers, &offsets);
  check_unaligned_class::<Every>("Every", &tiers, &offsets);
}

#[test]
fn unaligned_positions_count_seams_and_base_wraparound() {
  const GUARD: u16 = 0xBEEF;
  const COUNTS: [u32; 14] = [0, 1, 5, 6, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64];
  const BASES: [u16; 6] = [0, 64, 0xFFC0, 0xFFE0, 0xFFF0, 0xFFFF];

  let tiers = tiers();
  let offsets: Vec<usize> = if cfg!(miri) {
    vec![0, 1, 3, 7, 8, 15, 16, 31, 32]
  } else {
    (0..=32).collect()
  };

  let mut seam_masks = Vec::new();
  for count in COUNTS {
    let low_mask = if count == 64 {
      u64::MAX
    } else {
      (1u64 << count) - 1
    };
    seam_masks.push(low_mask);
    if count > 0 && count < 64 {
      // High-packed and spread-out masks with the exact same popcount.
      seam_masks.push(low_mask << (64 - count));
      let mut spread = 0u64;
      let mut bit = 0u32;
      let mut remaining = count;
      while remaining > 0 {
        spread |= 1u64 << (bit % 64);
        bit += 5;
        while (spread >> (bit % 64)) & 1 != 0 && remaining > 1 {
          bit += 1;
        }
        remaining -= 1;
      }
      seam_masks.push(spread);
    }
  }
  seam_masks.sort_unstable();
  seam_masks.dedup();

  let mut slots = Box::new([GUARD; 128]);
  for &tier in &tiers {
    // Every count seam at every unaligned `u16` offset (including odd element
    // offsets, which are only 2-byte aligned and exercise unaligned vector stores).
    for &offset in &offsets {
      for (idx, &mask) in seam_masks.iter().enumerate() {
        let base = BASES[idx % BASES.len()];
        let want: Vec<u16> = (0..64u16)
          .filter(|&bit| (mask >> bit) & 1 == 1)
          .map(|bit| base.wrapping_add(bit))
          .collect();

        slots.fill(GUARD);
        let out = slots[offset..].first_chunk_mut::<64>().unwrap();
        let got = tier.dispatch(Positions { mask, base, out });
        assert_eq!(
          got,
          want.len(),
          "count mismatch mask={mask:#018x} base={base:#06x} off={offset} tier={tier:?}"
        );
        assert_eq!(
          &slots[offset..offset + got],
          want.as_slice(),
          "positions mismatch mask={mask:#018x} base={base:#06x} off={offset} tier={tier:?}"
        );
        assert!(
          slots[..offset]
            .iter()
            .chain(&slots[offset + 64..])
            .all(|&slot| slot == GUARD),
          "guard overwritten mask={mask:#018x} base={base:#06x} off={offset} tier={tier:?}"
        );
      }
    }

    // Explicit `base` wraparound across every boundary count at unaligned offset 1.
    for &base in &BASES {
      for count in [0u32, 1, 6, 7, 16, 17, 63, 64] {
        let mask = if count == 64 {
          u64::MAX
        } else {
          (1u64 << count) - 1
        };
        let want: Vec<u16> = (0..64u16)
          .filter(|&bit| (mask >> bit) & 1 == 1)
          .map(|bit| base.wrapping_add(bit))
          .collect();
        slots.fill(GUARD);
        let out = slots[1..].first_chunk_mut::<64>().unwrap();
        let got = tier.dispatch(Positions { mask, base, out });
        assert_eq!(got, want.len());
        assert_eq!(
          &slots[1..1 + got],
          want.as_slice(),
          "wraparound mismatch count={count} base={base:#06x} tier={tier:?}"
        );
        assert!(
          slots[..1].iter().chain(&slots[65..]).all(|&s| s == GUARD),
          "guard overwritten wraparound count={count} base={base:#06x} tier={tier:?}"
        );
      }
    }
  }
}
