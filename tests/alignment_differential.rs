//! Scans from every start offset in a vector, against a definition written
//! here.
//!
//! A vector kernel takes a long input in parts: the bytes up to an aligned
//! address, a loop unrolled over aligned blocks, and a tail that may overlap
//! the block before it. Where one part ends and the next begins depends on the
//! address the input starts at, so a wrong hand-off shows only from some start
//! offsets, and only on an input long enough to reach the loop. This sweeps
//! both, for the needle scans, `skip_until_or_non_ascii`, `skip_ascii`,
//! `skip_non_ascii` and the class scans (table lookups included), each as the
//! free `*_with` scan and as the `Scanner` method, at the scalar tier and every
//! tier this CPU has.
//!
//! Each input ends where its heap allocation ends, so Miri and AddressSanitizer
//! see a read past it. The bytes in front of it are the ones that would change
//! the answer if a kernel took them into account: non-members for a scan of the
//! leading run of members, and members for the others.
//!
//! A case is one scan of one input, checked at every tier. There are 223,164 of
//! them: 122,940 on the lengths around the chunk and loop boundaries, from five
//! start offsets, and 100,224 on three long lengths, from every start offset
//! from 0 to 63. Under Miri there are 7,236, from three start offsets.

use memspan::{Class, ClassSpec, Scanner, Tier, TierKind, WithTier};

/// The answer of a scan that found nothing.
const NONE: usize = usize::MAX;
const N2: [u8; 2] = *b"ab";
const N4: [u8; 4] = *b"\"\\\r\n";
const N9: [u8; 9] = *b"abcdefghi";

/// Nine distinct high-nibble rows: the `Universal` table form.
struct Nine;

impl ClassSpec for Nine {
  const CLASS: Class =
    match Class::new(&[0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88], &[]) {
      Some(class) => class,
      None => panic!("no ranges"),
    };
}

#[derive(Clone, Copy, Debug)]
enum Op {
  Until1,
  Until4,
  Until9,
  UntilSlice4,
  OrNonAscii4,
  While2,
  While9,
  WhileSlice2,
  Count2,
  Last2,
  Tchar,
  Field,
  Ascii,
  NonAscii,
  Digits,
  Ident,
  NineWhile,
  NineUntil,
}

const OPS: [Op; 18] = [
  Op::Until1,
  Op::Until4,
  Op::Until9,
  Op::UntilSlice4,
  Op::OrNonAscii4,
  Op::While2,
  Op::While9,
  Op::WhileSlice2,
  Op::Count2,
  Op::Last2,
  Op::Tchar,
  Op::Field,
  Op::Ascii,
  Op::NonAscii,
  Op::Digits,
  Op::Ident,
  Op::NineWhile,
  Op::NineUntil,
];

/// What a scan answers with.
#[derive(Clone, Copy)]
enum Shape {
  /// The first member's index.
  Until,
  /// The length of the leading run of members.
  While,
  /// The number of members.
  Count,
  /// The last member's index.
  Last,
}

fn shape(op: Op) -> Shape {
  match op {
    Op::Until1 | Op::Until4 | Op::Until9 | Op::UntilSlice4 | Op::OrNonAscii4 | Op::NineUntil => {
      Shape::Until
    }
    Op::Count2 => Shape::Count,
    Op::Last2 => Shape::Last,
    _ => Shape::While,
  }
}

/// The definition of each scan's byte set, written here and nowhere in memspan.
fn member(op: Op, b: u8) -> bool {
  match op {
    Op::Until1 => b == b'"',
    Op::Until4 | Op::UntilSlice4 => N4.contains(&b),
    Op::Until9 | Op::While9 => N9.contains(&b),
    Op::OrNonAscii4 => b >= 0x80 || N4.contains(&b),
    Op::While2 | Op::WhileSlice2 | Op::Count2 | Op::Last2 => N2.contains(&b),
    Op::Tchar => b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b),
    Op::Field => b == b'\t' || (0x20..=0x7E).contains(&b) || b >= 0x80,
    Op::Ascii => b < 0x80,
    Op::NonAscii => b >= 0x80,
    Op::Digits => b.is_ascii_digit(),
    Op::Ident => b.is_ascii_alphanumeric() || b == b'_',
    Op::NineWhile | Op::NineUntil => {
      matches!(
        b,
        0x00 | 0x11 | 0x22 | 0x33 | 0x44 | 0x55 | 0x66 | 0x77 | 0x88
      )
    }
  }
}

/// The definition's answer for `op` over `input`. `members` is [`member`] for
/// every byte, tabled so that a debug build does not call it byte by byte.
fn oracle(op: Op, members: &[bool; 256], input: &[u8]) -> usize {
  let holds = |byte: &u8| members[usize::from(*byte)];
  match shape(op) {
    Shape::Until => input.iter().position(holds).unwrap_or(NONE),
    Shape::While => input
      .iter()
      .position(|byte| !holds(byte))
      .unwrap_or(input.len()),
    Shape::Count => input.iter().filter(|&byte| holds(byte)).count(),
    Shape::Last => input.iter().rposition(holds).unwrap_or(NONE),
  }
}

fn some(found: Option<usize>) -> usize {
  found.unwrap_or(NONE)
}

/// `op` through the free `*_with` scans.
fn free(op: Op, tier: Tier, i: &[u8]) -> usize {
  match op {
    Op::Until1 => some(memspan::skip_until_with(tier, i, b'"')),
    Op::Until4 => some(memspan::skip_until_with(tier, i, N4)),
    Op::Until9 => some(memspan::skip_until_with(tier, i, N9)),
    Op::UntilSlice4 => some(memspan::skip_until_with(tier, i, &N4[..])),
    Op::OrNonAscii4 => some(memspan::skip_until_or_non_ascii_with(tier, i, N4)),
    Op::While2 => memspan::skip_while_with(tier, i, N2),
    Op::While9 => memspan::skip_while_with(tier, i, N9),
    Op::WhileSlice2 => memspan::skip_while_with(tier, i, &N2[..]),
    Op::Count2 => memspan::count_matches_with(tier, i, N2),
    Op::Last2 => some(memspan::find_last_with(tier, i, N2)),
    Op::Tchar => memspan::skip_tchar_with(tier, i),
    Op::Field => memspan::skip_field_content_with(tier, i),
    Op::Ascii => memspan::skip_ascii_with(tier, i),
    Op::NonAscii => memspan::skip_non_ascii_with(tier, i),
    Op::Digits => memspan::skip_digits_with(tier, i),
    Op::Ident => memspan::skip_ident_with(tier, i),
    Op::NineWhile => memspan::skip_while_class_with::<Nine>(tier, i),
    Op::NineUntil => some(memspan::skip_until_class_with::<Nine>(tier, i)),
  }
}

/// The same scans through the enter-once `Scanner`, all behind one `WithTier`.
///
/// So are [`free`]'s in one function. In a debug build that is also a check of
/// the stack: a kernel that inlined there would keep its locals in this one
/// frame, and 18 of them outgrow a test thread's stack.
struct Scoped<'a>(Op, &'a [u8]);

impl WithTier for Scoped<'_> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, s: S) -> usize {
    let i = self.1;
    match self.0 {
      Op::Until1 => some(s.skip_until(i, b'"')),
      Op::Until4 => some(s.skip_until(i, N4)),
      Op::Until9 => some(s.skip_until(i, N9)),
      Op::UntilSlice4 => some(s.skip_until(i, &N4[..])),
      Op::OrNonAscii4 => some(s.skip_until_or_non_ascii(i, N4)),
      Op::While2 => s.skip_while(i, N2),
      Op::While9 => s.skip_while(i, N9),
      Op::WhileSlice2 => s.skip_while(i, &N2[..]),
      Op::Count2 => s.count_matches(i, N2),
      Op::Last2 => some(s.find_last(i, N2)),
      Op::Tchar => s.skip_tchar(i),
      Op::Field => s.skip_field_content(i),
      Op::Ascii => s.skip_ascii(i),
      Op::NonAscii => s.skip_non_ascii(i),
      Op::Digits => s.skip_digits(i),
      Op::Ident => s.skip_ident(i),
      Op::NineWhile => s.skip_while_class::<Nine>(i),
      Op::NineUntil => some(s.skip_until_class::<Nine>(i)),
    }
  }
}

/// The scalar tier, and every tier at or below the one this CPU detects.
fn tiers() -> Vec<Tier> {
  let current = Tier::current();
  let mut out = vec![Tier::scalar()];
  for kind in [
    TierKind::Sse2,
    TierKind::Avx2,
    TierKind::Avx512,
    TierKind::Neon,
    TierKind::Simd128,
  ] {
    let lowered = current.at_most(kind);
    if lowered.kind() == kind && !out.contains(&lowered) {
      out.push(lowered);
    }
  }
  out
}

/// Holds both ways of running `op` over `input` to the definition at every
/// tier.
fn check(
  op: Op,
  members: &[bool; 256],
  tiers: &[Tier],
  input: &[u8],
  what: core::fmt::Arguments<'_>,
) {
  let want = oracle(op, members, input);
  for &tier in tiers {
    assert_eq!(
      free(op, tier, input),
      want,
      "{op:?}, free scan, tier {:?}, {what}",
      tier.kind()
    );
    assert_eq!(
      tier.dispatch(Scoped(op, input)),
      want,
      "{op:?}, Scanner, tier {:?}, {what}",
      tier.kind()
    );
  }
}

/// Some input lengths, the offsets into its allocation an input starts at, and
/// the indices in it at which the sweep changes a byte.
struct Schedule {
  lens: &'static [usize],
  offsets: Vec<usize>,
  places: fn(usize) -> Vec<usize>,
}

/// The sweep's two schedules, sized so that a debug build stays quick under an
/// emulator; under Miri, one shorter schedule.
fn schedules() -> Vec<Schedule> {
  if cfg!(miri) {
    return vec![Schedule {
      lens: &[0, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129, 257, 530],
      offsets: vec![1, 15, 63],
      places: ends_and_middle,
    }];
  }
  vec![
    // Both sides of each chunk and loop boundary, and of the lengths past which a
    // `Scanner` hands over to a kernel.
    Schedule {
      lens: &[
        0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513,
        1023, 1024, 1025, 1056, 1088, 1089,
      ],
      offsets: vec![0, 1, 15, 31, 63],
      places: near_boundaries,
    },
    // Every start offset, on inputs that reach each kernel's unrolled loop.
    Schedule {
      lens: &[259, 530, 1040],
      offsets: (0..64).collect(),
      places: in_long_loops,
    },
  ]
}

/// The indices of `from_start`, and those `from_end` bytes before the end, that
/// lie in an input of `len` bytes, each once.
fn within(len: usize, from_start: &[usize], from_end: &[usize]) -> Vec<usize> {
  let from_end = from_end.iter().filter_map(|&back| len.checked_sub(back));
  let mut out = Vec::new();
  for place in from_start.iter().copied().chain(from_end) {
    if place < len && !out.contains(&place) {
      out.push(place);
    }
  }
  out
}

/// Every index of a short input, else those next to a boundary, counted from
/// the start and from the end.
fn near_boundaries(len: usize) -> Vec<usize> {
  if len <= 34 {
    return (0..len).collect();
  }
  within(
    len,
    &[0, 1, 15, 16, 31, 32, 63, 64, 127, 128, 255, 256, 511, 512],
    &[1, 2, 16, 17, 33, 65],
  )
}

/// In the unaligned head, in each vector of an unrolled block, and in the tail.
fn in_long_loops(len: usize) -> Vec<usize> {
  within(len, &[0, 65, 129, 200, 320, 384, 448], &[1, 17, 65])
}

/// The first, middle and last index.
fn ends_and_middle(len: usize) -> Vec<usize> {
  within(len, &[0, len / 2], &[1])
}

#[test]
fn scans_agree_with_their_definitions_from_every_start_offset() {
  let tiers = tiers();
  let schedules = schedules();
  for &op in &OPS {
    let members: [bool; 256] = core::array::from_fn(|byte| member(op, byte as u8));
    let hit = (0..=u8::MAX).rev().find(|&b| member(op, b)).unwrap();
    let miss = (0..=u8::MAX).rev().find(|&b| !member(op, b)).unwrap();
    let front = match shape(op) {
      Shape::While => miss,
      Shape::Until | Shape::Count | Shape::Last => hit,
    };
    for schedule in &schedules {
      for &len in schedule.lens {
        let places = (schedule.places)(len);
        for &off in &schedule.offsets {
          let mut backing = vec![miss; off + len].into_boxed_slice();
          backing[..off].fill(front);
          check(
            op,
            &members,
            &tiers,
            &backing[off..],
            format_args!("len {len}, offset {off}, no member"),
          );
          for &p in &places {
            backing[off + p] = hit;
            check(
              op,
              &members,
              &tiers,
              &backing[off..],
              format_args!("len {len}, offset {off}, one member at {p}"),
            );
            backing[off + p..].fill(hit);
            check(
              op,
              &members,
              &tiers,
              &backing[off..],
              format_args!("len {len}, offset {off}, members from {p}"),
            );
            backing[off..].fill(miss);
          }
          backing[off..].fill(hit);
          check(
            op,
            &members,
            &tiers,
            &backing[off..],
            format_args!("len {len}, offset {off}, all members"),
          );
          for &p in &places {
            backing[off + p] = miss;
            check(
              op,
              &members,
              &tiers,
              &backing[off..],
              format_args!("len {len}, offset {off}, one non-member at {p}"),
            );
            backing[off + p] = hit;
          }
        }
      }
    }
  }
}
