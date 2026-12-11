//! A tier changes which kernels a scan runs, never its answer.
//!
//! A `Tier` proves which kernels a scan may enter, and nothing else. So each of
//! the 22 `*_with` scans has to answer at every tier this host can hold exactly
//! as it answers at `Tier::scalar()`. The tiers are the safe constructors,
//! `scalar`, `baseline`, `current` and, under `std`, `detect`; on x86_64 also
//! `assume_avx2` and `assume_avx512`, each taken only where
//! `is_x86_feature_detected!` confirms every feature its `# Safety` names; and
//! each of those lowered by `at_most` to every `TierKind`.
//!
//! The inputs are 0 to 130 bytes long, which reaches every tier's scalar
//! answer, its 16-, 32- or 64-byte chunk, the 2x-unrolled loops of the 16- and
//! 32-byte tiers, and the overlap tails after them; and 1000, 4096 and 4099
//! bytes long, which run every vector loop many times over, AVX-512's
//! 2x-unrolled ones included, and end it with and without a tail. A needle or
//! a class break sits at the first, the middle or the last byte, or nowhere.
//! Each input is an exact-size heap copy (`common::end_aligned`), so a read
//! past its end leaves the allocation, where miri, ASan and memcheck report it.
//! The needle sets are every shape a scan takes: `u8`, `[u8; 1]`, `[u8; 2]`,
//! `[u8; 8]`, `[u8; 9]`, `[u8; 15]`, `[u8; 16]`, `[u8; 32]`, and `&[u8]` of 0,
//! 3 and 40 bytes.
//!
//! Under miri the lengths shrink to the boundaries; `lengths` says why.
//!
//! Under `--cfg memspan_tier_probe`, the `probe` module also checks which
//! kernels the scans enter. The probe's counters belong to the whole process,
//! so every test here scans only while it holds `LOCK`: a scan on another
//! test's thread would otherwise move a count mid-test.

mod common;

use std::sync::{Mutex, MutexGuard, PoisonError};

use common::end_aligned;
use memspan::{Needles, Tier, TierKind};

/// Every `TierKind`, each handed to `at_most` as a ceiling.
const KINDS: [TierKind; 6] = [
  TierKind::Scalar,
  TierKind::Sse2,
  TierKind::Avx2,
  TierKind::Avx512,
  TierKind::Neon,
  TierKind::Simd128,
];

/// The fill of the needle scans' inputs. No needle set below holds it.
const FILLER: u8 = b'.';

/// A non-ASCII byte no needle set below holds, so only
/// `skip_until_or_non_ascii` stops at it.
const NON_ASCII: u8 = 0xE9;

/// The lengths under miri: each tier's scalar answer (0, 1, 15), a 16-byte
/// chunk with and without a tail (16, 17), and one byte past 32, 64 and 128
/// (33, 65, 129), so the vector loops run and end in an overlap tail. The SIMD
/// tiers miri runs here are the 16-byte ones, SSE2 and NEON, and 65 and 129
/// reach SSE2's 2x-unrolled loops.
const MIRI_LENGTHS: [usize; 8] = [0, 1, 15, 16, 17, 33, 65, 129];

/// The input lengths: 0 to 130, then 1000, 4096 and 4099.
///
/// Under miri only `MIRI_LENGTHS`, because miri reports undefined behaviour
/// the first time a path runs. The long inputs, and the lengths between the
/// boundaries, take the paths the boundaries already take, only more often.
/// The native run keeps them all, because an answer can go wrong at any
/// length.
fn lengths() -> Vec<usize> {
  if cfg!(miri) {
    MIRI_LENGTHS.to_vec()
  } else {
    (0..=130).chain([1000, 4096, 4099]).collect()
  }
}

/// Serializes the tests that scan; see the module doc.
static LOCK: Mutex<()> = Mutex::new(());

/// Takes `LOCK`, whether or not a test that held it has panicked.
fn lock() -> MutexGuard<'static, ()> {
  LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `Tier::detect()`, which exists only under `std`.
#[cfg(feature = "std")]
fn detected() -> Option<Tier> {
  Some(Tier::detect())
}

/// `Tier::detect()`, which exists only under `std`.
#[cfg(not(feature = "std"))]
fn detected() -> Option<Tier> {
  None
}

/// The tiers only an `unsafe` constructor makes: `assume_avx2` and
/// `assume_avx512`, each where this CPU has every feature its `# Safety`
/// names. The highest comes last.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
fn assumed() -> Vec<Tier> {
  use std::arch::is_x86_feature_detected;

  let mut tiers = Vec::new();
  if is_x86_feature_detected!("sse2") && is_x86_feature_detected!("avx2") {
    // SAFETY: `assume_avx2`'s `# Safety` names AVX2 and SSE2, and
    // `is_x86_feature_detected!` has just confirmed both on the CPU that runs
    // this test, which is the CPU that runs every scan the tier is handed to.
    tiers.push(unsafe { Tier::assume_avx2() });
  }
  if is_x86_feature_detected!("avx2")
    && is_x86_feature_detected!("avx512f")
    && is_x86_feature_detected!("avx512bw")
    && is_x86_feature_detected!("avx512vbmi2")
  {
    // SAFETY: `assume_avx512`'s `# Safety` names AVX2, AVX-512F, AVX-512BW and
    // AVX-512VBMI2, and `is_x86_feature_detected!` has just confirmed all four
    // on the CPU that runs this test, which is the CPU that runs every scan the
    // tier is handed to.
    tiers.push(unsafe { Tier::assume_avx512() });
  }
  tiers
}

/// Off x86_64 no tier needs an `unsafe` constructor.
#[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
fn assumed() -> Vec<Tier> {
  Vec::new()
}

/// Every tier this host can hold, each once: the safe constructors, the
/// assumed tiers this CPU proves, and each of those lowered to every kind.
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

/// What the six scans that take a needle set answer for one input.
#[derive(Debug, PartialEq, Eq)]
struct NeedleAnswers {
  skip_until: Option<usize>,
  skip_until_or_non_ascii: Option<usize>,
  skip_while: usize,
  count_matches: usize,
  find_last: Option<usize>,
  contains_any: bool,
}

/// The six needle scans, at `tier`.
fn needle_answers<Nd: Needles + Copy>(tier: Tier, input: &[u8], needles: Nd) -> NeedleAnswers {
  NeedleAnswers {
    skip_until: memspan::skip_until_with(tier, input, needles),
    skip_until_or_non_ascii: memspan::skip_until_or_non_ascii_with(tier, input, needles),
    skip_while: memspan::skip_while_with(tier, input, needles),
    count_matches: memspan::count_matches_with(tier, input, needles),
    find_last: memspan::find_last_with(tier, input, needles),
    contains_any: memspan::contains_any_with(tier, input, needles),
  }
}

/// The six needle scans, without a tier argument.
fn needle_originals<Nd: Needles + Copy>(input: &[u8], needles: Nd) -> NeedleAnswers {
  NeedleAnswers {
    skip_until: memspan::skip_until(input, needles),
    skip_until_or_non_ascii: memspan::skip_until_or_non_ascii(input, needles),
    skip_while: memspan::skip_while(input, needles),
    count_matches: memspan::count_matches(input, needles),
    find_last: memspan::find_last(input, needles),
    contains_any: memspan::contains_any(input, needles),
  }
}

/// The six answers, from plain scans over `set`, the needle set's bytes.
fn oracle(input: &[u8], set: &[u8]) -> NeedleAnswers {
  let hit = |byte: &u8| set.contains(byte);
  NeedleAnswers {
    skip_until: input.iter().position(hit),
    skip_until_or_non_ascii: input.iter().position(|byte| hit(byte) || !byte.is_ascii()),
    skip_while: input
      .iter()
      .position(|byte| !hit(byte))
      .unwrap_or(input.len()),
    count_matches: input.iter().filter(|&byte| hit(byte)).count(),
    find_last: input.iter().rposition(hit),
    contains_any: input.iter().any(hit),
  }
}

/// A check run over each needle set shape by `for_each_needle_set`.
trait NeedleCheck {
  /// Runs over one needle set: `needles` as the scans take it, and `set`, its
  /// bytes.
  fn run<Nd: Needles + Copy>(&mut self, shape: &str, needles: Nd, set: &[u8]);
}

/// The `&[u8]` needle sets: empty, short, and longer than any array below.
const SLICES: [&[u8]; 3] = [b"", b"xyz", b"abcdefghijklmnopqrstuvwxyz0123456789!#$%"];

/// Hands `check` a needle set of every shape the scans take. No set holds
/// `FILLER` or `NON_ASCII`, so an input holds exactly the needles placed in it.
fn for_each_needle_set(check: &mut impl NeedleCheck) {
  let one = b'"';
  check.run("u8", one, std::slice::from_ref(&one));
  let a1 = *b"\\";
  check.run("[u8; 1]", a1, &a1);
  let a2 = *b"\"\\";
  check.run("[u8; 2]", a2, &a2);
  let a8 = *b"\"\\{}[]()";
  check.run("[u8; 8]", a8, &a8);
  let a9 = *b"\"\\{}[]()\xff";
  check.run("[u8; 9]", a9, &a9);
  let a15 = *b"\"\\{}[]()<>;:,=+";
  check.run("[u8; 15]", a15, &a15);
  let a16 = *b"\"\\{}[]()<>;:,=+-";
  check.run("[u8; 16]", a16, &a16);
  let a32 = *b"ABCDEFGHIJKLMNOPQRSTUVWXYZ012345";
  check.run("[u8; 32]", a32, &a32);
  for set in SLICES {
    check.run("&[u8]", set, set);
  }
}

/// An input, as an exact-size heap copy, and what it holds where, for the
/// failure message.
struct Input {
  bytes: Box<[u8]>,
  what: &'static str,
  at: Option<usize>,
}

impl Input {
  fn new(bytes: &[u8], what: &'static str, at: Option<usize>) -> Input {
    Input {
      bytes: end_aligned(bytes, 0),
      what,
      at,
    }
  }
}

/// Where an input of `len` bytes gets its needle or its break: its first, its
/// middle and its last byte, each once, and then nowhere.
fn positions(len: usize) -> Vec<Option<usize>> {
  let mut positions = Vec::new();
  if let Some(last) = len.checked_sub(1) {
    for at in [0, len / 2, last] {
      if !positions.contains(&Some(at)) {
        positions.push(Some(at));
      }
    }
  }
  positions.push(None);
  positions
}

/// The inputs a needle set is scanned over at one length.
///
/// The fill holds no needle, so a needle at the first, the middle or the last
/// byte is the one every search finds, and one more input holds none. Another
/// holds a non-ASCII byte in the middle, which only `skip_until_or_non_ascii`
/// stops at. Then a run of needles, which `skip_while` walks, broken by the
/// fill at the same three places, and once unbroken. An empty set gets only
/// the inputs without a needle.
fn needle_inputs(set: &[u8], len: usize) -> Vec<Input> {
  let needle = |i: usize| set[i % set.len()];
  let mut inputs = Vec::new();
  for at in positions(len) {
    if at.is_some() && set.is_empty() {
      continue;
    }
    let mut bytes = vec![FILLER; len];
    if let Some(at) = at {
      bytes[at] = needle(at);
    }
    inputs.push(Input::new(&bytes, "needle at", at));
  }
  if len > 0 {
    let mut bytes = vec![FILLER; len];
    bytes[len / 2] = NON_ASCII;
    inputs.push(Input::new(&bytes, "non-ASCII byte at", Some(len / 2)));
  }
  if !set.is_empty() {
    for at in positions(len) {
      let mut bytes: Vec<u8> = (0..len).map(needle).collect();
      if let Some(at) = at {
        bytes[at] = FILLER;
      }
      inputs.push(Input::new(&bytes, "needle run broken at", at));
    }
  }
  inputs
}

/// A scan that returns the length of a prefix: one of the 15 ASCII classes, or
/// the bytes before the first newline.
struct PrefixScan {
  name: &'static str,
  with: fn(Tier, &[u8]) -> usize,
  original: fn(&[u8]) -> usize,
  /// Bytes the scan counts, cycled to fill an input.
  members: &'static [u8],
  /// A byte the scan stops at.
  stop: u8,
}

const fn prefix(
  name: &'static str,
  with: fn(Tier, &[u8]) -> usize,
  original: fn(&[u8]) -> usize,
  members: &'static [u8],
  stop: u8,
) -> PrefixScan {
  PrefixScan {
    name,
    with,
    original,
    members,
    stop,
  }
}

/// The prefix scans. Each stop byte is one away from a member, at the edge of a
/// range where the class has one, so a range check off by one would count it.
const PREFIX_SCANS: [PrefixScan; 16] = [
  prefix(
    "skip_binary",
    memspan::skip_binary_with,
    memspan::skip_binary,
    b"01",
    b'2',
  ),
  prefix(
    "skip_digits",
    memspan::skip_digits_with,
    memspan::skip_digits,
    b"0123456789",
    b':',
  ),
  prefix(
    "skip_hex_digits",
    memspan::skip_hex_digits_with,
    memspan::skip_hex_digits,
    b"0123456789abcdefABCDEF",
    b'g',
  ),
  prefix(
    "skip_octal_digits",
    memspan::skip_octal_digits_with,
    memspan::skip_octal_digits,
    b"01234567",
    b'8',
  ),
  prefix(
    "skip_whitespace",
    memspan::skip_whitespace_with,
    memspan::skip_whitespace,
    b" \t\n\r",
    b'\x0c',
  ),
  prefix(
    "skip_alpha",
    memspan::skip_alpha_with,
    memspan::skip_alpha,
    b"azAZ",
    b'@',
  ),
  prefix(
    "skip_alphanumeric",
    memspan::skip_alphanumeric_with,
    memspan::skip_alphanumeric,
    b"az09AZ",
    b'/',
  ),
  prefix(
    "skip_ident_start",
    memspan::skip_ident_start_with,
    memspan::skip_ident_start,
    b"_azAZ",
    b'`',
  ),
  prefix(
    "skip_ident",
    memspan::skip_ident_with,
    memspan::skip_ident,
    b"_az09AZ",
    b'{',
  ),
  prefix(
    "skip_lower",
    memspan::skip_lower_with,
    memspan::skip_lower,
    b"az",
    b'`',
  ),
  prefix(
    "skip_upper",
    memspan::skip_upper_with,
    memspan::skip_upper,
    b"AZ",
    b'[',
  ),
  prefix(
    "skip_ascii",
    memspan::skip_ascii_with,
    memspan::skip_ascii,
    b"\x00 ~\x7f",
    0x80,
  ),
  prefix(
    "skip_non_ascii",
    memspan::skip_non_ascii_with,
    memspan::skip_non_ascii,
    b"\x80\xc3\xff",
    0x7F,
  ),
  prefix(
    "skip_ascii_graphic",
    memspan::skip_ascii_graphic_with,
    memspan::skip_ascii_graphic,
    b"!~a",
    b' ',
  ),
  prefix(
    "skip_ascii_control",
    memspan::skip_ascii_control_with,
    memspan::skip_ascii_control,
    b"\x00\x1f\x7f",
    b' ',
  ),
  prefix(
    "skip_until_newline",
    memspan::skip_until_newline_with,
    memspan::skip_until_newline,
    b"ab \t\r",
    b'\n',
  ),
];

/// `len` bytes of `scan`'s members, with its stop byte at `stop_at`.
fn prefix_input(scan: &PrefixScan, len: usize, stop_at: Option<usize>) -> Box<[u8]> {
  let mut bytes: Vec<u8> = (0..len)
    .map(|i| scan.members[i % scan.members.len()])
    .collect();
  if let Some(at) = stop_at {
    bytes[at] = scan.stop;
  }
  end_aligned(&bytes, 0)
}

/// Holds each needle scan at every tier to its answer at `Tier::scalar()`, and
/// that answer to the oracle.
struct EveryTier<'a> {
  /// Every tier this host can hold but `Tier::scalar()`.
  tiers: &'a [Tier],
  lengths: &'a [usize],
  inputs: usize,
}

impl NeedleCheck for EveryTier<'_> {
  fn run<Nd: Needles + Copy>(&mut self, shape: &str, needles: Nd, set: &[u8]) {
    let n = set.len();
    for &len in self.lengths {
      for input in needle_inputs(set, len) {
        let bytes: &[u8] = &input.bytes;
        let (what, at) = (input.what, input.at);
        let scalar = needle_answers(Tier::scalar(), bytes, needles);
        assert_eq!(
          scalar,
          oracle(bytes, set),
          "{shape} of {n} needles at Tier::scalar(), len {len}, {what} {at:?}"
        );
        for &tier in self.tiers {
          assert_eq!(
            needle_answers(tier, bytes, needles),
            scalar,
            "{shape} of {n} needles at {tier:?}, len {len}, {what} {at:?}"
          );
        }
        self.inputs += 1;
      }
    }
  }
}

/// Each of the 22 `*_with` scans answers at every tier this host can hold as
/// it answers at `Tier::scalar()`, and that answer is the plain scan's.
#[test]
fn every_tier_answers_as_the_scalar_tier() {
  let _guard = lock();
  let others: Vec<Tier> = tiers()
    .into_iter()
    .filter(|&tier| tier != Tier::scalar())
    .collect();
  let lengths = lengths();

  let mut needles = EveryTier {
    tiers: &others,
    lengths: &lengths,
    inputs: 0,
  };
  for_each_needle_set(&mut needles);

  let mut prefix_inputs = 0usize;
  for scan in &PREFIX_SCANS {
    let name = scan.name;
    for &len in &lengths {
      for at in positions(len) {
        let input = prefix_input(scan, len, at);
        let scalar = (scan.with)(Tier::scalar(), &input);
        assert_eq!(
          scalar,
          at.unwrap_or(len),
          "{name}_with at Tier::scalar(), len {len}, stop at {at:?}"
        );
        for &tier in &others {
          assert_eq!(
            (scan.with)(tier, &input),
            scalar,
            "{name}_with at {tier:?}, len {len}, stop at {at:?}"
          );
        }
        prefix_inputs += 1;
      }
    }
  }

  println!(
    "{} needle inputs and {prefix_inputs} prefix inputs, at Tier::scalar() and at {others:?}",
    needles.inputs
  );
  assert!(
    needles.inputs > 0 && prefix_inputs > 0,
    "the sweep checked nothing"
  );
}

/// Holds each needle scan without a tier argument to its `*_with` twin at one
/// tier.
struct AtTier<'a> {
  tier: Tier,
  lengths: &'a [usize],
  inputs: usize,
}

impl NeedleCheck for AtTier<'_> {
  fn run<Nd: Needles + Copy>(&mut self, shape: &str, needles: Nd, set: &[u8]) {
    let (tier, n) = (self.tier, set.len());
    for &len in self.lengths {
      for input in needle_inputs(set, len) {
        let bytes: &[u8] = &input.bytes;
        let (what, at) = (input.what, input.at);
        assert_eq!(
          needle_originals(bytes, needles),
          needle_answers(tier, bytes, needles),
          "{shape} of {n} needles, without a tier and at {tier:?}, len {len}, {what} {at:?}"
        );
        self.inputs += 1;
      }
    }
  }
}

/// Each scan without a tier argument answers as its `*_with` twin does at
/// `Tier::current()`, on the same inputs.
///
/// Every tier gives the same answer, so this cannot see which tier ran. Under
/// `--cfg memspan_tier_probe`,
/// `probe::each_original_enters_its_twins_kernels_at_the_current_tier`
/// compares the kernels each one enters.
#[test]
fn each_original_answers_as_its_twin_at_the_current_tier() {
  let _guard = lock();
  let current = Tier::current();
  let lengths = lengths();

  let mut needles = AtTier {
    tier: current,
    lengths: &lengths,
    inputs: 0,
  };
  for_each_needle_set(&mut needles);

  let mut prefix_inputs = 0usize;
  for scan in &PREFIX_SCANS {
    let name = scan.name;
    for &len in &lengths {
      for at in positions(len) {
        let input = prefix_input(scan, len, at);
        assert_eq!(
          (scan.original)(&input),
          (scan.with)(current, &input),
          "{name} against {name}_with at {current:?}, len {len}, stop at {at:?}"
        );
        prefix_inputs += 1;
      }
    }
  }

  println!(
    "{} needle inputs and {prefix_inputs} prefix inputs, at {current:?}",
    needles.inputs
  );
  assert!(
    needles.inputs > 0 && prefix_inputs > 0,
    "the sweep checked nothing"
  );
}

/// Under `--cfg memspan_tier_probe`, which counts the kernels each dispatch
/// tier enters: a scan enters the kernels of the tier it is handed. Modelled
/// on `tests/tier_probe.rs`.
#[cfg(memspan_tier_probe)]
mod probe {
  use std::hint::black_box;

  use memspan::{
    __tier_probe::{self, TIERS, Tier as Counter},
    Tier,
  };

  use super::{
    FILLER, PREFIX_SCANS, end_aligned, lock, needle_answers, needle_originals, prefix_input,
  };

  /// Long enough for every tier's vector loop, its 2x-unrolled stride and its
  /// tail.
  const LEN: usize = 4096;

  /// The kernels each dispatch tier entered while `scans` ran, with no other
  /// test scanning.
  fn kernels_entered(scans: impl FnOnce()) -> [usize; TIERS] {
    let _guard = lock();
    __tier_probe::reset();
    scans();
    __tier_probe::snapshot()
  }

  /// Every `*_with` scan at `tier`, each over `LEN` bytes it walks to the end:
  /// the needle scans over the fill, which holds no needle, and over a run of
  /// needles, and each prefix scan over its members.
  fn every_scan(tier: Tier) {
    let fill = end_aligned(&[FILLER; LEN], 0);
    let run = end_aligned(&[b'"'; LEN], 0);
    let slice: &[u8] = b"\"\\{";
    for input in [&fill, &run] {
      black_box(needle_answers(tier, input, b'"'));
      black_box(needle_answers(tier, input, *b"\"\\"));
      black_box(needle_answers(tier, input, slice));
    }
    for scan in &PREFIX_SCANS {
      black_box((scan.with)(tier, &prefix_input(scan, LEN, None)));
    }
  }

  /// Prints each dispatch tier's count, for the job log.
  fn report(what: &str, entered: &[usize; TIERS]) {
    println!("kernels entered {what}:");
    for counter in Counter::ALL {
      println!("  {:>7}  {}", counter.name(), entered[counter as usize]);
    }
  }

  /// `*_with(Tier::scalar(), ..)` enters scalar kernels only, on every target.
  #[test]
  fn the_scalar_tier_enters_only_scalar_kernels() {
    let entered = kernels_entered(|| every_scan(Tier::scalar()));
    report("at Tier::scalar()", &entered);
    assert!(
      entered[Counter::Scalar as usize] > 0,
      "no scan at Tier::scalar() entered a scalar kernel, so the probe counted nothing"
    );
    for counter in Counter::ALL {
      if counter != Counter::Scalar {
        let count = entered[counter as usize];
        assert_eq!(
          count,
          0,
          "Tier::scalar() entered {count} {} kernel(s)",
          counter.name()
        );
      }
    }
  }

  /// On x86_64, a tier lowered with `at_most(TierKind::Sse2)` enters SSE2
  /// kernels and no wider ones.
  ///
  /// It lowers the highest tier this host holds, an assumed one where the CPU
  /// proves it, so on an AVX2 or AVX-512 host a lowering that kept the wider
  /// tier would enter its kernels.
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  #[test]
  fn a_tier_lowered_to_sse2_enters_sse2_kernels_and_no_wider_ones() {
    use memspan::TierKind;

    let start = super::assumed()
      .last()
      .copied()
      .unwrap_or_else(Tier::current);
    let lowered = start.at_most(TierKind::Sse2);
    if lowered.kind() != TierKind::Sse2 {
      // Only a build pinned below SSE2, on a CPU without AVX2, holds no tier
      // that covers SSE2, and then there is nothing to lower.
      let pinned = cfg!(memspan_force_scalar) || cfg!(memspan_disable_sse2);
      if !pinned {
        panic!("{start:?} lowered to {lowered:?}, though no cfg pins this build below SSE2");
      }
      println!("no tier this build and CPU hold covers SSE2: {start:?} stays {lowered:?}");
      return;
    }

    let entered = kernels_entered(|| every_scan(lowered));
    report(&format!("at {start:?} lowered to SSE2"), &entered);
    assert!(
      entered[Counter::Sse2 as usize] > 0,
      "no scan at {start:?} lowered to SSE2 entered an SSE2 kernel"
    );
    for counter in [
      Counter::Avx2,
      Counter::Avx512,
      Counter::Neon,
      Counter::Simd128,
    ] {
      let count = entered[counter as usize];
      assert_eq!(
        count,
        0,
        "{start:?} lowered to SSE2 entered {count} {} kernel(s)",
        counter.name()
      );
    }
  }

  /// Each scan without a tier argument enters exactly the kernels its `*_with`
  /// twin enters at `Tier::current()`. This is what the answers cannot show,
  /// since every tier answers alike.
  #[test]
  fn each_original_enters_its_twins_kernels_at_the_current_tier() {
    let current = Tier::current();
    let fill = end_aligned(&[FILLER; LEN], 0);
    let run = end_aligned(&[b'"'; LEN], 0);
    let needles = *b"\"\\";
    for (what, input) in [("the fill", &fill), ("a run of needles", &run)] {
      let original = kernels_entered(|| {
        black_box(needle_originals(input, needles));
      });
      let twin = kernels_entered(|| {
        black_box(needle_answers(current, input, needles));
      });
      assert_eq!(
        original, twin,
        "the needle scans over {what}, without a tier and at {current:?}"
      );
    }
    for scan in &PREFIX_SCANS {
      let name = scan.name;
      let input = prefix_input(scan, LEN, None);
      let original = kernels_entered(|| {
        black_box((scan.original)(&input));
      });
      let twin = kernels_entered(|| {
        black_box((scan.with)(current, &input));
      });
      assert_eq!(original, twin, "{name} against {name}_with at {current:?}");
    }
  }
}
