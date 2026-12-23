//! A tier changes which kernels a scan runs, never its answer.
//!
//! A `Tier` proves which kernels a scan may enter, and nothing else. So each of
//! the 26 `*_with` scans has to answer at every tier this host can hold exactly
//! as it answers at `Tier::scalar()`. The tiers are the safe constructors,
//! `scalar`, `baseline`, `current` and, under `std`, `detect`; on x86_64 also
//! `assume_x86_64_v3` and `assume_ice_lake`, each taken only where
//! `is_x86_feature_detected!` confirms every feature its `# Safety` names; and
//! each of those lowered by `at_most` to every `TierKind`.
//!
//! On x86_64 the two sets those `# Safety` sections name, 18 and 34 features,
//! are written out by hand here rather than taken from `src/tier.rs`. They are
//! the independent reading of the CPU that the assumed tiers rest on, and that
//! `Tier::detect` is held to.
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
//! The four class scans take a class rather than needles. The two generic ones
//! run over eight classes, from bytes alone to every byte value, on the same
//! lengths and positions, each held to a plain scan over the bytes and ranges
//! the class is built from. The two RFC 9110 classes are held to the RFC's
//! rules, written out here, with every byte value planted at the first, the
//! middle and the last byte. Each `skip_class!` section shape is held to the
//! class its invocation spells.
//!
//! The scalar tier's search for one to three needles is checked on its own: at
//! every position of every length up to 70 and of 1000, and beside the bytes
//! that a word-at-a-time search can misreport.
//!
//! A slice set's SSE2 arm, which on x86_64 runs out of line, is checked from a
//! generic caller and from a plain one, on the 16 to 31 bytes that reach it.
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
use memspan::{Class, ClassSpec, Needles, Tier, TierKind};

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

/// The listed target features this CPU does not report, in the sense
/// `is_x86_feature_detected!` checks. That macro takes literal tokens only, so
/// each list is written out at its call.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
macro_rules! undetected {
  ($($feature:tt),+ $(,)?) => {{
    let mut missing: Vec<&'static str> = Vec::new();
    $(
      if !std::arch::is_x86_feature_detected!($feature) {
        missing.push($feature);
      }
    )+
    missing
  }};
}

/// The features of x86-64-v3, the AVX2 tier's set, that this CPU lacks. The 18
/// are written out by hand, as `rustc --print cfg -C target-cpu=x86-64-v3`
/// lists them, and not read from `src/tier.rs`.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
fn missing_x86_64_v3() -> Vec<&'static str> {
  undetected!(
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
  )
}

/// The features of the Ice Lake set, the AVX-512 tier's, that this CPU lacks.
/// The 34 are written out by hand, and not read from `src/tier.rs`: the 18 of
/// x86-64-v3, and the 16 Ice Lake features with a 512-bit vector form or
/// implied by one.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
fn missing_ice_lake() -> Vec<&'static str> {
  undetected!(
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
  )
}

/// The tiers only an `unsafe` constructor makes: `assume_x86_64_v3` and
/// `assume_ice_lake`, each where this CPU has every feature its `# Safety`
/// names. The highest comes last.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
fn assumed() -> Vec<Tier> {
  let mut tiers = Vec::new();
  if missing_x86_64_v3().is_empty() {
    // SAFETY: `assume_x86_64_v3`'s `# Safety` names the 18 features of
    // x86-64-v3. `is_x86_feature_detected!` has just confirmed each of them,
    // from this file's own list (`missing_x86_64_v3`), which is written out by
    // hand as the independent oracle rather than taken from the crate, on the
    // CPU that runs this test: the CPU that runs every scan the tier is handed
    // to.
    tiers.push(unsafe { Tier::assume_x86_64_v3() });
  }
  if missing_ice_lake().is_empty() {
    // SAFETY: `assume_ice_lake`'s `# Safety` names the 34 features of the Ice
    // Lake set. `is_x86_feature_detected!` has just confirmed each of them,
    // from this file's own list (`missing_ice_lake`), which is written out by
    // hand as the independent oracle rather than taken from the crate, on the
    // CPU that runs this test: the CPU that runs every scan the tier is handed
    // to.
    tiers.push(unsafe { Tier::assume_ice_lake() });
  }
  tiers
}

/// `Tier::detect` takes the tier this file's own reading of the CPU names: the
/// AVX-512 tier when the CPU reports all 34 features of the Ice Lake set, else
/// the AVX2 tier when it reports all 18 of x86-64-v3, else SSE2, each lowered
/// by CI's cfgs as `detect` lowers it. On the CPUs CI has, this shows that
/// each set suffices; that each member is required is the static check's to
/// show.
#[cfg(all(feature = "std", target_arch = "x86_64", target_feature = "sse2"))]
#[test]
fn detect_matches_an_independent_reading_of_the_cpu() {
  let (missing_v3, missing) = (missing_x86_64_v3(), missing_ice_lake());
  let expected = if cfg!(memspan_force_scalar) {
    TierKind::Scalar
  } else if !cfg!(memspan_disable_avx512) && !cfg!(memspan_disable_avx2) && missing.is_empty() {
    TierKind::Avx512
  } else if !cfg!(memspan_disable_avx2) && missing_v3.is_empty() {
    TierKind::Avx2
  } else if cfg!(memspan_disable_sse2) {
    // `detect` then falls back to the baseline lowered to SSE2, and under this
    // knob a baseline without the x86-64-v3 set is scalar.
    TierKind::Scalar
  } else {
    TierKind::Sse2
  };
  assert_eq!(Tier::detect().kind(), expected, "{missing:?}");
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

/// Each of the 26 `*_with` scans answers at every tier this host can hold as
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

// ── byte classes ─────────────────────────────────────────────────────────────

/// A class the class scans run over: a `ClassSpec`, with the bytes and ranges
/// it is built from kept beside it, so the oracle reads those rather than
/// `Class::contains`.
trait TestClass: ClassSpec {
  /// The class's name, for failure messages.
  const NAME: &'static str;
  /// The single bytes the class is built from.
  const BYTES: &'static [u8];
  /// The inclusive ranges the class is built from.
  const RANGES: &'static [(u8, u8)];
}

/// Declares each class as a unit struct, with its `TestClass` and its
/// `ClassSpec`.
macro_rules! test_classes {
  ($($(#[$doc:meta])* $name:ident = ($bytes:expr, $ranges:expr);)*) => {$(
    $(#[$doc])*
    struct $name;

    impl TestClass for $name {
      const NAME: &'static str = stringify!($name);
      const BYTES: &'static [u8] = $bytes;
      const RANGES: &'static [(u8, u8)] = $ranges;
    }

    impl ClassSpec for $name {
      const CLASS: Class = match Class::new(
        <$name as TestClass>::BYTES,
        <$name as TestClass>::RANGES,
      ) {
        Some(class) => class,
        None => panic!(concat!(stringify!($name), " has a range with lo > hi")),
      };
    }
  )*};
}

test_classes! {
  /// Single bytes alone.
  BytesOnly = (b" \t,;\"", &[]);
  /// Ranges alone.
  RangesOnly = (b"", &[(b'a', b'z'), (b'0', b'9')]);
  /// Both: two bytes and two ranges.
  Mixed = (b"_-", &[(b'a', b'z'), (b'A', b'Z')]);
  /// Three ranges that overlap one another, and a byte inside all three. The
  /// class is their union.
  Overlapping = (b"k", &[(b'a', b'm'), (b'h', b'z'), (b'j', b'p')]);
  /// One range at the bottom of the byte values.
  LowEnd = (b"", &[(0x00, 0x0F)]);
  /// One range at the top of the byte values.
  HighEnd = (b"", &[(0xF0, 0xFF)]);
  /// No byte at all.
  Empty = (b"", &[]);
  /// All 256 byte values, as one range.
  Every = (b"", &[(0x00, 0xFF)]);
  /// Eight distinct non-empty high-nibble rows (incl. high bit set) — sits at
  /// the exact `Rectangles` upper boundary with `ascii_only = false`.
  EightRows = (b"\x00\x11\x22\x33\x44\x55\x66\x88", &[]);
  /// Nine distinct non-empty high-nibble rows — crosses into `Universal`.
  NineRows = (b"\x00\x11\x22\x33\x44\x55\x66\x77\x88", &[]);
  /// Two single bytes (cost 2) — stays on the compare path below `TABLE_MIN`.
  TwoEntries = (b"\r\n", &[]);
}

/// Whether `byte` is in `C`, read off the bytes and ranges `C` is built from.
fn in_class<C: TestClass>(byte: u8) -> bool {
  C::BYTES.contains(&byte) || C::RANGES.iter().any(|&(lo, hi)| (lo..=hi).contains(&byte))
}

/// The inputs the class scans run over at one length.
///
/// A run of `C`'s members, broken by a non-member at the first, the middle or
/// the last byte, or nowhere; and a run of non-members with a member at each
/// of those, or nowhere. Each run cycles through every value it is drawn from,
/// so each value reaches many lanes of every tier's chunks. A class with no
/// members, or with every byte value, makes only the run it can, unbroken.
fn class_inputs<C: TestClass>(len: usize) -> Vec<Input> {
  let (members, others): (Vec<u8>, Vec<u8>) = (0..=u8::MAX).partition(|&byte| in_class::<C>(byte));
  let mut inputs = Vec::new();
  for (fill, plant, what) in [
    (&members, &others, "a run of members broken at"),
    (&others, &members, "a run of non-members with a member at"),
  ] {
    if fill.is_empty() {
      continue;
    }
    for at in positions(len) {
      if at.is_some() && plant.is_empty() {
        continue;
      }
      let mut bytes: Vec<u8> = (0..len).map(|i| fill[i % fill.len()]).collect();
      if let Some(at) = at {
        bytes[at] = plant[at % plant.len()];
      }
      inputs.push(Input::new(&bytes, what, at));
    }
  }
  inputs
}

/// Holds `C`'s two class scans at each of `tiers` to plain scans over the bytes
/// and ranges `C` is built from, and each scan without a tier to its twin at
/// `Tier::current()`. Returns how many inputs it checked.
fn check_class<C: TestClass>(tiers: &[Tier], lengths: &[usize]) -> usize {
  let name = C::NAME;
  let current = Tier::current();
  let mut checked = 0;
  for &len in lengths {
    for input in class_inputs::<C>(len) {
      let bytes: &[u8] = &input.bytes;
      let (what, at) = (input.what, input.at);
      let skip_while = bytes
        .iter()
        .position(|&byte| !in_class::<C>(byte))
        .unwrap_or(len);
      let skip_until = bytes.iter().position(|&byte| in_class::<C>(byte));
      for &tier in tiers {
        assert_eq!(
          memspan::skip_while_class_with::<C>(tier, bytes),
          skip_while,
          "skip_while_class_with::<{name}> at {tier:?}, len {len}, {what} {at:?}"
        );
        assert_eq!(
          memspan::skip_until_class_with::<C>(tier, bytes),
          skip_until,
          "skip_until_class_with::<{name}> at {tier:?}, len {len}, {what} {at:?}"
        );
      }
      assert_eq!(
        memspan::skip_while_class::<C>(bytes),
        memspan::skip_while_class_with::<C>(current, bytes),
        "skip_while_class::<{name}> against its twin at {current:?}, len {len}, {what} {at:?}"
      );
      assert_eq!(
        memspan::skip_until_class::<C>(bytes),
        memspan::skip_until_class_with::<C>(current, bytes),
        "skip_until_class::<{name}> against its twin at {current:?}, len {len}, {what} {at:?}"
      );
      checked += 1;
    }
  }
  checked
}

/// `skip_while_class_with` and `skip_until_class_with`, at every tier this host
/// can hold, answer as plain scans over the bytes and ranges a class is built
/// from: a class of bytes alone, of ranges alone, of both, of ranges that
/// overlap, of one range at either end of the byte values, of nothing, and of
/// every byte. Without a tier, each answers as its twin at `Tier::current()`.
#[test]
fn every_class_scan_answers_as_a_plain_scan_at_every_tier() {
  let _guard = lock();
  let tiers = tiers();
  let lengths = lengths();
  let checked = [
    check_class::<BytesOnly>(&tiers, &lengths),
    check_class::<RangesOnly>(&tiers, &lengths),
    check_class::<Mixed>(&tiers, &lengths),
    check_class::<Overlapping>(&tiers, &lengths),
    check_class::<LowEnd>(&tiers, &lengths),
    check_class::<HighEnd>(&tiers, &lengths),
    check_class::<Empty>(&tiers, &lengths),
    check_class::<Every>(&tiers, &lengths),
    check_class::<EightRows>(&tiers, &lengths),
    check_class::<NineRows>(&tiers, &lengths),
    check_class::<TwoEntries>(&tiers, &lengths),
  ];
  println!("inputs per class: {checked:?}, at {tiers:?}");
  assert!(
    checked.iter().all(|&inputs| inputs > 0),
    "a class was checked on no input: {checked:?}"
  );
}

// ── skip_class! ──────────────────────────────────────────────────────────────

memspan::skip_class! {
  /// `BytesOnly`, spelt as a bytes section alone.
  fn macro_bytes_only(bytes = [b' ', b'\t', b',', b';', b'"']);
}

memspan::skip_class! {
  /// `RangesOnly`, spelt as a ranges section alone.
  fn macro_ranges_only(ranges = [b'a'..=b'z', b'0'..=b'9']);
}

memspan::skip_class! {
  /// `Mixed`, spelt as both sections.
  fn macro_mixed(bytes = [b'_', b'-'], ranges = [b'a'..=b'z', b'A'..=b'Z']);
}

memspan::skip_class! {
  /// `Every`, spelt as one range from `0x00` to `0xFF`, without suffixes.
  fn macro_every_byte(ranges = [0x00..=0xFF]);
}

/// Holds `skip`, a `skip_class!` function, to a plain scan over `C`, the class
/// its invocation spells, and to `skip_while_class_with::<C>` at
/// `Tier::current()`, the tier it runs at, on the class sweep's inputs.
fn check_macro<C: TestClass>(name: &str, skip: fn(&[u8]) -> usize) {
  let class = C::NAME;
  let current = Tier::current();
  let mut checked = 0usize;
  for len in lengths() {
    for input in class_inputs::<C>(len) {
      let bytes: &[u8] = &input.bytes;
      let (what, at) = (input.what, input.at);
      let want = bytes
        .iter()
        .position(|&byte| !in_class::<C>(byte))
        .unwrap_or(len);
      assert_eq!(skip(bytes), want, "{name}, len {len}, {what} {at:?}");
      assert_eq!(
        skip(bytes),
        memspan::skip_while_class_with::<C>(current, bytes),
        "{name} against skip_while_class_with::<{class}> at {current:?}, len {len}, {what} {at:?}"
      );
      checked += 1;
    }
  }
  println!("{name}: {checked} inputs, at {current:?}");
  assert!(checked > 0, "{name} was checked on no input");
}

/// A `skip_class!` with a bytes section alone runs the class it spells.
#[test]
fn skip_class_with_bytes_alone_runs_its_class() {
  let _guard = lock();
  check_macro::<BytesOnly>("macro_bytes_only", macro_bytes_only);
}

/// A `skip_class!` with a ranges section alone runs the class it spells.
#[test]
fn skip_class_with_ranges_alone_runs_its_class() {
  let _guard = lock();
  check_macro::<RangesOnly>("macro_ranges_only", macro_ranges_only);
}

/// A `skip_class!` with both sections runs the class they spell together.
#[test]
fn skip_class_with_bytes_and_ranges_runs_its_class() {
  let _guard = lock();
  check_macro::<Mixed>("macro_mixed", macro_mixed);
}

/// A `skip_class!` range from `0x00` to `0xFF` holds every byte value.
#[test]
fn skip_class_with_the_full_range_holds_every_byte() {
  let _guard = lock();
  check_macro::<Every>("macro_every_byte", macro_every_byte);
}

/// A caller's type that shares the name of the type `skip_class!` generates.
/// The macro evaluates byte expressions outside that type's block, so
/// `SkipClassSpec::SEPARATOR` below is the caller's constant.
#[allow(dead_code, reason = "named for its constant only, never constructed")]
struct SkipClassSpec;

impl SkipClassSpec {
  const SEPARATOR: u8 = b',';
}

/// A `const fn` the class reads, as a byte expression may.
const fn semicolon() -> u8 {
  b';'
}

memspan::skip_class! {
  fn macro_callers_names(bytes = [SkipClassSpec::SEPARATOR, semicolon()]);
}

/// A `skip_class!` byte expression names the caller's items, even one whose
/// name the macro also uses for the type it generates.
#[test]
fn skip_class_byte_expressions_see_the_callers_names() {
  let _guard = lock();
  assert_eq!(macro_callers_names(b",;,;x"), 4);
  assert_eq!(macro_callers_names(b"x,"), 0);
  assert_eq!(macro_callers_names(b""), 0);
}

memspan::skip_class! {
  fn macro_block_byte(bytes = [{
    let mut byte = b'a';
    byte += 1;
    byte
  }]);
}

/// A `skip_class!` byte expression may be any block a constant may hold, a
/// `let mut` included: the expansion makes each one its own inline `const`.
#[test]
fn skip_class_takes_a_block_byte_expression() {
  let _guard = lock();
  assert_eq!(macro_block_byte(b"bbba"), 3);
  assert_eq!(macro_block_byte(b"a"), 0);
}

/// A caller's lowercase constant named `class`, kept in a module of its own so
/// it cannot turn a `class` binding elsewhere in this file into a pattern.
mod caller_constant_named_class {
  #[allow(non_upper_case_globals, dead_code, reason = "the name is the test")]
  const class: u8 = 0;

  memspan::skip_class! {
    pub(super) fn macro_beside_a_class_constant(bytes = [b'x']);
  }
}

/// The expansion binds no pattern name of its own beyond `input`, so a caller's
/// constant named `class` changes nothing.
#[test]
fn skip_class_ignores_a_callers_class_constant() {
  let _guard = lock();
  assert_eq!(
    caller_constant_named_class::macro_beside_a_class_constant(b"xxy"),
    2
  );
}

// ── the RFC 9110 classes ─────────────────────────────────────────────────────

/// RFC 9110 section 5.6.2's `tchar`, as the RFC writes it:
///
/// ```text
/// tchar = "!" / "#" / "$" / "%" / "&" / "'" / "*" / "+" / "-" / "." /
///  "^" / "_" / "`" / "|" / "~" / DIGIT / ALPHA
/// ```
fn is_tchar(byte: u8) -> bool {
  matches!(
    byte,
    b'!'
      | b'#'
      | b'$'
      | b'%'
      | b'&'
      | b'\''
      | b'*'
      | b'+'
      | b'-'
      | b'.'
      | b'^'
      | b'_'
      | b'`'
      | b'|'
      | b'~'
      | b'0'..=b'9'
      | b'A'..=b'Z'
      | b'a'..=b'z'
  )
}

/// The bytes of RFC 9110 section 5.5's field-content: field-vchar, with SP and
/// HTAB between field-vchars.
///
/// ```text
/// field-content = field-vchar [ 1*( SP / HTAB / field-vchar ) field-vchar ]
/// field-vchar = VCHAR / obs-text
/// obs-text = %x80-FF
/// ```
///
/// VCHAR is RFC 5234's `%x21-7E`, SP is `%x20` and HTAB is `%x09`.
fn is_field_content(byte: u8) -> bool {
  matches!(byte, b'\t' | b' ' | 0x21..=0x7E | 0x80..=0xFF)
}

/// A built-in class scan, and the RFC 9110 rule it implements.
struct BuiltIn {
  name: &'static str,
  with: fn(Tier, &[u8]) -> usize,
  original: fn(&[u8]) -> usize,
  rule: fn(u8) -> bool,
}

const BUILT_INS: [BuiltIn; 2] = [
  BuiltIn {
    name: "skip_tchar",
    with: memspan::skip_tchar_with,
    original: memspan::skip_tchar,
    rule: is_tchar,
  },
  BuiltIn {
    name: "skip_field_content",
    with: memspan::skip_field_content_with,
    original: memspan::skip_field_content,
    rule: is_field_content,
  },
];

/// The byte values planted into the built-ins' inputs.
///
/// Natively, all 256. Under miri, a member and a non-member of each rule and
/// both ends of the byte values: miri looks for undefined behaviour, which a
/// path shows the first time it runs, and the value planted moves only where a
/// scan stops, which the three positions already vary.
fn planted_values() -> Vec<u8> {
  if cfg!(miri) {
    vec![0x00, b'\t', b' ', b'"', b'a', 0x7F, 0x80, 0xFF]
  } else {
    (0..=u8::MAX).collect()
  }
}

/// `skip_tchar_with` and `skip_field_content_with`, at every tier this host can
/// hold, answer as the RFC 9110 rules written out above, with every byte value
/// planted at the first, the middle and the last byte of a run of the rule's
/// members. Without a tier, each answers as at `Tier::current()`.
#[test]
fn the_rfc_9110_classes_answer_as_their_rules_at_every_tier() {
  let _guard = lock();
  let tiers = tiers();
  let current = Tier::current();
  let values = planted_values();
  let mut checked = 0usize;
  for built_in in &BUILT_INS {
    let (name, rule) = (built_in.name, built_in.rule);
    let members: Vec<u8> = (0..=u8::MAX).filter(|&byte| rule(byte)).collect();
    for len in lengths() {
      let run: Vec<u8> = (0..len).map(|i| members[i % members.len()]).collect();
      let mut input = end_aligned(&run, 0);
      for at in positions(len).into_iter().flatten() {
        for &value in &values {
          input[at] = value;
          let want = input.iter().position(|&byte| !rule(byte)).unwrap_or(len);
          for &tier in &tiers {
            assert_eq!(
              (built_in.with)(tier, &input),
              want,
              "{name}_with at {tier:?}, len {len}, {value:#04x} at {at}"
            );
          }
          assert_eq!(
            (built_in.original)(&input),
            (built_in.with)(current, &input),
            "{name} against {name}_with at {current:?}, len {len}, {value:#04x} at {at}"
          );
          checked += 1;
        }
        input[at] = run[at];
      }
    }
  }
  println!("{checked} inputs, at {tiers:?}");
  assert!(checked > 0, "the sweep checked nothing");
}

/// Every ordered pair of byte values `(a, b)` is classified identically at
/// every tier for `Tchar` and `FieldContent`, planted at even+odd 16-bit lane
/// positions past each backend's scalar probe (16..31B `_v3`, 32B AVX2, and
/// 64B AVX-512), ruling out cross-lane `srli_epi16` carry interference in the
/// nibble-table kernels.
#[test]
#[cfg_attr(
  miri,
  ignore = "65,536 byte-pair sweep; miri covers table paths via unit and boundary tests"
)]
fn every_byte_pair_is_classified_alike() {
  let _guard = lock();
  let tiers = tiers();
  let mut buf24 = [b'a'; 24];
  let mut buf48 = [b'a'; 48];
  let mut buf96 = [b'a'; 96];
  for built_in in &BUILT_INS {
    let (name, with, rule) = (built_in.name, built_in.with, built_in.rule);
    for a in 0u8..=255 {
      for b in 0u8..=255 {
        buf24[16] = a;
        buf24[17] = b;
        buf48[32] = a;
        buf48[33] = b;
        buf96[64] = a;
        buf96[65] = b;
        let want24 = if !rule(a) {
          16
        } else if !rule(b) {
          17
        } else {
          24
        };
        let want48 = if !rule(a) {
          32
        } else if !rule(b) {
          33
        } else {
          48
        };
        let want96 = if !rule(a) {
          64
        } else if !rule(b) {
          65
        } else {
          96
        };
        for &tier in &tiers {
          assert_eq!(
            with(tier, &buf24),
            want24,
            "{name}_with len=24 pair=({a:#04x},{b:#04x}) at {tier:?}"
          );
          assert_eq!(
            with(tier, &buf48),
            want48,
            "{name}_with len=48 pair=({a:#04x},{b:#04x}) at {tier:?}"
          );
          assert_eq!(
            with(tier, &buf96),
            want96,
            "{name}_with len=96 pair=({a:#04x},{b:#04x}) at {tier:?}"
          );
        }
      }
    }
  }
}

/// Every byte value `0x00..=0xFF` planted at SIMD and 4x-unrolled chunk
/// boundaries produces the exact answer across all tiers for `skip_ascii`,
/// `skip_non_ascii`, and empty-needle `skip_until_or_non_ascii`.
#[test]
fn ascii_sign_bit_scans_agree_on_every_byte_at_every_tier() {
  let _guard = lock();
  let tiers = tiers();
  let values = planted_values();
  let offsets: &[usize] = if cfg!(miri) {
    &[0, 15, 16, 31, 64, 128]
  } else {
    &[
      0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 255, 256, 260, 320,
    ]
  };
  let buf_len = if cfg!(miri) { 140 } else { 340 };
  let mut ascii_buf = end_aligned(&vec![b'a'; buf_len], 0);
  let mut non_ascii_buf = end_aligned(&vec![0xFFu8; buf_len], 0);

  for &at in offsets {
    for &byte in &values {
      ascii_buf[at] = byte;
      non_ascii_buf[at] = byte;
      let want_ascii = if byte.is_ascii() { buf_len } else { at };
      let want_until = if byte.is_ascii() { None } else { Some(at) };
      let want_non_ascii = if byte.is_ascii() { at } else { buf_len };
      for &tier in &tiers {
        assert_eq!(
          memspan::skip_ascii_with(tier, &ascii_buf),
          want_ascii,
          "skip_ascii_with {byte:#04x} at {at} tier {tier:?}"
        );
        assert_eq!(
          memspan::skip_until_or_non_ascii_with(tier, &ascii_buf, []),
          want_until,
          "skip_until_or_non_ascii_with([]) {byte:#04x} at {at} tier {tier:?}"
        );
        assert_eq!(
          memspan::skip_non_ascii_with(tier, &non_ascii_buf),
          want_non_ascii,
          "skip_non_ascii_with {byte:#04x} at {at} tier {tier:?}"
        );
      }
      ascii_buf[at] = b'a';
      non_ascii_buf[at] = 0xFF;
    }
  }
}

/// Large needle sets (> 8 underlying bytes, both fixed array and runtime slice)
/// agree across all tiers at 1x, 2x+1, 3x and 4x+1 chunk boundaries for early
/// hits, second-chunk hits, final-byte hits and complete misses.
#[test]
fn large_needle_sets_agree_across_chunk_boundaries() {
  let _guard = lock();
  let tiers = tiers();
  let needles_arr: [u8; 63] = *b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_";
  let needles_slice: &[u8] = &needles_arr;
  let lengths: &[usize] = if cfg!(miri) {
    &[33, 65, 129]
  } else {
    &[16, 32, 33, 48, 64, 65, 96, 128, 129, 192, 256, 257]
  };

  for &len in lengths {
    // Plain places, and `len` for no needle at all: memcheck may report a list
    // of `Option`s, as in `tests/dispatch.rs`.
    let places: &[usize] = if cfg!(miri) {
      &[len, 0, len - 1]
    } else {
      &[len, 0, 16, 32, 64, len - 1]
    };
    for &place in places {
      if place > len {
        continue;
      }
      let pos = (place < len).then_some(place);
      let mut until_buf = vec![b'!'; len];
      let mut while_buf = vec![b'a'; len];
      if let Some(p) = pos {
        until_buf[p] = b'0';
        while_buf[p] = b'!';
      }
      let want_while = pos.unwrap_or(len);
      for &tier in &tiers {
        assert_eq!(
          memspan::skip_until_with(tier, &until_buf, needles_arr),
          pos,
          "skip_until_with [u8; 63] len={len} pos={pos:?} tier={tier:?}"
        );
        assert_eq!(
          memspan::skip_until_with(tier, &until_buf, needles_slice),
          pos,
          "skip_until_with &[u8] len={len} pos={pos:?} tier={tier:?}"
        );
        assert_eq!(
          memspan::skip_until_or_non_ascii_with(tier, &until_buf, needles_arr),
          pos,
          "skip_until_or_non_ascii_with [u8; 63] len={len} pos={pos:?} tier={tier:?}"
        );
        assert_eq!(
          memspan::skip_while_with(tier, &while_buf, needles_arr),
          want_while,
          "skip_while_with [u8; 63] len={len} pos={pos:?} tier={tier:?}"
        );
        assert_eq!(
          memspan::skip_while_with(tier, &while_buf, needles_slice),
          want_while,
          "skip_while_with &[u8] len={len} pos={pos:?} tier={tier:?}"
        );
      }
    }
  }
}

// ── the scalar tier over one to three needles ────────────────────────────────

/// The lengths the scalar tier's needle search is checked at: every length from
/// 0 to 70, which at eight bytes to a word is up to eight whole words, and
/// every remainder after up to seven of them; and 1000.
///
/// Under miri, the lengths below, at and just past 16 bytes, and around three
/// and four whole words. The scalar tier is safe code, so what miri adds here
/// is its targets: among them are powerpc64 and s390x, the only big-endian
/// targets this crate's tests run on.
fn word_lengths() -> Vec<usize> {
  if cfg!(miri) {
    vec![0, 1, 15, 16, 17, 23, 24, 25, 33]
  } else {
    (0..=70).chain([1000]).collect()
  }
}

/// The bytes written into a run of `FILLER` to make one input, each with its
/// position.
type Writes = Vec<(usize, u8)>;

/// The inputs the scalar tier's needle search runs over at one length, as
/// writes into a run of `FILLER`, which no set holds:
///
/// - nothing, so no byte is a hit;
/// - a hit at each position, cycling through the needles and a non-ASCII byte,
///   which only `skip_until_or_non_ascii` stops at;
/// - a hit at each position and a second one after it, so the answer is the
///   first.
fn hit_writes(set: &[u8], len: usize) -> Vec<Writes> {
  let mut hits = set.to_vec();
  hits.push(NON_ASCII);
  let mut inputs = vec![Vec::new()];
  for at in 0..len {
    let hit = hits[at % hits.len()];
    inputs.push(vec![(at, hit)]);
    let later = at + 1 + at % 9;
    if later < len {
      inputs.push(vec![(at, hit), (later, hits[(at + 1) % hits.len()])]);
    }
  }
  inputs
}

/// The inputs that put the byte one bit from a needle, `needle ^ 1`, beside it:
/// in the seven bytes after the needle, and in the seven before it.
///
/// A word-at-a-time search for a needle (memchr's `arch::all`) XORs eight
/// input bytes with the needle in every byte, so each byte equal to the needle
/// is a zero byte of `x`, and flags them with `(x - LO) & !x & HI`, where `LO`
/// and `HI` are `0x01` and `0x80` in every byte. That flags every zero byte,
/// and can flag the byte above one too: subtracting one from a zero byte
/// borrows from the byte above it, and when that byte is `0x01`, which is
/// `needle ^ 1` in the input, the borrow sets its high bit. So only the lowest
/// flag is sure to be a match. With the word read little-endian, the byte
/// above is the next one in the input, and a search that read it in the other
/// order would flag the byte before the needle instead.
fn flip_writes(set: &[u8], len: usize) -> Vec<Writes> {
  let mut inputs = Vec::new();
  for &needle in set {
    let flip = needle ^ 0x01;
    for at in 0..len {
      let after = (at + 1..len.min(at + 8)).map(|i| (i, flip));
      inputs.push(std::iter::once((at, needle)).chain(after).collect());
      let before = (at.saturating_sub(7)..at).map(|i| (i, flip));
      inputs.push(before.chain(std::iter::once((at, needle))).collect());
    }
  }
  inputs
}

/// Holds `skip_until_with` and `skip_until_or_non_ascii_with`, both at
/// `Tier::scalar()`, to plain scans on the inputs `writes` makes at each
/// length.
struct ScalarSearch<'a> {
  lengths: &'a [usize],
  writes: fn(&[u8], usize) -> Vec<Writes>,
  inputs: usize,
}

impl NeedleCheck for ScalarSearch<'_> {
  fn run<Nd: Needles + Copy>(&mut self, shape: &str, needles: Nd, set: &[u8]) {
    let n = set.len();
    let tier = Tier::scalar();
    let hit = |byte: &u8| set.contains(byte);
    for &len in self.lengths {
      let mut input = end_aligned(&vec![FILLER; len], 0);
      for writes in (self.writes)(set, len) {
        for &(at, byte) in &writes {
          input[at] = byte;
        }
        assert_eq!(
          memspan::skip_until_with(tier, &input, needles),
          input.iter().position(hit),
          "skip_until_with, {shape} of {n} needles at Tier::scalar(), len {len}, writes {writes:?}"
        );
        assert_eq!(
          memspan::skip_until_or_non_ascii_with(tier, &input, needles),
          input.iter().position(|byte| hit(byte) || !byte.is_ascii()),
          "skip_until_or_non_ascii_with, {shape} of {n} needles at Tier::scalar(), len {len}, \
           writes {writes:?}"
        );
        for &(at, _) in &writes {
          input[at] = FILLER;
        }
        self.inputs += 1;
      }
    }
  }
}

/// Hands `check` each needle set of one to three needles, in every shape the
/// scans take, and the empty set, with which only `skip_until_or_non_ascii`
/// finds anything. Among the needles are both ends of the byte values, two
/// needles one bit apart, and non-ASCII needles.
fn for_each_small_set(check: &mut impl NeedleCheck) {
  let empty: [u8; 0] = [];
  check.run("[u8; 0]", empty, &empty);
  let none: &[u8] = b"";
  check.run("&[u8]", none, none);
  check.run("u8", b'"', b"\"");
  check.run("u8", 0x00u8, &[0x00]);
  let a1 = [0xFFu8];
  check.run("[u8; 1]", a1, &a1);
  let a2 = *b"\"\\";
  check.run("[u8; 2]", a2, &a2);
  let a3 = *b"\"\\\n";
  check.run("[u8; 3]", a3, &a3);
  let s1: &[u8] = &[0x80];
  check.run("&[u8]", s1, s1);
  let s2: &[u8] = &[0x00, 0x01];
  check.run("&[u8]", s2, s2);
  let s3: &[u8] = &[0x7F, 0x80, 0xFF];
  check.run("&[u8]", s3, s3);
}

/// `skip_until_with` at `Tier::scalar()` over one, two and three needles, and
/// `skip_until_or_non_ascii_with` there over none to three, answer as plain
/// scans at every length from 0 to 70 and at 1000, with a hit at every
/// position, alone and with a second hit after it.
#[test]
fn the_scalar_tier_finds_the_first_of_up_to_three_needles() {
  let _guard = lock();
  let lengths = word_lengths();
  let mut search = ScalarSearch {
    lengths: &lengths,
    writes: hit_writes,
    inputs: 0,
  };
  for_each_small_set(&mut search);
  println!("{} inputs at Tier::scalar()", search.inputs);
  assert!(search.inputs > 0, "the sweep checked nothing");
}

/// The byte one bit from a needle never moves the scalar tier's answer, after
/// the needle or before it. `flip_writes` says why a word-at-a-time search can
/// get this wrong.
#[test]
fn a_byte_one_bit_from_a_needle_never_moves_the_answer() {
  let _guard = lock();
  let tier = Tier::scalar();

  // The case written out, in two words: `"` is 0x22 and `#` is 0x23.
  let after = end_aligned(b"...\"#...........", 0);
  assert_eq!(memspan::skip_until_with(tier, &after, b'"'), Some(3));
  assert_eq!(memspan::skip_until_with(tier, &after, *b"\"\\"), Some(3));
  assert_eq!(
    memspan::skip_until_or_non_ascii_with(tier, &after, b'"'),
    Some(3)
  );
  let before = end_aligned(b"...#\"...........", 0);
  assert_eq!(memspan::skip_until_with(tier, &before, b'"'), Some(4));
  assert_eq!(memspan::skip_until_with(tier, &before, *b"\"\\"), Some(4));
  assert_eq!(
    memspan::skip_until_or_non_ascii_with(tier, &before, b'"'),
    Some(4)
  );

  let lengths = word_lengths();
  let mut search = ScalarSearch {
    lengths: &lengths,
    writes: flip_writes,
    inputs: 0,
  };
  for_each_small_set(&mut search);
  println!("{} inputs at Tier::scalar()", search.inputs);
  assert!(search.inputs > 0, "the sweep checked nothing");
}

/// `skip_until` over `until` and `skip_while` over `run`, at `tier`, or without
/// a tier for `None`, from a caller generic over the needle type.
#[inline(never)]
fn slice_scans_generic<Nd: Needles + Copy>(
  tier: Option<Tier>,
  until: &[u8],
  run: &[u8],
  needles: Nd,
) -> (Option<usize>, usize) {
  match tier {
    Some(tier) => (
      memspan::skip_until_with(tier, until, needles),
      memspan::skip_while_with(tier, run, needles),
    ),
    None => (
      memspan::skip_until(until, needles),
      memspan::skip_while(run, needles),
    ),
  }
}

/// [`slice_scans_generic`], from a caller that names `&[u8]`.
#[inline(never)]
fn slice_scans_plain(
  tier: Option<Tier>,
  until: &[u8],
  run: &[u8],
  needles: &[u8],
) -> (Option<usize>, usize) {
  match tier {
    Some(tier) => (
      memspan::skip_until_with(tier, until, needles),
      memspan::skip_while_with(tier, run, needles),
    ),
    None => (
      memspan::skip_until(until, needles),
      memspan::skip_while(run, needles),
    ),
  }
}

/// A slice set's SSE2 arm answers as the scalar tier does, from a caller
/// generic over the needle type and from one that names `&[u8]`. On x86_64
/// that arm runs out of line, on a needle type of its own. The inputs are 16
/// to 31 bytes long, which reach the SSE2 kernel at every x86 tier above
/// scalar, and the sets hold one to nine needles, every count the kernel
/// treats apart. A needle, or in a run of needles a byte outside the set, sits
/// at the first, the middle or the last byte, or nowhere.
#[test]
fn a_slice_sets_sse2_arm_answers_from_generic_and_plain_callers() {
  const SET: &[u8] = b"\n,;:|#@!?";
  let _guard = lock();
  let tiers: Vec<Option<Tier>> = std::iter::once(None)
    .chain(tiers().into_iter().map(Some))
    .collect();
  let lengths: Vec<usize> = if cfg!(miri) {
    vec![16, 17, 31]
  } else {
    (16..32).collect()
  };
  let mut inputs = 0usize;
  for n in 1..=SET.len() {
    let set = &SET[..n];
    for &len in &lengths {
      for at in positions(len) {
        let mut until = vec![FILLER; len];
        let mut run: Vec<u8> = (0..len).map(|i| set[i % n]).collect();
        if let Some(at) = at {
          until[at] = set[at % n];
          run[at] = FILLER;
        }
        let (until, run) = (end_aligned(&until, 0), end_aligned(&run, 0));
        let scalar = (
          memspan::skip_until_with(Tier::scalar(), &until, set),
          memspan::skip_while_with(Tier::scalar(), &run, set),
        );
        assert_eq!(
          scalar,
          (at, at.unwrap_or(len)),
          "{n} needles at Tier::scalar(), len {len}, at {at:?}"
        );
        for &tier in &tiers {
          assert_eq!(
            slice_scans_generic(tier, &until, &run, set),
            scalar,
            "{n} needles from a generic caller at {tier:?}, len {len}, at {at:?}"
          );
          assert_eq!(
            slice_scans_plain(tier, &until, &run, set),
            scalar,
            "{n} needles from a plain caller at {tier:?}, len {len}, at {at:?}"
          );
        }
        inputs += 1;
      }
    }
  }
  println!("{inputs} inputs, without a tier and at {tiers:?}");
  assert!(inputs > 0, "the sweep checked nothing");
}

/// Under `--cfg memspan_tier_probe`, which counts the kernels each dispatch
/// tier enters: a scan enters the kernels of the tier it is handed. Modelled
/// on `tests/tier_probe.rs`.
#[cfg(memspan_tier_probe)]
mod probe {
  use std::hint::black_box;

  use memspan::{
    __tier_probe::{self, TIERS, Tier as Counter},
    Tier, TierKind,
  };

  use super::{
    FILLER, Mixed, PREFIX_SCANS, end_aligned, lock, needle_answers, needle_originals, prefix_input,
  };

  /// Long enough for every tier's vector loop, its 2x-unrolled stride and its
  /// tail.
  const LEN: usize = 4096;

  /// A class scan, at a tier and without one, and a byte it walks past, so a
  /// run of it takes the scan to the end of its input.
  struct ClassScan {
    name: &'static str,
    with: fn(Tier, &[u8]) -> usize,
    original: fn(&[u8]) -> usize,
    fill: u8,
  }

  /// `skip_until_class_with::<Mixed>`, its `None` as `usize::MAX`.
  fn skip_until_mixed_with(tier: Tier, input: &[u8]) -> usize {
    memspan::skip_until_class_with::<Mixed>(tier, input).unwrap_or(usize::MAX)
  }

  /// `skip_until_class::<Mixed>`, its `None` as `usize::MAX`.
  fn skip_until_mixed(input: &[u8]) -> usize {
    memspan::skip_until_class::<Mixed>(input).unwrap_or(usize::MAX)
  }

  /// The four class scans: the two generic ones over `Mixed`, and the two RFC
  /// 9110 classes.
  const CLASS_SCANS: [ClassScan; 4] = [
    ClassScan {
      name: "skip_while_class::<Mixed>",
      with: memspan::skip_while_class_with::<Mixed>,
      original: memspan::skip_while_class::<Mixed>,
      fill: b'a',
    },
    ClassScan {
      name: "skip_until_class::<Mixed>",
      with: skip_until_mixed_with,
      original: skip_until_mixed,
      fill: FILLER,
    },
    ClassScan {
      name: "skip_tchar",
      with: memspan::skip_tchar_with,
      original: memspan::skip_tchar,
      fill: b'a',
    },
    ClassScan {
      name: "skip_field_content",
      with: memspan::skip_field_content_with,
      original: memspan::skip_field_content,
      fill: b'a',
    },
  ];

  /// The probe's counter for the kernels a tier of `kind` runs. Under
  /// `memspan_disable_sse2` no SSE2 kernel runs, so an SSE2 tier answers from
  /// the scalar path.
  fn counter_of(kind: TierKind) -> Counter {
    match kind {
      TierKind::Scalar => Counter::Scalar,
      TierKind::Sse2 if cfg!(memspan_disable_sse2) => Counter::Scalar,
      TierKind::Sse2 => Counter::Sse2,
      TierKind::Avx2 => Counter::Avx2,
      TierKind::Avx512 => Counter::Avx512,
      TierKind::Neon => Counter::Neon,
      TierKind::Simd128 => Counter::Simd128,
      other => panic!("the probe has no counter for {other:?}"),
    }
  }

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
  /// needles, each prefix scan over its members, and each class scan over the
  /// byte it walks past.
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
    for scan in &CLASS_SCANS {
      black_box((scan.with)(tier, &end_aligned(&[scan.fill; LEN], 0)));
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
    if cfg!(memspan_disable_sse2) {
      // The knob keeps every input off the SSE2 kernels, whatever the tier, so
      // the lowered tier answers from the scalar path.
      assert_eq!(
        entered[Counter::Sse2 as usize],
        0,
        "{start:?} lowered to SSE2 entered an SSE2 kernel under memspan_disable_sse2"
      );
      assert!(
        entered[Counter::Scalar as usize] > 0,
        "{start:?} lowered to SSE2 under memspan_disable_sse2 entered no scalar arm"
      );
      println!("memspan_disable_sse2: {start:?} lowered to SSE2 answered from the scalar path");
    } else {
      assert!(
        entered[Counter::Sse2 as usize] > 0,
        "no scan at {start:?} lowered to SSE2 entered an SSE2 kernel"
      );
    }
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
    for scan in &CLASS_SCANS {
      let name = scan.name;
      let input = end_aligned(&[scan.fill; LEN], 0);
      let original = kernels_entered(|| {
        black_box((scan.original)(&input));
      });
      let twin = kernels_entered(|| {
        black_box((scan.with)(current, &input));
      });
      assert_eq!(original, twin, "{name} without a tier and at {current:?}");
    }
  }

  /// Each class scan, at each tier this host can hold, enters one kernel: its
  /// tier's own. `LEN` bytes take every tier past its scalar arm, so a class
  /// scan that ran a lower tier's kernel, or the scalar loop, shows here, which
  /// the tests above, counting all scans together, would not.
  #[test]
  fn each_class_scan_enters_its_own_tiers_kernel() {
    let tiers = super::tiers();
    let mut checked = 0usize;
    for &tier in &tiers {
      let expected = counter_of(tier.kind());
      for scan in &CLASS_SCANS {
        let name = scan.name;
        let input = end_aligned(&[scan.fill; LEN], 0);
        let entered = kernels_entered(|| {
          black_box((scan.with)(tier, &input));
        });
        for counter in Counter::ALL {
          let count = entered[counter as usize];
          assert_eq!(
            count,
            usize::from(counter == expected),
            "{name} at {tier:?} entered {count} {} kernel(s)",
            counter.name()
          );
        }
        checked += 1;
      }
    }
    println!("{checked} class scans, at {tiers:?}");
    assert!(checked > 0, "no class scan ran");
  }

  /// Asserts that `entered` counts only scalar kernels, and at least one.
  fn only_scalar(entered: &[usize; TIERS], what: &str) {
    assert!(
      entered[Counter::Scalar as usize] > 0,
      "{what} entered no scalar arm"
    );
    for counter in Counter::ALL {
      if counter != Counter::Scalar {
        let count = entered[counter as usize];
        assert_eq!(
          count,
          0,
          "{what} entered {count} {} kernel(s)",
          counter.name()
        );
      }
    }
  }

  /// The scans without a tier argument answer an input shorter than one SSE2
  /// chunk from their scalar loops, with no kernel entered, and as they answer
  /// at `Tier::scalar()`: the prefix scans, the four class scans, and on x86
  /// `count_matches` and `find_last`, whose short-input exit is x86's alone.
  /// Each scan runs under `kernels_entered`, which holds `LOCK`, the
  /// `Tier::scalar()` answers too.
  #[test]
  fn the_plain_scans_answer_short_inputs_without_a_kernel() {
    let mut checked = 0usize;
    for len in 0..16 {
      for scan in &PREFIX_SCANS {
        let name = scan.name;
        let input = prefix_input(scan, len, None);
        let (mut answer, mut scalar) = (0, 0);
        let entered = kernels_entered(|| answer = black_box((scan.original)(&input)));
        only_scalar(&entered, &format!("{name} over {len} bytes"));
        kernels_entered(|| scalar = (scan.with)(Tier::scalar(), &input));
        assert_eq!(answer, scalar, "{name} over {len} bytes");
        checked += 1;
      }
      for scan in &CLASS_SCANS {
        let name = scan.name;
        let input = end_aligned(&vec![scan.fill; len], 0);
        let (mut answer, mut scalar) = (0, 0);
        let entered = kernels_entered(|| answer = black_box((scan.original)(&input)));
        only_scalar(&entered, &format!("{name} over {len} bytes"));
        kernels_entered(|| scalar = (scan.with)(Tier::scalar(), &input));
        assert_eq!(answer, scalar, "{name} over {len} bytes");
        checked += 1;
      }
      #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
      {
        let needles = *b"\"\\";
        let input = end_aligned(&[b'"'; 16][..len], 0);
        let (mut counted, mut scalar) = (0, 0);
        let entered =
          kernels_entered(|| counted = black_box(memspan::count_matches(&input, needles)));
        only_scalar(&entered, &format!("count_matches over {len} bytes"));
        kernels_entered(|| scalar = memspan::count_matches_with(Tier::scalar(), &input, needles));
        assert_eq!(counted, scalar, "count_matches over {len} bytes");
        let (mut last, mut scalar) = (None, None);
        let entered = kernels_entered(|| last = black_box(memspan::find_last(&input, needles)));
        only_scalar(&entered, &format!("find_last over {len} bytes"));
        kernels_entered(|| scalar = memspan::find_last_with(Tier::scalar(), &input, needles));
        assert_eq!(last, scalar, "find_last over {len} bytes");
        checked += 2;
      }
    }
    println!("{checked} short scans");
  }

  /// On x86_64, generic class scans on 16..32-byte inputs enter the 128-bit
  /// x86-64-v3 kernel (`Counter::Avx2`) at both AVX2 and AVX-512 tiers, even
  /// under `memspan_disable_sse2`, and fall back to SSE2 (or scalar under
  /// `memspan_disable_sse2`) at `TierKind::Sse2`.
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  #[test]
  fn generic_classes_at_16_to_31_bytes_enter_v3_kernel_at_avx2_and_avx512() {
    let tiers = super::tiers();
    for &tier in &tiers {
      let expected = match tier.kind() {
        TierKind::Avx2 | TierKind::Avx512 => Counter::Avx2,
        other => counter_of(other),
      };
      for len in [16usize, 24, 31] {
        for scan in &CLASS_SCANS {
          let input = end_aligned(&vec![scan.fill; len], 0);
          let entered = kernels_entered(|| {
            black_box((scan.with)(tier, &input));
          });
          for counter in Counter::ALL {
            let count = entered[counter as usize];
            assert_eq!(
              count,
              usize::from(counter == expected),
              "{} len={len} at {tier:?} entered {count} {} kernel(s) (expected {})",
              scan.name,
              counter.name(),
              expected.name()
            );
          }
        }
      }
    }
  }
}
