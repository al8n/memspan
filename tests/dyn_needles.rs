//! The needle-set API through a trait object, `&dyn Needles`.
//!
//! `Needles` is dyn compatible, and that is part of its API: a caller can hold a
//! set of any needle type as `&dyn Needles` and pass it wherever a scan takes
//! `Nd: Needles`, through the impl for `&T` with `T: ?Sized`. Nothing else in
//! the suite does, so a trait change that broke dyn compatibility, or a scan
//! bound that shut `&dyn Needles` out, would pass every other test.
//!
//! A `&u8`, a `&[u8; 3]` and a `&[u8]` (behind one more reference, because
//! `[u8]` itself is unsized) each go through `skip_until`, `skip_while`,
//! `count_matches` and `find_last` as `&dyn Needles`, and every answer is held
//! to a plain scan. The lengths sit on and around each tier's chunk width, 16,
//! 32 and 64, and 200 runs each tier's vector loop into an overlap tail. Every
//! input is an exact-size heap copy (`common::end_aligned`), and the file makes
//! a few hundred short scans, few enough for miri.

mod common;

use common::end_aligned;
use memspan::Needles;

const LENGTHS: [usize; 9] = [0, 15, 16, 31, 32, 63, 64, 65, 200];

/// A byte no set below contains.
const FILLER: u8 = b'.';

fn first_in(input: &[u8], set: &[u8]) -> Option<usize> {
  input.iter().position(|byte| set.contains(byte))
}

fn prefix_in(input: &[u8], set: &[u8]) -> usize {
  input
    .iter()
    .position(|byte| !set.contains(byte))
    .unwrap_or(input.len())
}

fn count_in(input: &[u8], set: &[u8]) -> usize {
  input.iter().filter(|byte| set.contains(byte)).count()
}

fn last_in(input: &[u8], set: &[u8]) -> Option<usize> {
  input.iter().rposition(|byte| set.contains(byte))
}

/// The inputs for one set at one length: filler alone, so a search walks to the
/// end; a needle as the last byte, which an overlap tail finds; a run of needles
/// that ends in one filler byte, so `skip_while` walks to the end; and a fixed
/// mix of the two.
fn inputs(set: &[u8], len: usize) -> [(&'static str, Vec<u8>); 4] {
  let needle = |i: usize| set[i % set.len()];
  let mut needle_last = vec![FILLER; len];
  let mut needle_run: Vec<u8> = (0..len).map(needle).collect();
  if let Some(last) = len.checked_sub(1) {
    needle_last[last] = needle(last);
    needle_run[last] = FILLER;
  }
  let mix = (0..len)
    .map(|i| if i % 5 == 3 { needle(i) } else { FILLER })
    .collect();
  [
    ("filler", vec![FILLER; len]),
    ("needle last", needle_last),
    ("needle run", needle_run),
    ("mix", mix),
  ]
}

#[test]
fn every_scan_takes_a_dyn_needles() {
  let single = b'x';
  let array = *b"xyz";
  let slice: &[u8] = b"pqrsx";
  let sets: [(&str, &dyn Needles, &[u8]); 3] = [
    (
      "&u8",
      &single as &dyn Needles,
      core::slice::from_ref(&single),
    ),
    ("&[u8; 3]", &array as &dyn Needles, &array[..]),
    ("&[u8]", &slice as &dyn Needles, slice),
  ];

  for (name, needles, set) in sets {
    for len in LENGTHS {
      for (kind, bytes) in inputs(set, len) {
        let copy = end_aligned(&bytes, 0);
        let input: &[u8] = &copy;
        let what = format!("{name}, {kind}, len={len}");
        assert_eq!(
          memspan::skip_until(input, needles),
          first_in(input, set),
          "skip_until: {what}"
        );
        assert_eq!(
          memspan::skip_while(input, needles),
          prefix_in(input, set),
          "skip_while: {what}"
        );
        assert_eq!(
          memspan::count_matches(input, needles),
          count_in(input, set),
          "count_matches: {what}"
        );
        assert_eq!(
          memspan::find_last(input, needles),
          last_in(input, set),
          "find_last: {what}"
        );
      }
    }
  }
}
