//! The scalar tier's long-input kernel for `skip_until`: eight bytes at a time
//! in a `u64`, in safe code, on every target.
//!
//! It answers for one to three needles, and for `OrNonAscii` of none to three,
//! on inputs of [`MIN_LEN`] bytes or more ([`fits`]). Every other scalar answer
//! keeps the needle set's own byte loop, `Needles::tail_find`.
//!
//! # Why only the lowest flag is reported
//!
//! Each whole eight-byte chunk becomes `word = u64::from_le_bytes(chunk)`, so on
//! every target, big-endian ones included, the chunk's first byte is the word's
//! lowest. For a needle `n`, a byte of `x = word ^ splat(n)` is zero exactly
//! where the input byte is `n`, and `(x - LO) & !x & HI`, where `LO` and `HI`
//! are `0x01` and `0x80` in every byte, sets the high bit of every zero byte of
//! `x`.
//!
//! It can set others. Subtracting `LO` from a zero byte borrows from the byte
//! above it, and a `0x01` byte there, which is the input byte `n ^ 1`, becomes
//! `0xFF` and is flagged too, though it is not `n`. A borrow leaves only a zero
//! byte, or a `0x01` byte that took one, and only ever moves up, so every false
//! flag sits above a true one of the same needle: the lowest flag is always a
//! true match. It is the only one this reports, at `trailing_zeros() / 8`.
//!
//! The needles' flags are ORed together, and for `OrNonAscii` so is
//! `word & HI`, which flags exactly the bytes `0x80` and above. The lowest flag
//! of the OR is still a true match: of some needle, or a non-ASCII byte.
//!
//! So nothing that needs every flag can use this test: `count_matches`,
//! `find_last` and `skip_while` keep their loops. And past three needles, the
//! work per word outgrows the byte loop's test of the set.
//!
//! The reference is memchr's `arch::all::memchr::{One, Two, Three}`. It runs the
//! same test (from J. Arndt, "Matters Computational") on `usize` words to decide
//! whether a word holds a match, then finds the match byte by byte.

use crate::needles::NeedleSet;

/// The shortest input [`tail_find`] is the scalar answer for.
pub(crate) const MIN_LEN: usize = 16;

/// `0x01` in every byte.
const LO: u64 = u64::from_ne_bytes([0x01; 8]);

/// `0x80` in every byte.
const HI: u64 = u64::from_ne_bytes([0x80; 8]);

/// `byte` in every byte.
#[inline(always)]
const fn splat(byte: u8) -> u64 {
  LO.wrapping_mul(byte as u64)
}

/// The high bit of every zero byte of `x`, and perhaps of bytes above the
/// lowest one; see the module docs.
#[inline(always)]
const fn zero_flags(x: u64) -> u64 {
  x.wrapping_sub(LO) & !x & HI
}

/// Whether [`tail_find`] is the scalar answer for `set`: one to three needles,
/// or none to three with every non-ASCII byte.
#[inline(always)]
pub(crate) fn fits(set: NeedleSet<'_>) -> bool {
  match set.bytes().len() {
    0 => set.non_ascii(),
    n => n <= 3,
  }
}

/// The index of the first byte of `input` that is one of `set`'s needles, or is
/// non-ASCII where `set` says so; `None` when there is none.
///
/// Exact for every set. A set [`fits`] does not admit gets the byte loop.
#[inline(always)]
pub(crate) fn tail_find(input: &[u8], set: NeedleSet<'_>) -> Option<usize> {
  let non_ascii = set.non_ascii();
  match *set.bytes() {
    [] => find(input, [], non_ascii),
    [a] => find(input, [a], non_ascii),
    [a, b] => find(input, [a, b], non_ascii),
    [a, b, c] => find(input, [a, b, c], non_ascii),
    _ => input
      .iter()
      .position(|&byte| is_hit(set.bytes(), non_ascii, byte)),
  }
}

/// Whether `byte` is one of `needles`, or non-ASCII when `non_ascii`.
///
/// Not `<[u8]>::contains`, which reaches core's `memchr_aligned`; see
/// `needles::holds`.
#[inline(always)]
#[allow(
  clippy::manual_contains,
  reason = "`<[u8]>::contains` reaches core's non-`#[inline]` `memchr_aligned`"
)]
fn is_hit(needles: &[u8], non_ascii: bool, byte: u8) -> bool {
  (non_ascii && !byte.is_ascii()) || needles.iter().any(|&needle| needle == byte)
}

/// The first byte of `input` that is one of `needles`, or non-ASCII when
/// `non_ascii`: each whole word by its lowest flag, then the fewer than eight
/// bytes after the last one, one at a time.
#[inline(always)]
fn find<const N: usize>(input: &[u8], needles: [u8; N], non_ascii: bool) -> Option<usize> {
  // A plain loop, not `<[u8; N]>::map`: core's `map` is not `#[inline]`, and
  // an out-of-line call would leave the no-panic proofs an unwind edge.
  let mut splats = [0u64; N];
  for (slot, &needle) in splats.iter_mut().zip(needles.iter()) {
    *slot = splat(needle);
  }
  let high = if non_ascii { HI } else { 0 };
  let (words, rest) = input.as_chunks::<8>();
  // The index of the word's first byte in `input`.
  let mut start = 0usize;
  for chunk in words {
    let word = u64::from_le_bytes(*chunk);
    let mut flags = word & high;
    for needle in splats {
      flags |= zero_flags(word ^ needle);
    }
    if flags != 0 {
      return Some(start + (flags.trailing_zeros() / 8) as usize);
    }
    start += 8;
  }
  let at = rest
    .iter()
    .position(|&byte| is_hit(&needles, non_ascii, byte))?;
  Some(start + at)
}
