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

/// The shortest input [`find_pair`] is the scalar answer for: eight adjacent
/// pair positions require nine bytes (`input[0..8]` and `input[1..9]`).
pub(crate) const PAIR_MIN_LEN: usize = 9;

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

/// The lowest index `i` with `i + 1 < input.len()` such that
/// `input[i] == first && input[i + 1] == second`, or `None`.
///
/// Scans eight adjacent pairs per `u64` iteration using
/// `(w0 ^ splat(first)) | (w1 ^ splat(second))`. A byte of that bitwise OR is
/// zero iff both bytes of the pair match, so the lowest set flag of
/// [`zero_flags`] is guaranteed to be the lowest true pair match without
/// cross-byte borrow false positives.
#[inline(always)]
pub(crate) fn find_pair(input: &[u8], first: u8, second: u8) -> Option<usize> {
  let len = input.len();
  if len < PAIR_MIN_LEN {
    return super::find_pair_scalar(input, first, second);
  }
  let n = len - 1;
  let (Some(a), Some(b)) = (input.get(..n), input.get(1..)) else {
    return super::find_pair_scalar(input, first, second);
  };
  let s0 = splat(first);
  let s1 = splat(second);
  let (a_chunks, a_tail) = a.as_chunks::<8>();
  let (b_chunks, _) = b.as_chunks::<8>();
  let mut start = 0usize;
  for (c0, c1) in a_chunks.iter().zip(b_chunks.iter()) {
    let w0 = u64::from_le_bytes(*c0);
    let w1 = u64::from_le_bytes(*c1);
    let flags = zero_flags((w0 ^ s0) | (w1 ^ s1));
    if flags != 0 {
      return Some(start + (flags.trailing_zeros() / 8) as usize);
    }
    start += 8;
  }
  if !a_tail.is_empty() {
    let (Some(last_a), Some(last_b)) = (a.last_chunk::<8>(), b.last_chunk::<8>()) else {
      return super::find_pair_scalar(input, first, second);
    };
    let w0 = u64::from_le_bytes(*last_a);
    let w1 = u64::from_le_bytes(*last_b);
    let flags = zero_flags((w0 ^ s0) | (w1 ^ s1));
    if flags != 0 {
      return Some((n - 8) + (flags.trailing_zeros() / 8) as usize);
    }
  }
  None
}

// ── 8-byte whole-word inline head probes ────────────────────────────────────

/// `zero_flags` before masking with [`HI`], so multiple needle checks can OR
/// before a single `& HI`.
#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
const fn zero_raw(x: u64) -> u64 {
  x.wrapping_sub(LO) & !x
}

/// First byte in `head` matching any of 2..=8 needles, tested across all eight
/// bytes in one `u64` load without branches.
#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
pub(crate) fn probe8_until(head: &[u8; 8], needles: &[u8]) -> Option<usize> {
  let w = u64::from_le_bytes(*head);
  let flags = match *needles {
    [a, b] => (zero_raw(w ^ splat(a)) | zero_raw(w ^ splat(b))) & HI,
    [a, b, c] => (zero_raw(w ^ splat(a)) | zero_raw(w ^ splat(b)) | zero_raw(w ^ splat(c))) & HI,
    [a, b, c, d] => {
      (zero_raw(w ^ splat(a))
        | zero_raw(w ^ splat(b))
        | zero_raw(w ^ splat(c))
        | zero_raw(w ^ splat(d)))
        & HI
    }
    [a, b, c, d, e] => {
      (zero_raw(w ^ splat(a))
        | zero_raw(w ^ splat(b))
        | zero_raw(w ^ splat(c))
        | zero_raw(w ^ splat(d))
        | zero_raw(w ^ splat(e)))
        & HI
    }
    [a, b, c, d, e, f] => {
      (zero_raw(w ^ splat(a))
        | zero_raw(w ^ splat(b))
        | zero_raw(w ^ splat(c))
        | zero_raw(w ^ splat(d))
        | zero_raw(w ^ splat(e))
        | zero_raw(w ^ splat(f)))
        & HI
    }
    [a, b, c, d, e, f, g] => {
      (zero_raw(w ^ splat(a))
        | zero_raw(w ^ splat(b))
        | zero_raw(w ^ splat(c))
        | zero_raw(w ^ splat(d))
        | zero_raw(w ^ splat(e))
        | zero_raw(w ^ splat(f))
        | zero_raw(w ^ splat(g)))
        & HI
    }
    [a, b, c, d, e, f, g, h] => {
      (zero_raw(w ^ splat(a))
        | zero_raw(w ^ splat(b))
        | zero_raw(w ^ splat(c))
        | zero_raw(w ^ splat(d))
        | zero_raw(w ^ splat(e))
        | zero_raw(w ^ splat(f))
        | zero_raw(w ^ splat(g))
        | zero_raw(w ^ splat(h)))
        & HI
    }
    _ => return None,
  };
  if flags != 0 {
    Some((flags.trailing_zeros() / 8) as usize)
  } else {
    None
  }
}

/// For 7-bit bytes `v` (`v & HI == 0`) and `1 <= lo <= hi <= 0x7F`, sets bit 7
/// of each lane iff `v_i < lo || v_i > hi`, with no carry between lanes.
#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
const fn not_in_range_7(v: u64, lo: u8, hi: u8) -> u64 {
  v.wrapping_add(splat(0x7F - hi)) | !v.wrapping_add(splat(0x80 - lo))
}

/// For 7-bit bytes `v` (`v & HI == 0`) and `c <= 0x7F`, sets bit 7 of each lane
/// iff `v_i != c`, with no carry between lanes.
#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
const fn not_eq_7(v: u64, c: u8) -> u64 {
  (v ^ splat(c)).wrapping_add(splat(0x7F))
}

/// For any bytes `w` and `1 <= lo <= hi <= 0x7F`, returns a mask with bit 7 set
/// in every lane whose byte is outside `lo..=hi` (including non-ASCII bytes).
#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
const fn not_in_range(w: u64, lo: u8, hi: u8) -> u64 {
  let v = w & !HI;
  (w | not_in_range_7(v, lo, hi)) & HI
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
pub(crate) fn probe8_fail_binary(head: &[u8; 8]) -> u64 {
  (u64::from_le_bytes(*head) ^ splat(b'0')) & splat(0xFE)
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
pub(crate) fn probe8_fail_octal_digits(head: &[u8; 8]) -> u64 {
  (u64::from_le_bytes(*head) ^ splat(b'0')) & splat(0xF8)
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
pub(crate) fn probe8_fail_digits(head: &[u8; 8]) -> u64 {
  not_in_range(u64::from_le_bytes(*head), b'0', b'9')
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
pub(crate) fn probe8_fail_hex_digits(head: &[u8; 8]) -> u64 {
  let w = u64::from_le_bytes(*head);
  let v = w & !HI;
  let not_digit = not_in_range_7(v, b'0', b'9');
  let not_hex_alpha = not_in_range_7(v | splat(0x20), b'a', b'f');
  (w | (not_digit & not_hex_alpha)) & HI
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
pub(crate) fn probe8_fail_whitespace(head: &[u8; 8]) -> u64 {
  let w = u64::from_le_bytes(*head);
  let v = w & !HI;
  let not_ws = not_eq_7(v, b' ') & not_eq_7(v, b'\t') & not_eq_7(v, b'\n') & not_eq_7(v, b'\r');
  (w | not_ws) & HI
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
pub(crate) fn probe8_fail_alpha(head: &[u8; 8]) -> u64 {
  not_in_range(u64::from_le_bytes(*head) | splat(0x20), b'a', b'z')
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
pub(crate) fn probe8_fail_alphanumeric(head: &[u8; 8]) -> u64 {
  let w = u64::from_le_bytes(*head);
  let v = w & !HI;
  let not_alpha = not_in_range_7(v | splat(0x20), b'a', b'z');
  let not_digit = not_in_range_7(v, b'0', b'9');
  (w | (not_alpha & not_digit)) & HI
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
pub(crate) fn probe8_fail_ident_start(head: &[u8; 8]) -> u64 {
  let w = u64::from_le_bytes(*head);
  let v = w & !HI;
  let not_alpha = not_in_range_7(v | splat(0x20), b'a', b'z');
  let not_us = not_eq_7(v, b'_');
  (w | (not_alpha & not_us)) & HI
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
pub(crate) fn probe8_fail_ident(head: &[u8; 8]) -> u64 {
  let w = u64::from_le_bytes(*head);
  let v = w & !HI;
  let not_alpha = not_in_range_7(v | splat(0x20), b'a', b'z');
  let not_digit = not_in_range_7(v, b'0', b'9');
  let not_us = not_eq_7(v, b'_');
  (w | (not_alpha & not_digit & not_us)) & HI
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
pub(crate) fn probe8_fail_lower(head: &[u8; 8]) -> u64 {
  not_in_range(u64::from_le_bytes(*head), b'a', b'z')
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
pub(crate) fn probe8_fail_upper(head: &[u8; 8]) -> u64 {
  not_in_range(u64::from_le_bytes(*head), b'A', b'Z')
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
pub(crate) fn probe8_fail_non_ascii(head: &[u8; 8]) -> u64 {
  (!u64::from_le_bytes(*head)) & HI
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
pub(crate) fn probe8_fail_ascii_graphic(head: &[u8; 8]) -> u64 {
  not_in_range(u64::from_le_bytes(*head), 0x21, 0x7E)
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
pub(crate) fn probe8_fail_ascii_control(head: &[u8; 8]) -> u64 {
  let w = u64::from_le_bytes(*head);
  let v = w & !HI;
  let ge20 = v.wrapping_add(splat(0x60));
  let is7f = v.wrapping_add(splat(0x01));
  (w | (ge20 & !is7f)) & HI
}

#[cfg(all(
  test,
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
mod probe_tests {
  use super::*;

  fn check_class_probe(
    name: &str,
    match_byte: u8,
    probe: fn(&[u8; 8]) -> u64,
    scalar: fn(&[u8]) -> usize,
  ) {
    #[cfg(miri)]
    let tails = [match_byte, 0x80u8];
    #[cfg(not(miri))]
    let tails = [match_byte, 0x00u8, 0x7Fu8, 0x80u8, 0xFFu8];

    for lane in 0..8usize {
      for byte in 0u8..=255 {
        for tail in tails {
          let mut buf = [tail; 8];
          buf[..lane].fill(match_byte);
          buf[lane] = byte;
          let fail = probe(&buf);
          let got = if fail == 0 {
            8
          } else {
            (fail.trailing_zeros() / 8) as usize
          };
          let exp = scalar(&buf);
          assert_eq!(
            got, exp,
            "{name} mismatch at lane {lane} byte {byte:#x} tail {tail:#x}: buf={buf:?}"
          );
        }
      }
    }
  }

  type ClassProbeCase = (&'static str, u8, fn(&[u8; 8]) -> u64, fn(&[u8]) -> usize);

  #[test]
  fn probe8_class_matches_scalar_all_bytes_and_lanes() {
    let cases: [ClassProbeCase; 14] = [
      (
        "binary",
        b'0',
        probe8_fail_binary,
        super::super::prefix_len_binary,
      ),
      (
        "octal_digits",
        b'7',
        probe8_fail_octal_digits,
        super::super::prefix_len_octal_digits,
      ),
      (
        "digits",
        b'9',
        probe8_fail_digits,
        super::super::prefix_len_digits,
      ),
      (
        "hex_digits",
        b'f',
        probe8_fail_hex_digits,
        super::super::prefix_len_hex_digits,
      ),
      (
        "whitespace",
        b'\t',
        probe8_fail_whitespace,
        super::super::prefix_len_whitespace,
      ),
      (
        "alpha",
        b'Z',
        probe8_fail_alpha,
        super::super::prefix_len_alpha,
      ),
      (
        "alphanumeric",
        b'a',
        probe8_fail_alphanumeric,
        super::super::prefix_len_alphanumeric,
      ),
      (
        "ident_start",
        b'_',
        probe8_fail_ident_start,
        super::super::prefix_len_ident_start,
      ),
      (
        "ident",
        b'_',
        probe8_fail_ident,
        super::super::prefix_len_ident,
      ),
      (
        "lower",
        b'z',
        probe8_fail_lower,
        super::super::prefix_len_lower,
      ),
      (
        "upper",
        b'A',
        probe8_fail_upper,
        super::super::prefix_len_upper,
      ),
      (
        "non_ascii",
        0xC3,
        probe8_fail_non_ascii,
        super::super::prefix_len_non_ascii,
      ),
      (
        "ascii_graphic",
        b'~',
        probe8_fail_ascii_graphic,
        super::super::prefix_len_ascii_graphic,
      ),
      (
        "ascii_control",
        0x7F,
        probe8_fail_ascii_control,
        super::super::prefix_len_ascii_control,
      ),
    ];

    for (name, match_byte, probe, scalar) in cases {
      check_class_probe(name, match_byte, probe, scalar);
    }
  }

  #[test]
  fn probe8_until_matches_scalar_for_two_to_eight_needles() {
    let sets: [&[u8]; 7] = [
      b"\"\\",
      b"\r\n,",
      b" \t\r\n",
      b" \t\r\n,",
      b" \t\r\n,;",
      b"\x00\x01\x7F\x80\xFE\xFF,",
      b"\x00\x02\x04\x06\x08\x0A\x0C\x0E",
    ];
    for needles in sets {
      let fill = b'a';
      assert!(!needles.contains(&fill));
      for lane in 0..8usize {
        for byte in 0u8..=255 {
          let mut buf = [byte ^ 1; 8];
          buf[..lane].fill(fill);
          buf[lane] = byte;
          let got = probe8_until(&buf, needles);
          let exp = buf.iter().position(|b| needles.contains(b));
          assert_eq!(
            got, exp,
            "probe8_until mismatch for needles={needles:?} lane={lane} byte={byte:#x} buf={buf:?}"
          );
        }
      }
    }
  }
}
