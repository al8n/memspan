//! A `skip_class!` class against a plain scan: RFC 9110's `tchar`, the bytes
//! of an HTTP token, which mixes single bytes and ranges.
//!
//! The whole input is the haystack, copied into a heap allocation of exactly
//! its length: a kernel that reads past its end leaves the allocation, and
//! AddressSanitizer stops the run.
#![no_main]

use libfuzzer_sys::fuzz_target;

memspan::skip_class! {
  /// The leading run of `tchar` bytes.
  fn skip_tchar(
    bytes = [
      b'!', b'#', b'$', b'%', b'&', b'\'', b'*', b'+', b'-', b'.', b'^', b'_', b'`', b'|', b'~',
    ],
    ranges = [b'0'..=b'9', b'A'..=b'Z', b'a'..=b'z'],
  );
}

memspan::skip_class! {
  /// Nine distinct high-nibble rows (`TableForm::Universal`).
  fn skip_nine_rows(
    bytes = [0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88],
  );
}

/// `tchar`, spelt out independently of the class above.
fn is_tchar(byte: u8) -> bool {
  byte.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&byte)
}

/// The `NineRows` class, spelt out independently.
fn is_nine_rows(byte: u8) -> bool {
  matches!(byte, 0x00 | 0x11 | 0x22 | 0x33 | 0x44 | 0x55 | 0x66 | 0x77 | 0x88)
}

/// The definition, as a plain scan.
fn oracle(haystack: &[u8]) -> usize {
  haystack
    .iter()
    .position(|&byte| !is_tchar(byte))
    .unwrap_or(haystack.len())
}

fn oracle_nine_rows(haystack: &[u8]) -> usize {
  haystack
    .iter()
    .position(|&byte| !is_nine_rows(byte))
    .unwrap_or(haystack.len())
}

fuzz_target!(|data: &[u8]| {
  let haystack: Box<[u8]> = data.to_vec().into_boxed_slice();

  assert_eq!(skip_tchar(&haystack), oracle(&haystack));
  assert_eq!(skip_nine_rows(&haystack), oracle_nine_rows(&haystack));
});
