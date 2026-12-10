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

/// `tchar`, spelt out independently of the class above.
fn is_tchar(byte: u8) -> bool {
  byte.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&byte)
}

/// The definition, as a plain scan.
fn oracle(haystack: &[u8]) -> usize {
  haystack
    .iter()
    .position(|&byte| !is_tchar(byte))
    .unwrap_or(haystack.len())
}

fuzz_target!(|data: &[u8]| {
  let haystack: Box<[u8]> = data.to_vec().into_boxed_slice();

  assert_eq!(skip_tchar(&haystack), oracle(&haystack));
});
