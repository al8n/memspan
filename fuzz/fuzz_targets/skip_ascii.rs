//! `skip_ascii` against a plain scan.
//!
//! The whole input is the haystack, copied into a heap allocation of exactly
//! its length: a kernel that reads past its end leaves the allocation, and
//! AddressSanitizer stops the run.
#![no_main]

use libfuzzer_sys::fuzz_target;

/// The definition, as a plain scan.
fn oracle(haystack: &[u8]) -> usize {
  haystack
    .iter()
    .position(|byte| !byte.is_ascii())
    .unwrap_or(haystack.len())
}

fuzz_target!(|data: &[u8]| {
  let haystack: Box<[u8]> = data.to_vec().into_boxed_slice();

  assert_eq!(memspan::skip_ascii(&haystack), oracle(&haystack));
});
