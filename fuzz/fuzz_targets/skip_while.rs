//! `skip_while` against a plain scan, with `u8`, `[u8; 2]`, `[u8; 4]`,
//! `[u8; 8]` and `&[u8]` needles.
//!
//! The input's first 16 bytes are the needle pool and the rest is the
//! haystack, copied into a heap allocation of exactly its length: a kernel that
//! reads past the haystack's end leaves the allocation, and AddressSanitizer
//! stops the run.
#![no_main]

use libfuzzer_sys::fuzz_target;

/// The definition, as a plain scan.
fn oracle(haystack: &[u8], needles: &[u8]) -> usize {
  haystack
    .iter()
    .position(|byte| !needles.contains(byte))
    .unwrap_or(haystack.len())
}

fuzz_target!(|data: &[u8]| {
  let Some((pool, rest)) = data.split_first_chunk::<16>() else {
    return;
  };
  let haystack: Box<[u8]> = rest.to_vec().into_boxed_slice();
  let p = *pool;

  assert_eq!(
    memspan::skip_while(&haystack, p[0]),
    oracle(&haystack, &p[..1])
  );
  assert_eq!(
    memspan::skip_while(&haystack, [p[0], p[1]]),
    oracle(&haystack, &p[..2])
  );
  assert_eq!(
    memspan::skip_while(&haystack, [p[0], p[1], p[2], p[3]]),
    oracle(&haystack, &p[..4])
  );
  let eight: [u8; 8] = core::array::from_fn(|i| p[i]);
  assert_eq!(
    memspan::skip_while(&haystack, eight),
    oracle(&haystack, &eight)
  );
  // Zero to sixteen needles, as many as the input says.
  let needles: &[u8] = &p[..usize::from(p[15]) % 17];
  assert_eq!(
    memspan::skip_while(&haystack, needles),
    oracle(&haystack, needles)
  );
});
