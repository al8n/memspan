//! `skip_until_or_non_ascii` against a plain scan, with `u8`, `[u8; 4]` and
//! `&[u8]` needles.
//!
//! The input's first 8 bytes are the needle pool and the rest is the haystack,
//! copied into a heap allocation of exactly its length: a kernel that reads
//! past the haystack's end leaves the allocation, and AddressSanitizer stops
//! the run.
#![no_main]

use libfuzzer_sys::fuzz_target;

/// The definition, as a plain scan.
fn oracle(haystack: &[u8], needles: &[u8]) -> Option<usize> {
  haystack
    .iter()
    .position(|&byte| byte >= 0x80 || needles.contains(&byte))
}

fuzz_target!(|data: &[u8]| {
  let Some((pool, rest)) = data.split_first_chunk::<8>() else {
    return;
  };
  let haystack: Box<[u8]> = rest.to_vec().into_boxed_slice();
  let p = *pool;

  assert_eq!(
    memspan::skip_until_or_non_ascii(&haystack, p[0]),
    oracle(&haystack, &p[..1])
  );
  assert_eq!(
    memspan::skip_until_or_non_ascii(&haystack, [p[0], p[1], p[2], p[3]]),
    oracle(&haystack, &p[..4])
  );
  // Zero to eight needles, as many as the input says.
  let needles: &[u8] = &p[..usize::from(p[7]) % 9];
  assert_eq!(
    memspan::skip_until_or_non_ascii(&haystack, needles),
    oracle(&haystack, needles)
  );
});
