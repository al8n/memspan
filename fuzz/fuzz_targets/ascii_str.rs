//! `ascii_str` and `Scanner::ascii_str` against their definition.
//!
//! Each input is asked about as it is, and once more without its top bits, since few
//! inputs are ASCII by themselves.
#![no_main]

use libfuzzer_sys::fuzz_target;
use memspan::{Scanner, WithTier};

struct Text<'a>(&'a [u8]);

impl<'a> WithTier for Text<'a> {
  type Output = Option<&'a str>;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> Option<&'a str> {
    scan.ascii_str(self.0)
  }
}

fn check(haystack: &[u8]) {
  let is_ascii = haystack.iter().all(|&byte| byte < 0x80);
  let want = is_ascii.then_some(haystack);
  assert_eq!(memspan::ascii_str(haystack).map(str::as_bytes), want);
  assert_eq!(memspan::dispatch(Text(haystack)).map(str::as_bytes), want);
}

fuzz_target!(|data: &[u8]| {
  // Heap copies of just this length, so that an over-read leaves the allocation.
  let mut haystack: Box<[u8]> = data.into();
  check(&haystack);
  for byte in &mut haystack {
    *byte &= 0x7F;
  }
  check(&haystack);
});
