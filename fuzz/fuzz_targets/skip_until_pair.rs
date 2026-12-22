//! `skip_until_pair` against a plain scan: the plain function, and at every tier
//! this CPU has, `skip_until_pair_with` and the `Scanner` method.
//!
//! The input's first two bytes are the pair and the rest is the haystack,
//! copied into a heap allocation of exactly its length: a kernel that reads
//! past the haystack's end leaves the allocation, and AddressSanitizer stops
//! the run. Each haystack is scanned for that pair, for its first byte twice,
//! and for the haystack's own last two bytes, which are sure to be found.
#![no_main]

use libfuzzer_sys::fuzz_target;
use memspan::{Scanner, Tier, TierKind, WithTier};

const KINDS: [TierKind; 6] = [
  TierKind::Scalar,
  TierKind::Sse2,
  TierKind::Avx2,
  TierKind::Avx512,
  TierKind::Neon,
  TierKind::Simd128,
];

/// The definition, as a plain scan.
fn oracle(haystack: &[u8], first: u8, second: u8) -> Option<usize> {
  haystack
    .windows(2)
    .position(|window| window == [first, second])
}

/// `skip_until_pair` inside a dispatched region.
struct Scoped<'a> {
  haystack: &'a [u8],
  first: u8,
  second: u8,
}

impl WithTier for Scoped<'_> {
  type Output = Option<usize>;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> Option<usize> {
    scan.skip_until_pair(self.haystack, self.first, self.second)
  }
}

fn check(haystack: &[u8], first: u8, second: u8) {
  let want = oracle(haystack, first, second);
  assert_eq!(memspan::skip_until_pair(haystack, first, second), want);

  let current = Tier::current();
  for kind in KINDS {
    let tier = current.at_most(kind);
    // A kind this CPU does not have leaves the tier as it was.
    if tier.kind() != kind {
      continue;
    }
    assert_eq!(
      memspan::skip_until_pair_with(tier, haystack, first, second),
      want,
      "skip_until_pair_with at {kind:?}"
    );
    let scoped = Scoped {
      haystack,
      first,
      second,
    };
    assert_eq!(tier.dispatch(scoped), want, "Scanner at {kind:?}");
  }
}

fuzz_target!(|data: &[u8]| {
  let Some((&[first, second], rest)) = data.split_first_chunk::<2>() else {
    return;
  };
  let haystack: Box<[u8]> = rest.to_vec().into_boxed_slice();

  check(&haystack, first, second);
  check(&haystack, first, first);
  if let Some(&[first, second]) = haystack.last_chunk::<2>() {
    check(&haystack, first, second);
  }
});
