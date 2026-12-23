//! `Scanner::positions` against a plain loop.
//!
//! The input's first eight bytes are the mask and the next two the base, with
//! zeros for what is missing. The table is a heap allocation of its own: a
//! kernel that writes past its end leaves the allocation, and AddressSanitizer
//! stops the run.
#![no_main]

use libfuzzer_sys::fuzz_target;
use memspan::{Scanner, WithTier};

struct Positions<'a> {
  mask: u64,
  base: u16,
  out: &'a mut [u16; 64],
}

impl WithTier for Positions<'_> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    scan.positions(self.mask, self.base, self.out)
  }
}

fuzz_target!(|data: &[u8]| {
  let mut bytes = [0; 10];
  for (slot, &byte) in bytes.iter_mut().zip(data) {
    *slot = byte;
  }
  let [m0, m1, m2, m3, m4, m5, m6, m7, b0, b1] = bytes;
  let mask = u64::from_le_bytes([m0, m1, m2, m3, m4, m5, m6, m7]);
  let base = u16::from_le_bytes([b0, b1]);

  let mut out = Box::new([0; 64]);
  let count = memspan::dispatch(Positions {
    mask,
    base,
    out: &mut out,
  });

  let want: Vec<u16> = (0..64u16)
    .filter(|&bit| (mask >> bit) & 1 == 1)
    .map(|bit| base.wrapping_add(bit))
    .collect();
  assert_eq!(out[..count], want);
});
