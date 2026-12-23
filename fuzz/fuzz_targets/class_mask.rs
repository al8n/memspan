//! `Scanner::class_mask` and `class_mask_32` against a plain loop, for a class
//! of each kind the kernels tell apart: compares, nibble tables, and the second
//! form of those tables.
//!
//! The first 64 bytes of the input are the block, and zeros fill a shorter one.
//! The block is a heap allocation of its own: a kernel that reads past its end
//! leaves the allocation, and AddressSanitizer stops the run.
#![no_main]

use libfuzzer_sys::fuzz_target;
use memspan::{Class, ClassSpec, Scanner, WithTier};

/// The delimiters of a header field.
struct Delimiter;

impl ClassSpec for Delimiter {
  const CLASS: Class = match Class::new(b":\r\n", &[]) {
    Some(class) => class,
    None => panic!("no range, so none has lo > hi"),
  };
}

/// RFC 9110's `tchar`.
struct Tchar;

impl ClassSpec for Tchar {
  const CLASS: Class = match Class::new(
    b"!#$%&'*+-.^_`|~",
    &[(b'0', b'9'), (b'A', b'Z'), (b'a', b'z')],
  ) {
    Some(class) => class,
    None => panic!("a range has lo > hi"),
  };
}

/// Nine distinct high-nibble rows.
struct NineRows;

impl ClassSpec for NineRows {
  const CLASS: Class = match Class::new(b"\x00\x11\x22\x33\x44\x55\x66\x77\x88", &[]) {
    Some(class) => class,
    None => panic!("no range, so none has lo > hi"),
  };
}

struct Masks<'a>(&'a [u8; 64]);

impl WithTier for Masks<'_> {
  type Output = [u64; 6];

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> [u64; 6] {
    let half = self.0.last_chunk().unwrap_or(&[0; 32]);
    [
      scan.class_mask::<Delimiter>(self.0),
      scan.class_mask::<Tchar>(self.0),
      scan.class_mask::<NineRows>(self.0),
      scan.class_mask_32::<Delimiter>(half).into(),
      scan.class_mask_32::<Tchar>(half).into(),
      scan.class_mask_32::<NineRows>(half).into(),
    ]
  }
}

/// The definition, spelt out independently of the classes above.
fn oracle(block: &[u8; 64]) -> [u64; 6] {
  let mut masks = [0; 6];
  for (i, &byte) in block.iter().enumerate() {
    let is_member = [
      matches!(byte, b':' | b'\r' | b'\n'),
      byte.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&byte),
      matches!(
        byte,
        0x00 | 0x11 | 0x22 | 0x33 | 0x44 | 0x55 | 0x66 | 0x77 | 0x88
      ),
    ];
    for (class, is_member) in is_member.into_iter().enumerate() {
      masks[class] |= u64::from(is_member) << i;
    }
  }
  for class in 0..3 {
    masks[class + 3] = masks[class] >> 32;
  }
  masks
}

fuzz_target!(|data: &[u8]| {
  let mut block = Box::new([0; 64]);
  for (slot, &byte) in block.iter_mut().zip(data) {
    *slot = byte;
  }
  assert_eq!(memspan::dispatch(Masks(&block)), oracle(&block));
});
