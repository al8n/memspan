//! Class masks and the 16-byte search against plain loops, for a class
//! of each kind the kernels tell apart: compares, nibble tables, and the second
//! form of those tables.
//!
//! The first 64 bytes of the input are the block, and zeros fill a shorter one.
//! The block is a heap allocation of its own: a kernel that reads past its end
//! leaves the allocation, and AddressSanitizer stops the run.
#![no_main]

use libfuzzer_sys::fuzz_target;
use memspan::{ByteWriter, Class, ClassSpec, Room, Scanner, StrWriter, WithTier};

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

fn in_nine_rows(byte: u8) -> bool {
  matches!(
    byte,
    0x00 | 0x11 | 0x22 | 0x33 | 0x44 | 0x55 | 0x66 | 0x77 | 0x88
  )
}

/// The definition, spelt out independently of the classes above.
fn oracle(block: &[u8; 64]) -> [u64; 6] {
  let mut masks = [0; 6];
  for (i, &byte) in block.iter().enumerate() {
    let is_member = [
      matches!(byte, b':' | b'\r' | b'\n'),
      byte.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&byte),
      in_nine_rows(byte),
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

/// A single-byte delimiter class.
struct Backslash;

impl ClassSpec for Backslash {
  const CLASS: Class = match Class::new(b"\\", &[]) {
    Some(class) => class,
    None => panic!("no range, so none has lo > hi"),
  };
}

struct RoomsIn<'a> {
  input: &'a [u8],
  text: &'a str,
  capacity: usize,
  want_nine: usize,
  want_backslash: usize,
  want_delim: usize,
}

impl WithTier for RoomsIn<'_> {
  type Output = ();

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) {
    let mut buf = Box::<[u8]>::new_uninit_slice(self.capacity);

    let mut bytes = ByteWriter::new(Room::uninit(&mut buf));
    assert_eq!(
      bytes.push_until_in::<NineRows, _>(scan, self.input),
      self.want_nine
    );
    assert_eq!(bytes.as_bytes(), &self.input[..self.want_nine]);

    let mut bytes = ByteWriter::new(Room::uninit(&mut buf));
    assert_eq!(
      bytes.push_until_in::<Backslash, _>(scan, self.input),
      self.want_backslash
    );
    assert_eq!(bytes.as_bytes(), &self.input[..self.want_backslash]);

    let mut text = StrWriter::new(Room::uninit(&mut buf));
    assert_eq!(
      text.push_until_in::<Delimiter, _>(scan, self.text),
      self.want_delim
    );
    let (written, spare) = text.into_parts();
    assert_eq!(written, &self.text[..self.want_delim]);
    assert_eq!(spare.len(), self.capacity - self.want_delim);
  }
}

/// The prefix before a match, subject to a byte limit. Use characters for
/// the text oracle so the limit can fall partway through a UTF-8 encoding.
fn rooms(input: &[u8], capacity: usize) {
  let mut buf = Box::<[u8]>::new_uninit_slice(capacity);
  let mut bytes = ByteWriter::new(Room::uninit(&mut buf));
  let want_nine = input
    .iter()
    .take(capacity)
    .take_while(|&&byte| !in_nine_rows(byte))
    .count();
  assert_eq!(bytes.push_until::<NineRows>(input), want_nine);
  assert_eq!(bytes.as_bytes(), &input[..want_nine]);

  let want_backslash = input
    .iter()
    .take(capacity)
    .take_while(|&&byte| byte != b'\\')
    .count();
  let mut bytes = ByteWriter::new(Room::uninit(&mut buf));
  assert_eq!(bytes.push_until::<Backslash>(input), want_backslash);
  assert_eq!(bytes.as_bytes(), &input[..want_backslash]);

  let text_input = String::from_utf8_lossy(input);
  let mut text = StrWriter::new(Room::uninit(&mut buf));
  let want_delim = text_input
    .char_indices()
    .find(|&(i, c)| i + c.len_utf8() > capacity || matches!(c, ':' | '\r' | '\n'))
    .map_or(text_input.len(), |(i, _)| i);
  assert_eq!(text.push_until::<Delimiter>(&text_input), want_delim);
  let (written, spare) = text.into_parts();
  assert_eq!(written, &text_input[..want_delim]);
  assert_eq!(spare.len(), capacity - want_delim);

  memspan::dispatch(RoomsIn {
    input,
    text: &text_input,
    capacity,
    want_nine,
    want_backslash,
    want_delim,
  });
}

fuzz_target!(|data: &[u8]| {
  let mut block = Box::new([0; 64]);
  for (slot, &byte) in block.iter_mut().zip(data) {
    *slot = byte;
  }
  assert_eq!(memspan::dispatch(Masks(&block)), oracle(&block));
  let first = block.first_chunk::<16>().unwrap();
  let want_first = first.iter().position(|&b| in_nine_rows(b)).unwrap_or(16);
  assert_eq!(memspan::first_of_class_16::<NineRows>(first), want_first);
  if let Some((&capacity, input)) = data.split_first() {
    rooms(input, usize::from(capacity));
  }
});
