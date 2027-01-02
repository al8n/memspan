//! The baseline 16-byte class search against the class's stated parts.

use memspan::{Class, ClassSpec, first_of_class_16};

fn contains<C: ClassSpec>(byte: u8) -> bool {
  C::CLASS.bytes().contains(&byte)
    || C::CLASS
      .ranges()
      .iter()
      .any(|&(lo, hi)| (lo..=hi).contains(&byte))
}

fn check<C: ClassSpec>(name: &str) {
  let other = (0..=u8::MAX).find(|&byte| !contains::<C>(byte));
  let member = (0..=u8::MAX).find(|&byte| contains::<C>(byte));
  // A load past this block leaves its allocation under the memory tools.
  let mut block = Box::new([other.unwrap_or(0); 16]);

  if other.is_some() {
    assert_eq!(first_of_class_16::<C>(&block), 16, "{name}: no match");
  }

  let values: Vec<u8> = if cfg!(miri) {
    vec![
      0, 1, 15, 31, 32, 47, 57, 65, 90, 97, 122, 127, 128, 191, 240, 255,
    ]
  } else {
    (0..=u8::MAX).collect()
  };
  for value in values {
    for lane in 0..16 {
      block.fill(other.unwrap_or(0));
      block[lane] = value;
      let want = block
        .iter()
        .position(|&byte| contains::<C>(byte))
        .unwrap_or(16);
      assert_eq!(
        first_of_class_16::<C>(&block),
        want,
        "{name}: byte {value:#04x} at lane {lane}"
      );
    }
  }

  if let Some(member) = member {
    for first in 0..16 {
      for second in first..16 {
        block.fill(other.unwrap_or(0));
        block[first] = member;
        block[second] = member;
        let want = block
          .iter()
          .position(|&byte| contains::<C>(byte))
          .unwrap_or(16);
        assert_eq!(
          first_of_class_16::<C>(&block),
          want,
          "{name}: matches at {first} and {second}"
        );
      }
    }
  }
}

macro_rules! classes {
  ($($name:ident: $bytes:expr, $ranges:expr;)+) => {
    $(
      struct $name;

      impl ClassSpec for $name {
        const CLASS: Class = match Class::new($bytes, $ranges) {
          Some(class) => class,
          None => panic!("a range has lo > hi"),
        };
      }
    )+

    #[test]
    fn every_byte_and_lane_matches_a_plain_search() {
      $(check::<$name>(stringify!($name));)+
    }

    #[test]
    fn unaligned_offsets_and_poisoned_prefix_match_a_plain_search() {
      $(check_unaligned::<$name>(stringify!($name));)+
    }
  };
}

fn check_unaligned<C: ClassSpec>(name: &str) {
  let other = (0..=u8::MAX).find(|&byte| !contains::<C>(byte));
  let member = (0..=u8::MAX).find(|&byte| contains::<C>(byte));
  let offsets: Vec<usize> = if cfg!(miri) {
    vec![0, 1, 2, 3, 7, 8, 15, 16, 31]
  } else {
    (0..32).collect()
  };

  for offset in offsets {
    // Prefix before `offset` holds a matching byte (when the class has one) so
    // any under-read before `block[0]` would falsely match, while the allocation
    // ends flush with the 16-byte block.
    let mut backing = vec![member.unwrap_or(0xFF); offset + 16].into_boxed_slice();
    backing[offset..].fill(other.unwrap_or(0));

    if other.is_some() {
      let block = backing[offset..].first_chunk::<16>().unwrap();
      assert_eq!(
        first_of_class_16::<C>(block),
        16,
        "{name}: no match at offset={offset}"
      );
    }

    if let Some(m) = member {
      for lane in 0..16 {
        backing[offset..].fill(other.unwrap_or(0));
        backing[offset + lane] = m;
        let block = backing[offset..].first_chunk::<16>().unwrap();
        let want = block
          .iter()
          .position(|&byte| contains::<C>(byte))
          .unwrap_or(16);
        assert_eq!(
          first_of_class_16::<C>(block),
          want,
          "{name}: offset={offset} lane={lane}"
        );
      }
    }
  }
}

classes! {
  Empty: b"", &[];
  Every: b"", &[(0, 255)];
  Single: b":", &[];
  Mixed: b"\"\\", &[(0, 31)];
  Overlapping: b"k", &[(b'a', b'm'), (b'h', b'z'), (b'j', b'p')];
  High: b"\x80\xff", &[(0xf0, 0xfe)];
  AcrossAscii: b"", &[(0x7f, 0x81)];
  NineRows: b"\x00\x11\x22\x33\x44\x55\x66\x77\x88", &[];
}
