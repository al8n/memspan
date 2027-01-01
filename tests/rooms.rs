//! The initialized prefix, its boundary and the bytes behind it, through the
//! public API.

use std::mem::MaybeUninit;

use memspan::{ByteWriter, Class, ClassSpec, Room, Scanner, StrWriter, Tier, WithTier};

struct Separator;

impl ClassSpec for Separator {
  const CLASS: Class = Class::new(b",\x7f", &[(0, 31)]).unwrap();
}

struct High;

impl ClassSpec for High {
  const CLASS: Class = Class::new(&[0xff], &[(0x80, 0xbf)]).unwrap();
}

struct Backslash;

impl ClassSpec for Backslash {
  const CLASS: Class = Class::new(b"\\", &[]).unwrap();
}

struct PushBytesIn<'a, 'b, C> {
  writer: &'a mut ByteWriter<'b>,
  bytes: &'a [u8],
  _class: std::marker::PhantomData<C>,
}

impl<C: ClassSpec> WithTier for PushBytesIn<'_, '_, C> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    self.writer.push_until_in::<C, _>(scan, self.bytes)
  }
}

struct PushStrIn<'a, 'b, C> {
  writer: &'a mut StrWriter<'b>,
  text: &'a str,
  _class: std::marker::PhantomData<C>,
}

impl<C: ClassSpec> WithTier for PushStrIn<'_, '_, C> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    self.writer.push_until_in::<C, _>(scan, self.text)
  }
}

fn active_tiers() -> Vec<Tier> {
  let mut tiers = vec![Tier::scalar()];
  for tier in [Tier::baseline(), Tier::current()] {
    if !tiers.contains(&tier) {
      tiers.push(tier);
    }
  }
  tiers
}

#[test]
fn an_empty_room_accepts_only_empty_input() {
  let mut bytes = ByteWriter::new(Room::uninit(&mut []));
  assert!(bytes.is_empty());
  assert!(bytes.push(b""));
  assert!(!bytes.push(b"x"));
  assert_eq!(bytes.push_until::<High>(b"x"), 0);
  for tier in active_tiers() {
    assert_eq!(
      tier.dispatch(PushBytesIn::<High> {
        writer: &mut bytes,
        bytes: b"x",
        _class: std::marker::PhantomData,
      }),
      0
    );
  }
  assert!(bytes.truncate(0));
  assert!(!bytes.truncate(1));
  let (written, spare) = bytes.into_parts();
  assert!(written.is_empty() && spare.is_empty());

  let mut text = StrWriter::new(Room::uninit(&mut []));
  assert!(text.is_empty());
  assert!(text.push(""));
  assert!(!text.push("é"));
  assert_eq!(text.push_until::<Separator>("é"), 0);
  for tier in active_tiers() {
    assert_eq!(
      tier.dispatch(PushStrIn::<Separator> {
        writer: &mut text,
        text: "é",
        _class: std::marker::PhantomData,
      }),
      0
    );
  }
  assert!(text.truncate(0));
  assert!(!text.truncate(1));
  let (written, spare) = text.into_parts();
  assert!(written.is_empty() && spare.is_empty());
}

#[test]
fn bytes_accept_any_class_and_cannot_regrow_by_truncating() {
  let mut buf = [MaybeUninit::uninit(); 6];
  let mut writer = ByteWriter::new(Room::uninit(&mut buf));
  assert!(writer.push(b"\xff"));
  assert_eq!(writer.push_until::<High>(b"\xc3\xa9!"), 1);
  assert_eq!(writer.push_until::<High>(b"\xff"), 0);
  assert_eq!(writer.as_bytes(), b"\xff\xc3");
  assert_eq!(writer.spare(), 4);
  assert!(!writer.push(b"12345"));
  assert_eq!(writer.as_bytes(), b"\xff\xc3");
  assert!(writer.push(b"abcd"));
  assert_eq!(writer.len(), 6);
  assert_eq!(writer.spare(), 0);
  assert!(writer.truncate(6));
  assert!(writer.truncate(1));
  assert!(!writer.truncate(2));
  assert!(!writer.truncate(usize::MAX));
  assert_eq!(writer.as_bytes(), b"\xff");
  assert_eq!(writer.push_until::<High>(b"xy"), 2);
  let (first, spare) = writer.into_parts();
  assert_eq!(spare.len(), 3);
  let mut second = ByteWriter::new(spare);
  assert_eq!(second.push_until::<High>(b"1234"), 3);
  first[0] = b'!';
  assert_eq!(first, b"!xy");
  assert_eq!(second.as_bytes(), b"123");
}

#[test]
fn only_whole_appends_and_character_boundaries_change_the_text() {
  let mut buf = [MaybeUninit::uninit(); 9];
  let mut writer = StrWriter::new(Room::uninit(&mut buf));
  assert!(writer.push("aé"));
  assert!(!writer.push("€🦀"));
  assert_eq!(writer.as_str(), "aé");
  assert_eq!(writer.spare(), 6);
  assert!(writer.push("🦀!?"));
  assert!(!writer.is_empty());
  assert_eq!(writer.len(), 9);
  assert_eq!(writer.spare(), 0);
  assert!(writer.truncate(9));
  for invalid in [2, 4, 5, 6, 10, usize::MAX] {
    assert!(!writer.truncate(invalid));
    assert_eq!(writer.as_str(), "aé🦀!?");
  }
  assert!(writer.truncate(3));
  assert!(!writer.truncate(7));
  assert_eq!(writer.push_until::<Separator>("€\nmore"), 3);
  let (first, spare) = writer.into_parts();
  let mut second = StrWriter::new(spare);
  assert_eq!(second.spare(), 3);
  assert!(second.push("end"));
  first.make_ascii_uppercase();
  assert_eq!(first, "Aé€");
  assert_eq!(second.as_str(), "end");
}

#[test]
fn a_capacity_cut_inside_a_character_leaves_it_out() {
  // Place 2-, 3- and 4-byte characters across scalar, vector and block ends.
  for before in [0, 14, 30, 61, 62, 63, 64, 125, 126, 127, 128] {
    let start = "a".repeat(before);
    let input = format!("{start}é€🦀,more");
    for (extra, whole) in [0, 0, 2, 2, 2, 5, 5, 5, 5, 9, 9].into_iter().enumerate() {
      let want = format!("/{}", &input[..before + whole]);
      let mut buf = Box::<[u8]>::new_uninit_slice(before + extra + 1);
      let mut writer = StrWriter::new(Room::uninit(&mut buf));
      assert!(writer.push("/"));
      assert_eq!(writer.push_until::<Separator>(&input), before + whole);
      assert_eq!(writer.spare(), extra - whole);
      assert_eq!(writer.as_str(), want);
      let (text, spare) = writer.into_parts();
      assert_eq!(text, want.as_str());
      assert_eq!(spare.len(), extra - whole);

      for tier in active_tiers() {
        buf.fill(MaybeUninit::uninit());
        let mut writer = StrWriter::new(Room::uninit(&mut buf));
        assert!(writer.push("/"));
        assert_eq!(
          tier.dispatch(PushStrIn::<Separator> {
            writer: &mut writer,
            text: &input,
            _class: std::marker::PhantomData,
          }),
          before + whole
        );
        assert_eq!(writer.as_str(), want);
        assert_eq!(writer.spare(), extra - whole);
      }
    }
  }
}

#[test]
fn first_delimiter_in_every_lane_and_in_the_tail() {
  for at in 0..=135 {
    let mut input = [b'x'; 137];
    input[at] = [b',', 0, 31, 127][at % 4];
    input[136] = b',';
    let text = std::str::from_utf8(&input).unwrap();
    let mut buf = [MaybeUninit::uninit(); 138];
    let mut writer = StrWriter::new(Room::uninit(&mut buf));
    assert!(writer.push("!"));
    assert_eq!(writer.push_until::<Separator>(text), at);
    assert_eq!(writer.as_str(), format!("!{}", "x".repeat(at)));
    assert!(writer.push("y"));
    assert_eq!(writer.as_str(), format!("!{}y", "x".repeat(at)));

    input[at] = 0x80;
    let mut bytes = ByteWriter::new(Room::uninit(&mut buf));
    assert_eq!(bytes.push_until::<High>(&input), at);
    assert_eq!(bytes.as_bytes(), &input[..at]);
  }
}

#[test]
fn short_tails_stop_at_the_first_match_or_capacity() {
  let lengths: Vec<usize> = if cfg!(miri) {
    vec![
      0, 1, 14, 15, 16, 17, 30, 31, 32, 33, 46, 47, 48, 49, 62, 63, 64, 65,
    ]
  } else {
    (0..=65).collect()
  };

  for len in lengths {
    for at in 0..=len {
      for capacity in [len.saturating_sub(1), len, len + 1] {
        let want = at.min(capacity);
        let mut input = vec![b'x'; len + 1];
        input[at] = 0xff;
        input[len] = 0xff;
        let mut buf = [MaybeUninit::uninit(); 67];
        let mut bytes = ByteWriter::new(Room::uninit(&mut buf[..capacity + 1]));
        assert!(bytes.push(b"!"));
        assert_eq!(
          bytes.push_until::<High>(&input),
          want,
          "bytes: len {len}, at {at}, capacity {capacity}"
        );
        assert_eq!(&bytes.as_bytes()[1..], &input[..want]);
        assert_eq!(bytes.spare(), capacity - want);

        input[at] = b',';
        input[len] = b',';
        let text = std::str::from_utf8(&input).unwrap();
        let mut text_buf = [MaybeUninit::uninit(); 67];
        let mut text_writer = StrWriter::new(Room::uninit(&mut text_buf[..capacity + 1]));
        assert!(text_writer.push("!"));
        assert_eq!(
          text_writer.push_until::<Separator>(text),
          want,
          "text: len {len}, at {at}, capacity {capacity}"
        );
        assert_eq!(&text_writer.as_str().as_bytes()[1..], &input[..want]);
        assert_eq!(text_writer.spare(), capacity - want);
      }
    }
  }
}

#[test]
fn every_length_up_to_130_with_match_everywhere_and_none() {
  let lengths: Vec<usize> = if cfg!(miri) {
    vec![
      0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 96, 128, 130,
    ]
  } else {
    (0..=130).collect()
  };
  let tiers = if cfg!(miri) {
    vec![Tier::current()]
  } else {
    active_tiers()
  };

  for len in lengths {
    // Exact-sized heap allocations catch any over-read or over-write under
    // ASan, Valgrind and Miri.
    let mut input = vec![b'x'; len].into_boxed_slice();
    let mut exact = Box::<[u8]>::new_uninit_slice(len);
    let mut padded = Box::<[u8]>::new_uninit_slice(len + 1);
    let shorter_cap = len.saturating_sub(1);
    let mut shorter = Box::<[u8]>::new_uninit_slice(shorter_cap);

    // `at == len` has no match in `input`; `at < len` puts the first match at `at`.
    let positions: Vec<usize> = if cfg!(miri) && len > 17 {
      let mut pts = vec![
        0,
        1,
        3,
        4,
        7,
        8,
        15,
        16,
        31,
        32,
        63,
        64,
        95,
        96,
        len - 2,
        len - 1,
        len,
      ];
      pts.retain(|&p| p <= len);
      pts.sort_unstable();
      pts.dedup();
      pts
    } else {
      (0..=len).collect()
    };

    for at in positions {
      // Single-octet class (`Backslash`) on both writers, exact and padded capacity.
      if at < len {
        input[at] = b'\\';
      }
      let text = std::str::from_utf8(&input).unwrap();

      exact.fill(MaybeUninit::uninit());
      let mut bytes = ByteWriter::new(Room::uninit(&mut exact));
      assert_eq!(
        bytes.push_until::<Backslash>(&input),
        at,
        "bytes push_until Backslash: len {len}, at {at}"
      );
      assert_eq!(bytes.as_bytes(), &input[..at]);
      assert_eq!(bytes.spare(), len - at);

      exact.fill(MaybeUninit::uninit());
      let mut str_writer = StrWriter::new(Room::uninit(&mut exact));
      assert_eq!(
        str_writer.push_until::<Backslash>(text),
        at,
        "str push_until Backslash: len {len}, at {at}"
      );
      assert_eq!(str_writer.as_str(), &text[..at]);
      assert_eq!(str_writer.spare(), len - at);

      for &tier in &tiers {
        exact.fill(MaybeUninit::uninit());
        let mut bytes = ByteWriter::new(Room::uninit(&mut exact));
        let got = tier.dispatch(PushBytesIn::<Backslash> {
          writer: &mut bytes,
          bytes: &input,
          _class: std::marker::PhantomData,
        });
        assert_eq!(
          got, at,
          "bytes push_until_in Backslash: tier {tier:?}, len {len}, at {at}"
        );
        assert_eq!(bytes.as_bytes(), &input[..at]);
        assert_eq!(bytes.spare(), len - at);

        padded.fill(MaybeUninit::uninit());
        let mut str_writer = StrWriter::new(Room::uninit(&mut padded));
        assert!(str_writer.push("!"));
        let got = tier.dispatch(PushStrIn::<Backslash> {
          writer: &mut str_writer,
          text,
          _class: std::marker::PhantomData,
        });
        assert_eq!(
          got, at,
          "str push_until_in Backslash: tier {tier:?}, len {len}, at {at}"
        );
        assert_eq!(&str_writer.as_str()[1..], &text[..at]);
        assert_eq!(str_writer.spare(), len - at);

        shorter.fill(MaybeUninit::uninit());
        let want = at.min(shorter_cap);
        let mut bytes = ByteWriter::new(Room::uninit(&mut shorter));
        let got = tier.dispatch(PushBytesIn::<Backslash> {
          writer: &mut bytes,
          bytes: &input,
          _class: std::marker::PhantomData,
        });
        assert_eq!(
          got, want,
          "bytes push_until_in cap cut: tier {tier:?}, len {len}, at {at}, cap {shorter_cap}"
        );
        assert_eq!(bytes.as_bytes(), &input[..want]);
        assert_eq!(bytes.spare(), shorter_cap - want);
      }

      if at + 1 < len {
        input[len - 1] = b'\\';
        for &tier in &tiers {
          exact.fill(MaybeUninit::uninit());
          let mut bytes = ByteWriter::new(Room::uninit(&mut exact));
          let got = tier.dispatch(PushBytesIn::<Backslash> {
            writer: &mut bytes,
            bytes: &input,
            _class: std::marker::PhantomData,
          });
          assert_eq!(
            got, at,
            "bytes push_until_in second match: tier {tier:?}, len {len}, at {at}"
          );
          assert_eq!(bytes.as_bytes(), &input[..at]);
        }
        input[len - 1] = b'x';
      }

      // Multi-term ASCII class (`Separator`) on `StrWriter::push_until_in`.
      if at < len {
        input[at] = [b',', 0, 31, 127][at % 4];
      }
      let text = std::str::from_utf8(&input).unwrap();
      for &tier in &tiers {
        exact.fill(MaybeUninit::uninit());
        let mut str_writer = StrWriter::new(Room::uninit(&mut exact));
        let got = tier.dispatch(PushStrIn::<Separator> {
          writer: &mut str_writer,
          text,
          _class: std::marker::PhantomData,
        });
        assert_eq!(
          got, at,
          "str push_until_in Separator: tier {tier:?}, len {len}, at {at}"
        );
        assert_eq!(str_writer.as_str(), &text[..at]);
      }

      // Non-ASCII class (`High`) on `ByteWriter::push_until_in`.
      if at < len {
        input[at] = [0x80, 0xbf, 0xff][at % 3];
      }
      for &tier in &tiers {
        exact.fill(MaybeUninit::uninit());
        let mut bytes = ByteWriter::new(Room::uninit(&mut exact));
        let got = tier.dispatch(PushBytesIn::<High> {
          writer: &mut bytes,
          bytes: &input,
          _class: std::marker::PhantomData,
        });
        assert_eq!(
          got, at,
          "bytes push_until_in High: tier {tier:?}, len {len}, at {at}"
        );
        assert_eq!(bytes.as_bytes(), &input[..at]);
      }

      if at < len {
        input[at] = b'x';
      }
    }
  }
}

/// `Room` and the constructors over it, evaluated by the compiler.
const _: () = {
  let mut plain = [0u8; 2];
  let mut blank = [MaybeUninit::uninit(); 2];
  assert!(Room::new(&mut plain).len() == 2 && !Room::uninit(&mut blank).is_empty());
  assert!(ByteWriter::new(Room::new(&mut plain)).spare() == 2);
  assert!(StrWriter::new(Room::uninit(&mut blank)).spare() == 2);
};

#[test]
fn into_room_returns_the_whole_room() {
  // Pin the return types so `into_room` cannot regress to exposing `[MaybeUninit<u8>]`.
  let _: fn(ByteWriter<'static>) -> &'static mut Room = ByteWriter::into_room;
  let _: fn(StrWriter<'static>) -> &'static mut Room = StrWriter::into_room;

  let mut empty = [MaybeUninit::uninit(); 0];
  let room: &mut Room = ByteWriter::new(Room::uninit(&mut empty)).into_room();
  assert_eq!(room.len(), 0);
  let room: &mut Room = StrWriter::new(room).into_room();
  assert_eq!(room.len(), 0);

  let mut buf = [MaybeUninit::uninit(); 8];
  let mut bytes = ByteWriter::new(Room::uninit(&mut buf));
  assert!(bytes.push(b"abc"));
  assert_eq!(bytes.len(), 3);
  let whole: &mut Room = bytes.into_room();
  assert_eq!(whole.len(), 8);
  let mut reused = ByteWriter::new(whole);
  assert!(reused.push(b"12345678"));
  assert_eq!(reused.as_bytes(), b"12345678");
  let whole: &mut Room = reused.into_room();
  assert_eq!(whole.len(), 8);

  let mut text = StrWriter::new(whole);
  assert!(text.push("café"));
  assert_eq!(text.len(), 5);
  let whole: &mut Room = text.into_room();
  assert_eq!(whole.len(), 8);
  let mut reused = StrWriter::new(whole);
  assert!(reused.push("abcdefgh"));
  assert_eq!(reused.as_str(), "abcdefgh");
  assert_eq!(reused.into_room().len(), 8);

  let mut plain = [OLD; 8];
  let mut bytes = ByteWriter::new(Room::new(&mut plain));
  assert!(bytes.push(b"abc"));
  let whole: &mut Room = bytes.into_room();
  let mut text = StrWriter::new(whole);
  assert!(text.push("café"));
  assert_eq!(text.into_room().len(), 8);
  assert_eq!(&plain[..5], "café".as_bytes());
  assert_eq!(&plain[5..], &[OLD; 3]);
}

#[test]
fn a_room_has_the_length_of_what_was_lent() {
  let mut plain = [0u8; 5];
  let mut blank = [MaybeUninit::uninit(); 5];
  for from in 0..=5 {
    for room in [
      Room::new(&mut plain[from..]),
      Room::uninit(&mut blank[from..]),
    ] {
      assert_eq!(room.len(), 5 - from);
      assert_eq!(room.is_empty(), from == 5);
      assert_eq!(format!("{room:?}"), format!("Room {{ len: {} }}", 5 - from));
    }
  }
}

/// What plain bytes hold before they are lent. No UTF-8 contains it.
const OLD: u8 = 0xf8;

/// The four ways to copy a text up to a class.
const COPIES: [fn(Tier, &str, &mut Room) -> usize; 4] = [
  |_, text, room| ByteWriter::new(room).push_until::<Separator>(text.as_bytes()),
  |_, text, room| StrWriter::new(room).push_until::<Separator>(text),
  |tier, text, room| {
    tier.dispatch(PushBytesIn::<Separator> {
      writer: &mut ByteWriter::new(room),
      bytes: text.as_bytes(),
      _class: std::marker::PhantomData,
    })
  },
  |tier, text, room| {
    tier.dispatch(PushStrIn::<Separator> {
      writer: &mut StrWriter::new(room),
      text,
      _class: std::marker::PhantomData,
    })
  },
];

/// Lends `capacity` plain bytes to a copy of `text`, whose first separator is at
/// `at`, and then reads every one of them, as their owner may.
///
/// Each is the byte that `text` has in that place, or `OLD` behind the count. To
/// compare a byte is to branch on it: that is where Miri and MemorySanitizer
/// report one that lost its value.
fn lend_and_read(text: &str, at: usize, capacity: usize, copy: impl FnOnce(&mut Room) -> usize) {
  let mut plain = vec![OLD; capacity].into_boxed_slice();
  let count = copy(Room::new(&mut plain));
  // Short of the separator or the capacity by three bytes at most, those of a
  // character that did not fit.
  let end = at.min(capacity);
  assert!((end.saturating_sub(3)..=end).contains(&count));
  for (i, &byte) in plain.iter().enumerate() {
    assert!(
      text.as_bytes().get(i) == Some(&byte) || (i >= count && byte == OLD),
      "{byte:#04x} at {i} of {capacity}, behind {count} bytes of {text:?}"
    );
  }
}

/// Each leg of Miri has a tier of its own, the current one.
fn tiers_to_lend_at() -> Vec<Tier> {
  if cfg!(miri) {
    vec![Tier::current()]
  } else {
    active_tiers()
  }
}

#[test]
fn plain_bytes_stay_readable_behind_a_match_in_every_place() {
  // A copy of 130 bytes takes 32, a block of 64, 32 more and the last 32 once
  // again. Under Miri, one length stands for each of the shorter forms.
  let lengths: Vec<usize> = if cfg!(miri) {
    vec![3, 7, 15, 31, 130]
  } else {
    (1..=130).collect()
  };
  for len in lengths {
    // 23 letters fit no chunk evenly, so a byte from the wrong place is noticed.
    let letters: String = ('a'..='w').cycle().take(len).collect();
    for at in 0..=len {
      let mut text = letters.clone();
      if at < len {
        text.replace_range(at..=at, ",");
      }
      for tier in tiers_to_lend_at() {
        for (i, copy) in COPIES.iter().enumerate() {
          // Miri is slow, so there the four take turns.
          if !cfg!(miri) || at % COPIES.len() == i {
            // One more block, for a store that is wider than what is left.
            lend_and_read(&text, at, len + 64, |room| copy(tier, &text, room));
          }
        }
      }
    }
  }
}

#[test]
fn plain_bytes_stay_readable_where_the_capacity_cuts_a_character() {
  // Nine bytes, so the cut wanders through the characters and the chunks.
  let text = "é€🦀".repeat(15);
  for capacity in (0..=130).step_by(if cfg!(miri) { 13 } else { 1 }) {
    for tier in tiers_to_lend_at() {
      for copy in COPIES {
        lend_and_read(&text, text.len(), capacity, |room| copy(tier, &text, room));
      }
    }
  }
}

#[test]
fn plain_bytes_stay_readable_behind_two_writers() {
  let mut plain = [OLD; 24];
  let mut bytes = ByteWriter::new(Room::new(&mut plain));
  assert!(bytes.push(b"\0\xffmore, to be cut off"));
  assert!(!bytes.push(b"long"));
  assert!(bytes.truncate(2));
  let (bytes, spare) = bytes.into_parts();
  let mut text = StrWriter::new(spare);
  assert_eq!(text.push_until::<Separator>("café, then tea"), 5);
  assert!(text.truncate(3));
  let (text, spare) = text.into_parts();
  assert_eq!((&*bytes, &*text, spare.len()), (&b"\0\xff"[..], "caf", 19));
  assert_eq!(&plain[..5], b"\0\xffcaf");
  // Passed over by the scan, cut off by `truncate`, or never written.
  for byte in &plain[5..] {
    assert!(*byte == OLD || "café, then tea off".as_bytes().contains(byte));
  }
}

#[cfg(any(memspan_room_non_ascii = "byte", memspan_room_non_ascii = "range"))]
#[test]
fn a_non_ascii_class_must_fail_to_compile() {
  struct NonAscii;
  impl ClassSpec for NonAscii {
    #[cfg(memspan_room_non_ascii = "byte")]
    const CLASS: Class = Class::new(&[0xff], &[]).unwrap();
    #[cfg(memspan_room_non_ascii = "range")]
    const CLASS: Class = Class::new(&[], &[(0x7f, 0x80)]).unwrap();
  }
  let mut buf = [MaybeUninit::uninit(); 2];
  StrWriter::new(Room::uninit(&mut buf)).push_until::<NonAscii>("Ā");
}
