//! The initialized prefix and its boundary, through the public API.

use std::mem::MaybeUninit;

use memspan::{ByteRoom, Class, ClassSpec, Scanner, StrRoom, Tier, TierKind, WithTier};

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
  room: &'a mut ByteRoom<'b>,
  bytes: &'a [u8],
  _class: std::marker::PhantomData<C>,
}

impl<C: ClassSpec> WithTier for PushBytesIn<'_, '_, C> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    self.room.push_until_in::<C, _>(scan, self.bytes)
  }
}

struct PushStrIn<'a, 'b, C> {
  room: &'a mut StrRoom<'b>,
  text: &'a str,
  _class: std::marker::PhantomData<C>,
}

impl<C: ClassSpec> WithTier for PushStrIn<'_, '_, C> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    self.room.push_until_in::<C, _>(scan, self.text)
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
  let mut bytes = ByteRoom::new(&mut []);
  assert!(bytes.is_empty());
  assert!(bytes.push(b""));
  assert!(!bytes.push(b"x"));
  assert_eq!(bytes.push_until::<High>(b"x"), 0);
  for tier in active_tiers() {
    assert_eq!(
      tier.dispatch(PushBytesIn::<High> {
        room: &mut bytes,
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

  let mut text = StrRoom::new(&mut []);
  assert!(text.is_empty());
  assert!(text.push(""));
  assert!(!text.push("é"));
  assert_eq!(text.push_until::<Separator>("é"), 0);
  for tier in active_tiers() {
    assert_eq!(
      tier.dispatch(PushStrIn::<Separator> {
        room: &mut text,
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
  let mut room = ByteRoom::new(&mut buf);
  assert!(room.push(b"\xff"));
  assert_eq!(room.push_until::<High>(b"\xc3\xa9!"), 1);
  assert_eq!(room.push_until::<High>(b"\xff"), 0);
  assert_eq!(room.as_bytes(), b"\xff\xc3");
  assert_eq!(room.spare(), 4);
  assert!(!room.push(b"12345"));
  assert_eq!(room.as_bytes(), b"\xff\xc3");
  assert!(room.push(b"abcd"));
  assert_eq!(room.len(), 6);
  assert_eq!(room.spare(), 0);
  assert!(room.truncate(6));
  assert!(room.truncate(1));
  assert!(!room.truncate(2));
  assert!(!room.truncate(usize::MAX));
  assert_eq!(room.as_bytes(), b"\xff");
  assert_eq!(room.push_until::<High>(b"xy"), 2);
  let (first, spare) = room.into_parts();
  assert_eq!(spare.len(), 3);
  let mut second = ByteRoom::new(spare);
  assert_eq!(second.push_until::<High>(b"1234"), 3);
  first[0] = b'!';
  assert_eq!(first, b"!xy");
  assert_eq!(second.as_bytes(), b"123");
}

#[test]
fn only_whole_appends_and_character_boundaries_change_the_text() {
  let mut buf = [MaybeUninit::uninit(); 9];
  let mut room = StrRoom::new(&mut buf);
  assert!(room.push("aé"));
  assert!(!room.push("€🦀"));
  assert_eq!(room.as_str(), "aé");
  assert_eq!(room.spare(), 6);
  assert!(room.push("🦀!?"));
  assert!(!room.is_empty());
  assert_eq!(room.len(), 9);
  assert_eq!(room.spare(), 0);
  assert!(room.truncate(9));
  for invalid in [2, 4, 5, 6, 10, usize::MAX] {
    assert!(!room.truncate(invalid));
    assert_eq!(room.as_str(), "aé🦀!?");
  }
  assert!(room.truncate(3));
  assert!(!room.truncate(7));
  assert_eq!(room.push_until::<Separator>("€\nmore"), 3);
  let (first, spare) = room.into_parts();
  let mut second = StrRoom::new(spare);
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
      let mut room = StrRoom::new(&mut buf);
      assert!(room.push("/"));
      assert_eq!(room.push_until::<Separator>(&input), before + whole);
      assert_eq!(room.spare(), extra - whole);
      assert_eq!(room.as_str(), want);
      let (text, spare) = room.into_parts();
      assert_eq!(text, want.as_str());
      assert_eq!(spare.len(), extra - whole);

      for tier in active_tiers() {
        buf.fill(MaybeUninit::uninit());
        let mut room = StrRoom::new(&mut buf);
        assert!(room.push("/"));
        assert_eq!(
          tier.dispatch(PushStrIn::<Separator> {
            room: &mut room,
            text: &input,
            _class: std::marker::PhantomData,
          }),
          before + whole
        );
        assert_eq!(room.as_str(), want);
        assert_eq!(room.spare(), extra - whole);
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
    let mut room = StrRoom::new(&mut buf);
    assert!(room.push("!"));
    assert_eq!(room.push_until::<Separator>(text), at);
    assert_eq!(room.as_str(), format!("!{}", "x".repeat(at)));
    assert!(room.push("y"));
    assert_eq!(room.as_str(), format!("!{}y", "x".repeat(at)));

    input[at] = 0x80;
    let mut bytes = ByteRoom::new(&mut buf);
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
        let mut bytes = ByteRoom::new(&mut buf[..capacity + 1]);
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
        let mut text_room = StrRoom::new(&mut text_buf[..capacity + 1]);
        assert!(text_room.push("!"));
        assert_eq!(
          text_room.push_until::<Separator>(text),
          want,
          "text: len {len}, at {at}, capacity {capacity}"
        );
        assert_eq!(&text_room.as_str().as_bytes()[1..], &input[..want]);
        assert_eq!(text_room.spare(), capacity - want);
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
      // Single-octet class (`Backslash`) on both rooms, exact and padded capacity.
      if at < len {
        input[at] = b'\\';
      }
      let text = std::str::from_utf8(&input).unwrap();

      exact.fill(MaybeUninit::uninit());
      let mut bytes = ByteRoom::new(&mut exact);
      assert_eq!(
        bytes.push_until::<Backslash>(&input),
        at,
        "bytes push_until Backslash: len {len}, at {at}"
      );
      assert_eq!(bytes.as_bytes(), &input[..at]);
      assert_eq!(bytes.spare(), len - at);

      exact.fill(MaybeUninit::uninit());
      let mut str_room = StrRoom::new(&mut exact);
      assert_eq!(
        str_room.push_until::<Backslash>(text),
        at,
        "str push_until Backslash: len {len}, at {at}"
      );
      assert_eq!(str_room.as_str(), &text[..at]);
      assert_eq!(str_room.spare(), len - at);

      for &tier in &tiers {
        exact.fill(MaybeUninit::uninit());
        let mut bytes = ByteRoom::new(&mut exact);
        let got = tier.dispatch(PushBytesIn::<Backslash> {
          room: &mut bytes,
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
        let mut str_room = StrRoom::new(&mut padded);
        assert!(str_room.push("!"));
        let got = tier.dispatch(PushStrIn::<Backslash> {
          room: &mut str_room,
          text,
          _class: std::marker::PhantomData,
        });
        assert_eq!(
          got, at,
          "str push_until_in Backslash: tier {tier:?}, len {len}, at {at}"
        );
        assert_eq!(&str_room.as_str()[1..], &text[..at]);
        assert_eq!(str_room.spare(), len - at);

        shorter.fill(MaybeUninit::uninit());
        let want = at.min(shorter_cap);
        let mut bytes = ByteRoom::new(&mut shorter);
        let got = tier.dispatch(PushBytesIn::<Backslash> {
          room: &mut bytes,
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
          let mut bytes = ByteRoom::new(&mut exact);
          let got = tier.dispatch(PushBytesIn::<Backslash> {
            room: &mut bytes,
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

      // Multi-term ASCII class (`Separator`) on `StrRoom::push_until_in`.
      if at < len {
        input[at] = [b',', 0, 31, 127][at % 4];
      }
      let text = std::str::from_utf8(&input).unwrap();
      for &tier in &tiers {
        exact.fill(MaybeUninit::uninit());
        let mut str_room = StrRoom::new(&mut exact);
        let got = tier.dispatch(PushStrIn::<Separator> {
          room: &mut str_room,
          text,
          _class: std::marker::PhantomData,
        });
        assert_eq!(
          got, at,
          "str push_until_in Separator: tier {tier:?}, len {len}, at {at}"
        );
        assert_eq!(str_room.as_str(), &text[..at]);
      }

      // Non-ASCII class (`High`) on `ByteRoom::push_until_in`.
      if at < len {
        input[at] = [0x80, 0xbf, 0xff][at % 3];
      }
      for &tier in &tiers {
        exact.fill(MaybeUninit::uninit());
        let mut bytes = ByteRoom::new(&mut exact);
        let got = tier.dispatch(PushBytesIn::<High> {
          room: &mut bytes,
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

fn all_available_tiers() -> Vec<Tier> {
  let current = Tier::current();
  let mut tiers = vec![Tier::scalar()];
  for kind in [
    TierKind::Sse2,
    TierKind::Avx2,
    TierKind::Avx512,
    TierKind::Neon,
    TierKind::Simd128,
  ] {
    let tier = current.at_most(kind);
    if !tiers.contains(&tier) {
      tiers.push(tier);
    }
  }
  tiers
}

fn lend_ordinary_bytes(bytes: &mut [u8]) -> &mut [MaybeUninit<u8>] {
  // SAFETY: `MaybeUninit<u8>` has the same size and alignment as `u8`, the exclusive borrow covers
  // the full lifetime of the returned slice, and `StrRoom` promises to write only copies of bytes
  // from pushed `&str`s (never uninitialized bytes).
  unsafe {
    std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<MaybeUninit<u8>>(), bytes.len())
  }
}

fn assert_all_bytes_initialized_and_from(buf: &[u8], fill: u8, allowed: &[u8], ctx: &str) {
  for (idx, &raw) in buf.iter().enumerate() {
    let byte = std::hint::black_box(raw);
    assert!(
      byte == fill || allowed.contains(&byte),
      "{ctx}: byte at {idx} was {byte:#04x}, neither fill {fill:#04x} nor a byte of pushed text"
    );
  }
}

#[test]
fn str_room_stores_only_pushed_text_into_ordinary_bytes() {
  const FILL: u8 = 0xA5;
  let tiers = all_available_tiers();

  // 1. Every `StrRoom` method (`new`, `push` hit/miss, `push_until`, `push_until_in` at every
  // tier, `truncate` valid/invalid, `as_str`, `len`, `is_empty`, `spare`, `into_parts`, and a
  // chained `StrRoom::new(spare)`) on ordinary bytes of block-boundary sizes.
  let lifecycle_allowed = b"!abrestxy,\n\x7f\xc3\xa9\xe2\x82\xac\xf0\x9f\xa6\x80";
  for cap in [0, 1, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 96, 132] {
    let mut buf = vec![FILL; cap].into_boxed_slice();
    {
      let mut room = StrRoom::new(lend_ordinary_bytes(&mut buf));
      assert!(room.is_empty());
      assert_eq!(room.len(), 0);
      assert_eq!(room.spare(), cap);
      assert_eq!(room.as_str(), "");
      assert!(!room.push(&"x".repeat(cap + 1)));
      if cap >= 1 {
        assert!(room.push("!"));
      }
      let _ = room.push_until::<Separator>("aé,y");
      assert!(!room.truncate(room.len() + 1));
      if room.len() >= 1 {
        assert!(room.truncate(1));
      }
      let (written, spare) = room.into_parts();
      assert_eq!(written.len(), usize::from(cap >= 1));
      let mut next = StrRoom::new(spare);
      let _ = next.push("b");
      let _ = next.push_until::<Separator>("€🦀\nrest");
      let _ = next.into_parts();
    }
    assert_all_bytes_initialized_and_from(&buf, FILL, lifecycle_allowed, "lifecycle push_until");

    for &tier in &tiers {
      buf.fill(FILL);
      {
        let mut room = StrRoom::new(lend_ordinary_bytes(&mut buf));
        if cap >= 1 {
          assert!(room.push("!"));
        }
        let _ = tier.dispatch(PushStrIn::<Separator> {
          room: &mut room,
          text: "aé€🦀,y",
          _class: std::marker::PhantomData,
        });
        if room.len() >= 1 {
          assert!(room.truncate(1));
        }
        let (_, spare) = room.into_parts();
        let mut next = StrRoom::new(spare);
        let _ = tier.dispatch(PushStrIn::<Separator> {
          room: &mut next,
          text: "xy\x7fb",
          _class: std::marker::PhantomData,
        });
        let _ = next.into_parts();
      }
      assert_all_bytes_initialized_and_from(
        &buf,
        FILL,
        lifecycle_allowed,
        &format!("lifecycle push_until_in tier={tier:?} cap={cap}"),
      );
    }
  }

  // 2. Texts ending at every place of a block (`0..=132` natively, every chunk/tail boundary
  // under Miri), across exact, shorter, and spare-bearing ordinary buffers, and every tier.
  let lengths: Vec<usize> = if cfg!(miri) {
    vec![
      0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 95, 96, 97, 127, 128,
      130,
    ]
  } else {
    (0..=132).collect()
  };
  let block_allowed = b"!x,\x00\x1f\x7f";

  for len in lengths {
    let mut input = vec![b'x'; len];
    let mut positions: Vec<usize> = if cfg!(miri) {
      vec![0, 1, len / 2, len.saturating_sub(1), len]
    } else if len <= 68 {
      (0..=len).collect()
    } else {
      vec![
        0,
        1,
        7,
        8,
        15,
        16,
        31,
        32,
        33,
        63,
        64,
        65,
        95,
        96,
        len.saturating_sub(1),
        len,
      ]
    };
    positions.retain(|&p| p <= len);
    positions.sort_unstable();
    positions.dedup();

    let mut caps = vec![len, len + 17];
    if len > 0 {
      caps.push(len - 1);
    }

    for &at in &positions {
      if at < len {
        input[at] = [b',', 0x00, 0x1F, 0x7F][at % 4];
      }
      let text = std::str::from_utf8(&input).unwrap();

      for &cap in &caps {
        let want = at.min(cap);

        let mut buf = vec![FILL; cap].into_boxed_slice();
        {
          let mut room = StrRoom::new(lend_ordinary_bytes(&mut buf));
          assert_eq!(room.push_until::<Separator>(text), want);
          assert_eq!(room.as_str(), &text[..want]);
        }
        assert_all_bytes_initialized_and_from(
          &buf,
          FILL,
          block_allowed,
          &format!("push_until len={len} at={at} cap={cap}"),
        );

        for &tier in &tiers {
          buf.fill(FILL);
          {
            let mut room = StrRoom::new(lend_ordinary_bytes(&mut buf));
            let got = tier.dispatch(PushStrIn::<Separator> {
              room: &mut room,
              text,
              _class: std::marker::PhantomData,
            });
            assert_eq!(got, want);
            assert_eq!(room.as_str(), &text[..want]);
          }
          assert_all_bytes_initialized_and_from(
            &buf,
            FILL,
            block_allowed,
            &format!("push_until_in tier={tier:?} len={len} at={at} cap={cap}"),
          );
        }

        // Also test at offset 1 (unaligned destination behind a 1-byte `push`).
        let mut padded = vec![FILL; cap + 1].into_boxed_slice();
        for &tier in &tiers {
          padded.fill(FILL);
          {
            let mut room = StrRoom::new(lend_ordinary_bytes(&mut padded));
            assert!(room.push("!"));
            let got = tier.dispatch(PushStrIn::<Separator> {
              room: &mut room,
              text,
              _class: std::marker::PhantomData,
            });
            assert_eq!(got, want);
            assert_eq!(&room.as_str()[1..], &text[..want]);
          }
          assert_all_bytes_initialized_and_from(
            &padded,
            FILL,
            block_allowed,
            &format!("padded push_until_in tier={tier:?} len={len} at={at} cap={cap}"),
          );
        }
      }

      if at < len {
        input[at] = b'x';
      }
    }
  }

  // 3. Capacity cuts inside multi-byte UTF-8 characters (`é`, `€`, `🦀`): `CopyUntil` may write
  // leading UTF-8 bytes into spare room before `floor_char_boundary` trims the count, and every
  // byte must remain an initialized byte from the input.
  let utf8_allowed = b"!a\xc3\xa9\xe2\x82\xac\xf0\x9f\xa6\x80,more";
  let utf8_prefixes: &[usize] = if cfg!(miri) {
    &[0, 15, 31, 63, 64, 127]
  } else {
    &[0, 1, 3, 7, 15, 30, 31, 32, 62, 63, 64, 95, 126, 127, 128]
  };
  for &before in utf8_prefixes {
    let start = "a".repeat(before);
    let input = format!("{start}é€🦀,more");
    for (extra, whole) in [0, 0, 2, 2, 2, 5, 5, 5, 5, 9, 9].into_iter().enumerate() {
      let mut buf = vec![FILL; before + extra + 1].into_boxed_slice();
      {
        let mut room = StrRoom::new(lend_ordinary_bytes(&mut buf));
        assert!(room.push("!"));
        assert_eq!(room.push_until::<Separator>(&input), before + whole);
      }
      assert_all_bytes_initialized_and_from(
        &buf,
        FILL,
        utf8_allowed,
        &format!("utf8 push_until before={before} extra={extra}"),
      );

      for &tier in &tiers {
        buf.fill(FILL);
        {
          let mut room = StrRoom::new(lend_ordinary_bytes(&mut buf));
          assert!(room.push("!"));
          let got = tier.dispatch(PushStrIn::<Separator> {
            room: &mut room,
            text: &input,
            _class: std::marker::PhantomData,
          });
          assert_eq!(got, before + whole);
        }
        assert_all_bytes_initialized_and_from(
          &buf,
          FILL,
          utf8_allowed,
          &format!("utf8 push_until_in tier={tier:?} before={before} extra={extra}"),
        );
      }
    }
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
  StrRoom::new(&mut buf).push_until::<NonAscii>("Ā");
}
