//! The initialized prefix, its boundary and the bytes behind it, through the
//! public API.

use std::mem::MaybeUninit;

use memspan::{ByteWriter, Class, ClassSpec, Room, Scanner, StrWriter, Tier, TierKind, WithTier};

const KINDS: [TierKind; 6] = [
  TierKind::Scalar,
  TierKind::Sse2,
  TierKind::Avx2,
  TierKind::Avx512,
  TierKind::Neon,
  TierKind::Simd128,
];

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

struct AsciiEightRows;

impl ClassSpec for AsciiEightRows {
  const CLASS: Class = Class::new(b"\x00\x11\x22\x33\x44\x55\x66\x77", &[]).unwrap();
}

struct NineRows;

impl ClassSpec for NineRows {
  const CLASS: Class = Class::new(b"\x00\x11\x22\x33\x44\x55\x66\x77\x88", &[]).unwrap();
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

#[cfg(feature = "std")]
fn detected() -> Option<Tier> {
  Some(Tier::detect())
}

#[cfg(not(feature = "std"))]
fn detected() -> Option<Tier> {
  None
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
macro_rules! all_detected {
  ($($feature:tt),+ $(,)?) => {
    true $(&& std::arch::is_x86_feature_detected!($feature))+
  };
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
fn assumed() -> Vec<Tier> {
  let mut out = Vec::new();
  let has_v3 = all_detected!(
    "avx",
    "avx2",
    "bmi1",
    "bmi2",
    "cmpxchg16b",
    "f16c",
    "fma",
    "fxsr",
    "lzcnt",
    "movbe",
    "popcnt",
    "sse",
    "sse2",
    "sse3",
    "sse4.1",
    "sse4.2",
    "ssse3",
    "xsave",
  );
  if has_v3 {
    // SAFETY: all 18 features of `x86-64-v3` were just confirmed via
    // `is_x86_feature_detected!` on the CPU running this test.
    out.push(unsafe { Tier::assume_x86_64_v3() });
  }
  let has_ice_lake = has_v3
    && all_detected!(
      "aes",
      "avx512bitalg",
      "avx512bw",
      "avx512cd",
      "avx512dq",
      "avx512f",
      "avx512ifma",
      "avx512vbmi",
      "avx512vbmi2",
      "avx512vl",
      "avx512vnni",
      "avx512vpopcntdq",
      "gfni",
      "pclmulqdq",
      "vaes",
      "vpclmulqdq",
    );
  if has_ice_lake {
    // SAFETY: all 34 features of the Ice Lake set were just confirmed via
    // `is_x86_feature_detected!` on the CPU running this test.
    out.push(unsafe { Tier::assume_ice_lake() });
  }
  out
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
fn assumed() -> Vec<Tier> {
  Vec::new()
}

fn active_tiers() -> Vec<Tier> {
  let roots = [Tier::scalar(), Tier::baseline(), Tier::current()]
    .into_iter()
    .chain(detected())
    .chain(assumed());
  let mut tiers = Vec::new();
  for root in roots {
    for tier in std::iter::once(root).chain(KINDS.map(|kind| root.at_most(kind))) {
      if !tiers.contains(&tier) {
        tiers.push(tier);
      }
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

#[test]
fn failed_push_leaves_spare_bytes_untouched() {
  const SENTINEL: u8 = 0xA5;

  let mut buf = [SENTINEL; 6];
  let mut writer = ByteWriter::new(Room::new(&mut buf));
  assert!(!writer.push(b"1234567"));
  assert!(writer.push(b"ab"));
  assert!(!writer.push(b"12345"));
  assert!(!writer.push(b"1234567890"));
  let (written, spare) = writer.into_parts();
  assert_eq!(written, b"ab");
  assert_eq!(spare.len(), 4);
  assert_eq!(&buf[..2], b"ab");
  assert_eq!(&buf[2..], &[SENTINEL; 4]);

  let mut str_buf = [SENTINEL; 6];
  let mut str_writer = StrWriter::new(Room::new(&mut str_buf));
  assert!(!str_writer.push("1234567"));
  assert!(str_writer.push("aé"));
  assert!(!str_writer.push("🦀"));
  assert!(!str_writer.push("abcd"));
  let (written, spare) = str_writer.into_parts();
  assert_eq!(written, "aé");
  assert_eq!(spare.len(), 3);
  assert_eq!(&str_buf[..3], "aé".as_bytes());
  assert_eq!(&str_buf[3..], &[SENTINEL; 3]);
}

#[test]
fn multi_block_64_byte_loop_mid_and_overlap_tail_with_into_parts() {
  // Lengths >= 160 force >= 2 iterations of the 64-byte `blocks` loop,
  // `mid_src` (192, 256), and overlapping `last_chunk::<32>` (161..191,
  // 193..223, 225..255, 257..265).
  let lengths: &[usize] = if cfg!(miri) {
    &[160, 161, 192, 193, 225, 256, 257, 265]
  } else {
    &[160, 161, 191, 192, 193, 223, 224, 225, 255, 256, 257, 265]
  };
  let tiers = active_tiers();

  for &len in lengths {
    let mut spots = vec![
      0usize,
      31,
      32,
      95,
      96,
      159,
      160,
      191,
      192,
      223,
      224,
      255,
      len - 1,
      len,
    ];
    spots.retain(|&p| p <= len);
    spots.sort_unstable();
    spots.dedup();

    let mut input = vec![b'x'; len].into_boxed_slice();
    let mut dst = Box::<[u8]>::new_uninit_slice(len);

    for at in spots {
      // `Backslash` on `ByteWriter` & `StrWriter` (both `push_until` and `push_until_in`)
      if at < len {
        input[at] = b'\\';
      }
      let text = std::str::from_utf8(&input).unwrap();

      dst.fill(MaybeUninit::uninit());
      let mut bytes = ByteWriter::new(Room::uninit(&mut dst));
      assert_eq!(bytes.push_until::<Backslash>(&input), at);
      let (written, spare) = bytes.into_parts();
      assert_eq!(written, &input[..at]);
      assert_eq!(spare.len(), len - at);
      if let Some(last) = written.last_mut() {
        *last = b'Z';
      }

      dst.fill(MaybeUninit::uninit());
      let mut str_writer = StrWriter::new(Room::uninit(&mut dst));
      assert_eq!(str_writer.push_until::<Backslash>(text), at);
      let (written, spare) = str_writer.into_parts();
      assert_eq!(written, &text[..at]);
      assert_eq!(spare.len(), len - at);
      written.make_ascii_uppercase();

      for &tier in &tiers {
        dst.fill(MaybeUninit::uninit());
        let mut bytes = ByteWriter::new(Room::uninit(&mut dst));
        let got = tier.dispatch(PushBytesIn::<Backslash> {
          writer: &mut bytes,
          bytes: &input,
          _class: std::marker::PhantomData,
        });
        assert_eq!(got, at, "bytes Backslash len={len} at={at} tier={tier:?}");
        let (written, spare) = bytes.into_parts();
        assert_eq!(written, &input[..at]);
        assert_eq!(spare.len(), len - at);

        dst.fill(MaybeUninit::uninit());
        let mut str_writer = StrWriter::new(Room::uninit(&mut dst));
        let got = tier.dispatch(PushStrIn::<Backslash> {
          writer: &mut str_writer,
          text,
          _class: std::marker::PhantomData,
        });
        assert_eq!(got, at, "str Backslash len={len} at={at} tier={tier:?}");
        let (written, spare) = str_writer.into_parts();
        assert_eq!(written, &text[..at]);
        assert_eq!(spare.len(), len - at);
      }

      // `AsciiEightRows` (8-row nibble-table ASCII class) on `StrWriter`.
      if at < len {
        input[at] = [0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77][at % 8];
      }
      let text = std::str::from_utf8(&input).unwrap();
      for &tier in &tiers {
        dst.fill(MaybeUninit::uninit());
        let mut str_writer = StrWriter::new(Room::uninit(&mut dst));
        let got = tier.dispatch(PushStrIn::<AsciiEightRows> {
          writer: &mut str_writer,
          text,
          _class: std::marker::PhantomData,
        });
        assert_eq!(
          got, at,
          "str AsciiEightRows len={len} at={at} tier={tier:?}"
        );
        let (written, spare) = str_writer.into_parts();
        assert_eq!(written, &text[..at]);
        assert_eq!(spare.len(), len - at);
      }

      // `NineRows` (9-row `Universal` nibble-table class) on `ByteWriter`.
      if at < len {
        input[at] = [0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88][at % 9];
      }
      for &tier in &tiers {
        dst.fill(MaybeUninit::uninit());
        let mut bytes = ByteWriter::new(Room::uninit(&mut dst));
        let got = tier.dispatch(PushBytesIn::<NineRows> {
          writer: &mut bytes,
          bytes: &input,
          _class: std::marker::PhantomData,
        });
        assert_eq!(got, at, "bytes NineRows len={len} at={at} tier={tier:?}");
        let (written, spare) = bytes.into_parts();
        assert_eq!(written, &input[..at]);
        assert_eq!(spare.len(), len - at);
      }

      if at < len {
        input[at] = b'x';
      }
    }
  }
}

#[test]
fn into_parts_across_all_copy_until_regimes_unaligned_and_truncate_regrow() {
  // Covers every `CopyUntil` size regime: 0, 1..=3, 4..=7, 8..=15, 16..=31,
  // 32..=63, 64..=159, and >= 160, at unaligned destination offsets.
  const LENS: &[usize] = &[
    0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 96, 128, 160, 192, 193, 255, 260,
  ];
  let offsets: &[usize] = if cfg!(miri) {
    &[0, 1, 15, 31]
  } else {
    &[0, 1, 3, 7, 15, 31, 63]
  };
  let tiers = active_tiers();

  for &offset in offsets {
    for &len in LENS {
      let mut input = vec![b'a'; len];
      if len > 0 {
        input[len - 1] = b',';
      }
      let want_stop = len.saturating_sub(1);
      let text = std::str::from_utf8(&input).unwrap();

      let mut backing = Box::<[u8]>::new_uninit_slice(offset + len + 4);
      let mut writer = StrWriter::new(Room::uninit(&mut backing[offset..]));
      assert_eq!(writer.push_until::<Separator>(text), want_stop);
      // Truncate partway and regrow with `push_until_in` past the old watermark.
      let cut = want_stop / 2;
      assert!(writer.truncate(cut));
      let mut no_delim = vec![b'b'; len];
      if len > 2 {
        no_delim[len - 1] = 0x7F;
      }
      let regrow_text = std::str::from_utf8(&no_delim).unwrap();
      let tier = tiers[len % tiers.len()];
      let added = tier.dispatch(PushStrIn::<Separator> {
        writer: &mut writer,
        text: regrow_text,
        _class: std::marker::PhantomData,
      });
      let expected_added = if len > 2 { len - 1 } else { len }.min(len + 4 - cut);
      assert_eq!(added, expected_added, "offset={offset} len={len}");
      let (written, spare) = writer.into_parts();
      assert_eq!(written.len(), cut + expected_added);
      assert_eq!(&written.as_bytes()[..cut], &input[..cut]);
      assert_eq!(&written.as_bytes()[cut..], &no_delim[..expected_added]);
      assert_eq!(spare.len(), len + 4 - (cut + expected_added));
      written.make_ascii_uppercase();

      // Same regime sweep on `ByteWriter` with `NineRows` (Universal table).
      let mut byte_in = vec![b'm'; len];
      if len > 0 {
        byte_in[len - 1] = 0x88;
      }
      backing.fill(MaybeUninit::uninit());
      let mut bwriter = ByteWriter::new(Room::uninit(&mut backing[offset..]));
      let got = tier.dispatch(PushBytesIn::<NineRows> {
        writer: &mut bwriter,
        bytes: &byte_in,
        _class: std::marker::PhantomData,
      });
      assert_eq!(got, want_stop, "NineRows offset={offset} len={len}");
      assert!(bwriter.truncate(cut));
      let regrow = vec![b'n'; len];
      let added = bwriter.push_until::<NineRows>(&regrow);
      let expected_b = len.min(len + 4 - cut);
      assert_eq!(added, expected_b);
      let (written, spare) = bwriter.into_parts();
      assert_eq!(written.len(), cut + expected_b);
      assert_eq!(&written[..cut], &byte_in[..cut]);
      assert_eq!(&written[cut..], &regrow[..expected_b]);
      assert_eq!(spare.len(), len + 4 - (cut + expected_b));
    }
  }
}

#[test]
fn capacity_cut_inside_utf8_character_across_multi_block_lengths() {
  let befores: &[usize] = if cfg!(miri) {
    &[159, 160, 191, 192, 224, 255, 256]
  } else {
    &[158, 159, 160, 190, 191, 192, 222, 223, 224, 254, 255, 256]
  };
  let tiers = active_tiers();

  for &before in befores {
    let start = "a".repeat(before);
    let input = format!("{start}é€🦀,more");
    for (extra, whole) in [0, 0, 2, 2, 2, 5, 5, 5, 5, 9, 9].into_iter().enumerate() {
      let want = format!("/{}", &input[..before + whole]);
      let mut buf = Box::<[u8]>::new_uninit_slice(before + extra + 1);
      let mut writer = StrWriter::new(Room::uninit(&mut buf));
      assert!(writer.push("/"));
      assert_eq!(writer.push_until::<Separator>(&input), before + whole);
      let (text, spare) = writer.into_parts();
      assert_eq!(text, want.as_str());
      assert_eq!(spare.len(), extra - whole);

      for &tier in &tiers {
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
        let (text, spare) = writer.into_parts();
        assert_eq!(text, want.as_str());
        assert_eq!(spare.len(), extra - whole);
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
