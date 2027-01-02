//! Coverage for the public `skip_class!` macro. We define three custom
//! classes that exercise the bytes-only, ranges-only, and mixed paths, then
//! run the same byte-table + miss-position checks the built-in fns get.

memspan::skip_class! {
  /// Whitespace plus a comma separator.
  pub fn skip_ws_and_comma(bytes = [b' ', b'\t', b'\r', b'\n', b',']);
}

memspan::skip_class! {
  /// Lowercase ASCII letters only.
  pub fn skip_lowercase(ranges = [b'a'..=b'z']);
}

memspan::skip_class! {
  /// Alphanumeric plus a few punctuation bytes.
  pub fn skip_punct_ident(
    bytes = [b'_', b'-', b'!', b'?'],
    ranges = [b'a'..=b'z', b'A'..=b'Z', b'0'..=b'9'],
  );
}

memspan::skip_class! {
  /// Nine distinct high-nibble rows (including high-bit 0x88) — exercises the
  /// `TableForm::Universal` nibble-table path across every SIMD tier.
  pub fn skip_nine_rows(
    bytes = [0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88],
  );
}

fn assert_byte_table<F, P>(skip_fn: F, pred: P, name: &str)
where
  F: Fn(&[u8]) -> usize,
  P: Fn(u8) -> bool,
{
  for b in 0u8..=255 {
    let input = [b];
    let got = skip_fn(&input);
    let want = if pred(b) { 1 } else { 0 };
    assert_eq!(
      got,
      want,
      "{name}: byte 0x{b:02x} ({:?}) — pred says match={}",
      b as char,
      pred(b)
    );
  }
}

fn assert_miss_position_exhaustive<F>(skip_fn: F, fill: u8, miss: u8, name: &str)
where
  F: Fn(&[u8]) -> usize,
{
  for len in 1usize..=80 {
    for miss_pos in 0..len {
      let mut input = vec![fill; len];
      input[miss_pos] = miss;
      assert_eq!(
        skip_fn(&input),
        miss_pos,
        "{name}: len={len}, miss_pos={miss_pos}"
      );
    }
    let input = vec![fill; len];
    assert_eq!(skip_fn(&input), len, "{name}: len={len}, all-match");
  }
}

#[test]
fn ws_and_comma_basic() {
  assert_eq!(skip_ws_and_comma(b""), 0);
  assert_eq!(skip_ws_and_comma(b"   ,\t\n"), 6);
  assert_eq!(skip_ws_and_comma(b" foo"), 1);
  assert_eq!(skip_ws_and_comma(b"foo,"), 0);
  // Vertical-tab and form-feed are NOT in the set.
  assert_eq!(skip_ws_and_comma(b" \x0B"), 1);
}

#[test]
fn ws_and_comma_byte_table() {
  assert_byte_table(
    skip_ws_and_comma,
    |b| matches!(b, b' ' | b'\t' | b'\r' | b'\n' | b','),
    "skip_ws_and_comma",
  );
}

#[test]
fn ws_and_comma_miss_position_exhaustive() {
  assert_miss_position_exhaustive(skip_ws_and_comma, b' ', b'a', "skip_ws_and_comma");
  assert_miss_position_exhaustive(skip_ws_and_comma, b',', b'q', "skip_ws_and_comma");
}

#[test]
fn lowercase_basic() {
  assert_eq!(skip_lowercase(b""), 0);
  assert_eq!(skip_lowercase(b"abcXYZ"), 3);
  assert_eq!(skip_lowercase(b"abcdefghijklmnopqrstuvwxyz_"), 26);
  assert_eq!(skip_lowercase(b"_abc"), 0);
  assert_eq!(skip_lowercase(b"a_b"), 1);
}

#[test]
fn lowercase_byte_table() {
  assert_byte_table(
    skip_lowercase,
    |b: u8| b.is_ascii_lowercase(),
    "skip_lowercase",
  );
}

#[test]
fn lowercase_miss_position_exhaustive() {
  assert_miss_position_exhaustive(skip_lowercase, b'a', b'A', "skip_lowercase");
  assert_miss_position_exhaustive(skip_lowercase, b'z', b'1', "skip_lowercase");
}

#[test]
fn punct_ident_basic() {
  assert_eq!(skip_punct_ident(b""), 0);
  assert_eq!(skip_punct_ident(b"hello-world!"), 12);
  assert_eq!(skip_punct_ident(b"empty? 42"), 6);
  assert_eq!(skip_punct_ident(b"_foo-bar?"), 9);
  assert_eq!(skip_punct_ident(b"+plus"), 0);
}

#[test]
fn punct_ident_byte_table() {
  assert_byte_table(
    skip_punct_ident,
    |b: u8| {
      matches!(b, b'_' | b'-' | b'!' | b'?')
        || b.is_ascii_lowercase()
        || b.is_ascii_uppercase()
        || b.is_ascii_digit()
    },
    "skip_punct_ident",
  );
}

#[test]
fn punct_ident_miss_position_exhaustive() {
  assert_miss_position_exhaustive(skip_punct_ident, b'a', b' ', "skip_punct_ident");
  assert_miss_position_exhaustive(skip_punct_ident, b'!', b'.', "skip_punct_ident");
  assert_miss_position_exhaustive(skip_punct_ident, b'9', b'@', "skip_punct_ident");
}

/// Regression test: a range that spans all 256 byte values must match every
/// byte. The NEON and WASM SIMD128 paths use the `hi - lo + 1` trick, which
/// wraps to 0 for `0x00..=0xFF`, producing an always-false mask unless the
/// overflow is special-cased.
#[test]
fn full_range_matches_all_bytes() {
  memspan::skip_class! {
    pub fn skip_all_bytes(ranges = [0x00u8..=0xFFu8]);
  }

  // Single byte — every possible byte value must match.
  for b in 0u8..=255 {
    let input = [b];
    assert_eq!(skip_all_bytes(&input), 1, "byte 0x{b:02x} should match");
  }

  // Longer inputs that exercise the SIMD main loop and overlap-tail.
  for len in [16usize, 17, 32, 33, 64, 128] {
    let input = vec![0u8; len];
    assert_eq!(
      skip_all_bytes(&input),
      len,
      "all-zero input of len={len}: expected {len}"
    );
    let input = vec![0xFFu8; len];
    assert_eq!(
      skip_all_bytes(&input),
      len,
      "all-0xFF input of len={len}: expected {len}"
    );
  }
}

/// `skip_class!` with the same byte set as our built-in `skip_whitespace`
/// must produce identical results across the byte table — sanity-checks
/// that the macro hasn't drifted from the hand-written specialization.
#[test]
fn generated_whitespace_matches_builtin() {
  memspan::skip_class! {
    pub fn skip_ws_macro(bytes = [b' ', b'\t', b'\r', b'\n']);
  }

  for b in 0u8..=255 {
    let input = [b];
    assert_eq!(
      skip_ws_macro(&input),
      memspan::skip::skip_whitespace(&input),
      "byte 0x{b:02x}: macro vs built-in disagreed"
    );
  }

  // A few longer inputs spanning the SIMD probe + main loop + tail.
  for len in [16, 17, 32, 64, 128] {
    for offset in 0..len {
      let mut input = vec![b' '; len];
      input[offset] = b'!';
      assert_eq!(
        skip_ws_macro(&input),
        memspan::skip::skip_whitespace(&input),
        "len={len}, offset={offset}"
      );
    }
  }
}

#[test]
fn nine_rows_universal_byte_table_and_boundaries() {
  const MEMBERS: [u8; 9] = [0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
  assert_byte_table(skip_nine_rows, |b| MEMBERS.contains(&b), "skip_nine_rows");

  let lens: &[usize] = if cfg!(miri) {
    &[0, 1, 15, 16, 17, 31, 32, 33, 64, 65, 129, 260]
  } else {
    &[
      0, 1, 15, 16, 17, 24, 31, 32, 33, 63, 64, 65, 128, 129, 256, 260, 325,
    ]
  };
  for &len in lens {
    let mut input: Vec<u8> = (0..len).map(|i| MEMBERS[i % MEMBERS.len()]).collect();
    assert_eq!(skip_nine_rows(&input), len, "all-match len={len}");
    for miss_pos in [0usize, len / 2, len.saturating_sub(1)] {
      if miss_pos < len {
        let saved = input[miss_pos];
        input[miss_pos] = 0x89;
        assert_eq!(
          skip_nine_rows(&input),
          miss_pos,
          "len={len}, miss_pos={miss_pos}"
        );
        input[miss_pos] = saved;
      }
    }
  }
}

#[test]
fn trailing_commas_and_half_range_boundaries() {
  memspan::skip_class! {
    fn skip_bytes_trailing(bytes = [b'a', b'b',],);
  }
  memspan::skip_class! {
    fn skip_low_half(ranges = [0x00u8..=0x7Fu8,],);
  }
  memspan::skip_class! {
    fn skip_high_half(ranges = [0x80u8..=0xFFu8,],);
  }
  memspan::skip_class! {
    fn skip_mixed_trailing(
      bytes = [b'a', b'z',],
      ranges = [0x80u8..=0xFFu8,],
    );
  }

  assert_byte_table(
    skip_bytes_trailing,
    |b| matches!(b, b'a' | b'b'),
    "skip_bytes_trailing",
  );
  assert_byte_table(skip_low_half, |b| b <= 0x7F, "skip_low_half");
  assert_byte_table(skip_high_half, |b| b >= 0x80, "skip_high_half");
  assert_byte_table(
    skip_mixed_trailing,
    |b| b == b'a' || b == b'z' || b >= 0x80,
    "skip_mixed_trailing",
  );

  for len in [0usize, 16, 64, 129] {
    let low = vec![0x7Fu8; len];
    assert_eq!(skip_low_half(&low), len);
    let high = vec![0x80u8; len];
    assert_eq!(skip_high_half(&high), len);
    let mixed = vec![0xFFu8; len];
    assert_eq!(skip_mixed_trailing(&mixed), len);
  }
}
