//! Scalar opponent loops copied verbatim from public `slatetrade/fulmar`.
//!
//! Provenance: `slatetrade/fulmar@aa59cbb`.

/// `slatetrade/fulmar@aa59cbb` `http-semantics/src/grammar/mod.rs:17-21`
#[inline]
pub const fn is_token_byte(b: u8) -> bool {
  matches!(
    b,
    b'!'
      | b'#'
      | b'$'
      | b'%'
      | b'&'
      | b'\''
      | b'*'
      | b'+'
      | b'-'
      | b'.'
      | b'^'
      | b'_'
      | b'`'
      | b'|'
      | b'~'
      | b'0'..=b'9'
      | b'a'..=b'z'
      | b'A'..=b'Z'
  )
}

/// `slatetrade/fulmar@aa59cbb` `http-semantics/src/grammar/mod.rs:355-361`
pub fn token_end(value: &[u8], at: usize) -> Option<usize> {
  let mut end = at;
  while value.get(end).copied().is_some_and(is_token_byte) {
    end = end.saturating_add(1);
  }
  (end > at).then_some(end)
}

/// `slatetrade/fulmar@aa59cbb` `http-semantics/src/grammar/mod.rs:38-40`
#[inline]
pub const fn is_field_vchar(b: u8) -> bool {
  matches!(b, 0x21..=0x7E | 0x80..=0xFF)
}

/// `slatetrade/fulmar@aa59cbb` `http-semantics/src/grammar/mod.rs:50-57`
#[inline]
pub fn validate_field_value(v: &[u8]) -> Result<(), usize> {
  for (i, &b) in v.iter().enumerate() {
    if !is_field_vchar(b) && b != b' ' && b != b'\t' {
      return Err(i);
    }
  }
  Ok(())
}

/// `slatetrade/fulmar@aa59cbb` `h1-proto/src/head/mod.rs:119` (`rest.iter().position(|&b| ...)`)
#[inline]
pub fn find_any_4(input: &[u8], needles: [u8; 4]) -> Option<usize> {
  input
    .iter()
    .position(|&b| b == needles[0] || b == needles[1] || b == needles[2] || b == needles[3])
}

/// `slatetrade/fulmar@aa59cbb` `h1-proto/src/head/mod.rs:119` (`rest.iter().position(|&b| ...)`)
#[inline]
pub fn find_any_5(input: &[u8], needles: [u8; 5]) -> Option<usize> {
  input.iter().position(|&b| {
    b == needles[0] || b == needles[1] || b == needles[2] || b == needles[3] || b == needles[4]
  })
}

/// `slatetrade/fulmar@aa59cbb` `h1-proto/src/head/mod.rs:119` (`rest.iter().position(|&b| ...)`)
#[inline]
pub fn find_any_6(input: &[u8], needles: [u8; 6]) -> Option<usize> {
  input.iter().position(|&b| {
    b == needles[0]
      || b == needles[1]
      || b == needles[2]
      || b == needles[3]
      || b == needles[4]
      || b == needles[5]
  })
}

/// `slatetrade/fulmar@aa59cbb` `h1-proto/src/head/mod.rs:119` (`rest.iter().position(|&b| ...)`)
#[inline]
pub fn find_any_7(input: &[u8], needles: [u8; 7]) -> Option<usize> {
  input.iter().position(|&b| {
    b == needles[0]
      || b == needles[1]
      || b == needles[2]
      || b == needles[3]
      || b == needles[4]
      || b == needles[5]
      || b == needles[6]
  })
}

/// `slatetrade/fulmar@aa59cbb` `h1-proto/src/head/mod.rs:119` (`rest.iter().position(|&b| ...)`)
#[inline]
pub fn find_any_8(input: &[u8], needles: [u8; 8]) -> Option<usize> {
  input.iter().position(|&b| {
    b == needles[0]
      || b == needles[1]
      || b == needles[2]
      || b == needles[3]
      || b == needles[4]
      || b == needles[5]
      || b == needles[6]
      || b == needles[7]
  })
}

/// `slatetrade/fulmar@aa59cbb` `http-semantics/src/range/multipart.rs:519-544` (`<[u8]>::is_ascii`)
#[inline]
pub fn slice_is_ascii(input: &[u8]) -> bool {
  input.is_ascii()
}
