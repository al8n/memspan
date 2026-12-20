//! Byte classes as types: the sets the class scans test each byte against.

pub(crate) mod table;

/// A set of byte values: some single bytes and some inclusive ranges.
///
/// A byte is in the class when it equals one of the bytes or falls in one of
/// the ranges, so overlapping entries are allowed and mean their union. Each
/// entry costs one compare per chunk in the SIMD kernels, so a redundant entry
/// is a little slower and never wrong.
///
/// Built only by [`Class::new`], which refuses a range whose low end is above
/// its high end: every `Class` value is valid, so [`ClassSpec`] needs no
/// `unsafe` and no seal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Class {
  bytes: &'static [u8],
  ranges: &'static [(u8, u8)],
}

impl Class {
  /// The class of `bytes` and the inclusive `ranges`, or `None` when a range
  /// has `lo > hi`.
  ///
  /// Such a range would be empty as written, and the kernels' range test
  /// (subtract the low end, then compare against the width) would match the
  /// wrong bytes for it, so it is refused rather than kept.
  ///
  /// When evaluated in a `const` context (such as [`ClassSpec::CLASS`]), both
  /// `bytes` and `ranges` must be readable at compile time: slices borrowed
  /// from an interior-mutable or `extern` `static` are rejected here so that
  /// table-backed scans cannot fail later at monomorphization.
  ///
  /// ```compile_fail
  /// use core::sync::atomic::AtomicUsize;
  /// use memspan::Class;
  ///
  /// static RULES: ([u8; 5], AtomicUsize) = (*b"abcde", AtomicUsize::new(0));
  /// const _: Class = match Class::new(&RULES.0, &[]) {
  ///   Some(class) => class,
  ///   None => panic!("invalid range"),
  /// };
  /// ```
  pub const fn new(bytes: &'static [u8], ranges: &'static [(u8, u8)]) -> Option<Class> {
    let mut j = 0;
    while j < bytes.len() {
      // Read each byte during const evaluation (not `let _ = bytes[j]`, which
      // is a place mention without a load) so `bytes` enforces the same
      // compile-time readability contract as `ranges`.
      let byte = bytes[j];
      if byte == 0 && bytes.len() == usize::MAX {
        return None;
      }
      j += 1;
    }
    let mut i = 0;
    while i < ranges.len() {
      let (lo, hi) = ranges[i];
      if lo > hi {
        return None;
      }
      i += 1;
    }
    Some(Class { bytes, ranges })
  }

  /// The single bytes of the class.
  #[inline]
  pub const fn bytes(&self) -> &'static [u8] {
    self.bytes
  }

  /// The inclusive ranges of the class, each with `lo <= hi`.
  #[inline]
  pub const fn ranges(&self) -> &'static [(u8, u8)] {
    self.ranges
  }

  /// Whether `byte` is in the class.
  #[inline(always)]
  pub const fn contains(&self, byte: u8) -> bool {
    let mut i = 0;
    while i < self.bytes.len() {
      if self.bytes[i] == byte {
        return true;
      }
      i += 1;
    }
    let mut j = 0;
    while j < self.ranges.len() {
      let (lo, hi) = self.ranges[j];
      // The kernels' test, in scalar: `new` proved `lo <= hi`, so the width
      // is exact, and a byte below `lo` wraps far above it.
      if byte.wrapping_sub(lo) <= hi.wrapping_sub(lo) {
        return true;
      }
      j += 1;
    }
    false
  }
}

/// A byte class as a type, for [`skip_while_class`](crate::skip_while_class)
/// and [`skip_until_class`](crate::skip_until_class).
///
/// The class is a type rather than a value so that each kernel is compiled for
/// it: a dispatcher that lacks a kernel's target feature never inlines that
/// kernel, so a class passed as a value would be reloaded on every call, while
/// a class type is a constant inside the kernel and its compares fold.
///
/// Safe and unsealed: every [`Class`] is valid by construction, and
/// [`Class::new`] reads both `bytes` and `ranges` at compile time so every
/// `const CLASS` can be compiled into nibble tables and a 256-bit bitmap.
///
/// ```
/// use memspan::{Class, ClassSpec, skip_until_class, skip_while_class};
///
/// struct Lower;
/// impl ClassSpec for Lower {
///   const CLASS: Class = match Class::new(b"_", &[(b'a', b'z')]) {
///     Some(class) => class,
///     None => panic!("a range has lo > hi"),
///   };
/// }
///
/// assert_eq!(skip_while_class::<Lower>(b"snake_case Rest"), 10);
/// assert_eq!(skip_until_class::<Lower>(b"ABC def"), Some(4));
/// assert_eq!(skip_until_class::<Lower>(b"ABC"), None);
/// ```
pub trait ClassSpec {
  /// The class.
  const CLASS: Class;
}

/// RFC 9110 section 5.6.2's `tchar`: the bytes of a token.
pub(crate) struct Tchar;

impl ClassSpec for Tchar {
  const CLASS: Class = match Class::new(
    b"!#$%&'*+-.^_`|~",
    &[(b'0', b'9'), (b'A', b'Z'), (b'a', b'z')],
  ) {
    Some(class) => class,
    None => panic!("tchar's ranges are ordered"),
  };
}

/// RFC 9110 section 5.5's field-content bytes: HTAB, SP, VCHAR and obs-text.
/// SP and VCHAR (`0x21..=0x7E`) join into one range.
pub(crate) struct FieldContent;

impl ClassSpec for FieldContent {
  const CLASS: Class = match Class::new(b"\t", &[(0x20, 0x7E), (0x80, 0xFF)]) {
    Some(class) => class,
    None => panic!("field-content's ranges are ordered"),
  };
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn a_reversed_range_is_refused() {
    assert_eq!(Class::new(b"", &[(b'z', b'a')]), None);
    assert_eq!(Class::new(b"x", &[(b'a', b'c'), (9, 3)]), None);
  }

  #[test]
  fn membership_is_the_union_of_bytes_and_ranges() {
    let class = Class::new(b"_-", &[(b'a', b'c'), (b'b', b'e'), (200, 255)]).unwrap();
    for byte in 0..=u8::MAX {
      let expected = byte == b'_' || byte == b'-' || (b'a'..=b'e').contains(&byte) || byte >= 200;
      assert_eq!(class.contains(byte), expected, "byte {byte}");
    }
  }

  #[test]
  fn an_empty_class_holds_nothing() {
    let class = Class::new(b"", &[]).unwrap();
    assert!((0..=u8::MAX).all(|byte| !class.contains(byte)));
  }

  #[test]
  fn tchar_is_rfc_9110_tchar() {
    for byte in 0..=u8::MAX {
      let expected = byte.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&byte);
      assert_eq!(Tchar::CLASS.contains(byte), expected, "byte {byte}");
    }
  }

  #[test]
  fn field_content_is_htab_sp_vchar_and_obs_text() {
    for byte in 0..=u8::MAX {
      let expected = byte == b'\t' || byte == b' ' || (0x21..=0x7E).contains(&byte) || byte >= 0x80;
      assert_eq!(FieldContent::CLASS.contains(byte), expected, "byte {byte}");
    }
  }
}
