//! Byte classes as types: the sets the class scans test each byte against.

pub(crate) mod table;

/// A set of byte values: some single bytes and some inclusive ranges.
///
/// A byte is in the class when it equals one of the bytes or falls in one of
/// the ranges, so overlapping entries are allowed and mean their union. Each
/// entry costs one compare per chunk in the SIMD kernels, so a redundant entry
/// is a little slower and never wrong.
///
/// Two classes are equal when they hold the same bytes, however they were
/// written.
///
/// Built only by [`Class::new`], which refuses a range whose low end is above
/// its high end: every `Class` value is valid, so [`ClassSpec`] needs no
/// `unsafe` and no seal.
#[derive(Clone, Copy)]
pub struct Class {
  bytes: &'static [u8],
  ranges: &'static [(u8, u8)],
  /// 256-bit membership bitmap captured by value at construction time, so
  /// compile-time table construction never rereads borrowed slices or rescans
  /// repeated entries.
  bits: [u8; 32],
}

impl PartialEq for Class {
  #[inline]
  fn eq(&self, other: &Self) -> bool {
    self.bits == other.bits
  }
}

impl Eq for Class {}

impl core::fmt::Debug for Class {
  fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
    f.debug_struct("Class")
      .field("bytes", &self.bytes)
      .field("ranges", &self.ranges)
      .finish()
  }
}

impl Class {
  /// Validates `ranges` (`lo <= hi`) and builds the 256-bit membership bitmap
  /// in a single linear pass over `bytes` and `ranges`.
  pub(crate) const fn bits_from_parts(bytes: &[u8], ranges: &[(u8, u8)]) -> Option<[u8; 32]> {
    let mut bits_lo = 0u128;
    let mut bits_hi = 0u128;

    let mut j = 0;
    while j < bytes.len() {
      let b = bytes[j];
      if b < 128 {
        bits_lo |= 1u128 << b;
      } else {
        bits_hi |= 1u128 << (b - 128);
      }
      j += 1;
    }

    let mut i = 0;
    while i < ranges.len() {
      let (lo, hi) = ranges[i];
      if lo > hi {
        return None;
      }
      if lo < 128 {
        let l = lo as u32;
        let h = if hi < 128 { hi as u32 } else { 127 };
        let width = h - l + 1;
        let mask = if width == 128 {
          u128::MAX
        } else {
          ((1u128 << width) - 1) << l
        };
        bits_lo |= mask;
      }
      if hi >= 128 {
        let l = if lo >= 128 { (lo - 128) as u32 } else { 0 };
        let h = (hi - 128) as u32;
        let width = h - l + 1;
        let mask = if width == 128 {
          u128::MAX
        } else {
          ((1u128 << width) - 1) << l
        };
        bits_hi |= mask;
      }
      i += 1;
    }

    let lo_bytes = bits_lo.to_le_bytes();
    let hi_bytes = bits_hi.to_le_bytes();
    let mut bits = [0u8; 32];
    let mut k = 0;
    while k < 16 {
      bits[k] = lo_bytes[k];
      bits[k + 16] = hi_bytes[k];
      k += 1;
    }
    Some(bits)
  }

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
    let Some(bits) = Self::bits_from_parts(bytes, ranges) else {
      return None;
    };
    Some(Class {
      bytes,
      ranges,
      bits,
    })
  }

  /// The 256-bit membership bitmap captured by value at construction time.
  #[inline]
  pub(crate) const fn bits(&self) -> &[u8; 32] {
    &self.bits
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

/// Three byte classes in the order [`Scanner::class_masks`](crate::Scanner::class_masks)
/// returns their masks. Use a tuple `(A, B, C)` of [`ClassSpec`] types.
pub trait ClassTriple {
  /// The class for the first mask.
  type First: ClassSpec;
  /// The class for the second mask.
  type Second: ClassSpec;
  /// The class for the third mask.
  type Third: ClassSpec;
}

impl<A: ClassSpec, B: ClassSpec, C: ClassSpec> ClassTriple for (A, B, C) {
  type First = A;
  type Second = B;
  type Third = C;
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
  fn equality_is_by_the_bytes_held_not_the_spelling() {
    let class =
      |bytes: &'static [u8], ranges: &'static [(u8, u8)]| Class::new(bytes, ranges).unwrap();
    // Another order, and a repeated byte.
    assert_eq!(class(b"ab", &[]), class(b"ba", &[]));
    assert_eq!(class(b"ab", &[]), class(b"abab", &[]));
    // A range, and the same bytes spelled out.
    assert_eq!(class(b"", &[(b'a', b'c')]), class(b"abc", &[]));
    // One byte more or less is another class.
    assert_ne!(class(b"ab", &[]), class(b"abc", &[]));
    assert_ne!(class(b"", &[(b'a', b'c')]), class(b"ab", &[]));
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
