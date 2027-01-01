//! Writing into a caller's possibly uninitialized bytes.

use core::{marker::PhantomData, mem::MaybeUninit, str};

use crate::{ClassSpec, Scanner, WithTier, class::table::ClassTable, dispatch};

/// A buffer that lends out just the bytes written so far.
///
/// [`push`](Self::push) appends a whole slice or nothing.
/// [`push_until`](Self::push_until) and [`push_until_in`](Self::push_until_in)
/// stop at a byte of a given class or when the buffer is full. All write into
/// the caller's storage directly. Keep nothing in the spare part of the buffer,
/// which a scan may overwrite.
///
/// For UTF-8, see [`StrRoom`].
pub struct ByteRoom<'b> {
  buf: &'b mut [MaybeUninit<u8>],
  // buf[..len] is initialized. Only a copy into the spare part can grow it.
  len: usize,
}

impl<'b> ByteRoom<'b> {
  /// Starts empty, regardless of the previous contents of `buf`.
  #[inline]
  pub const fn new(buf: &'b mut [MaybeUninit<u8>]) -> Self {
    Self { buf, len: 0 }
  }

  /// The number of bytes written.
  #[inline]
  pub const fn len(&self) -> usize {
    self.len
  }

  /// Whether the written part is empty.
  #[inline]
  pub const fn is_empty(&self) -> bool {
    self.len == 0
  }

  /// How many more bytes fit.
  #[inline]
  pub const fn spare(&self) -> usize {
    self.buf.len() - self.len
  }

  /// Appends all of `bytes`. Returns `false` without writing if they do not fit.
  #[inline]
  pub fn push(&mut self, bytes: &[u8]) -> bool {
    // Each slice is at most isize::MAX bytes, so the sum fits in usize.
    let end = self.len + bytes.len();
    let Some(dst) = self.buf.get_mut(self.len..end) else {
      return false;
    };
    dst.write_copy_of_slice(bytes);
    self.len = end;
    true
  }

  /// Appends as many bytes as fit up to, but excluding, the first byte in
  /// `C`. Returns the number appended. The scan may overwrite spare bytes.
  #[inline]
  pub fn push_until<C: ClassSpec>(&mut self, bytes: &[u8]) -> usize {
    let n = self.copy_until::<C>(bytes);
    self.len += n;
    n
  }

  /// [`push_until`](Self::push_until) inside a region, at the tier of `scan`.
  #[inline(always)]
  pub fn push_until_in<C: ClassSpec, S: Scanner>(&mut self, scan: S, bytes: &[u8]) -> usize {
    let n = self.copy_until_in::<C, S>(scan, bytes);
    self.len += n;
    n
  }

  // Write first, leaving the caller to count only whole bytes or characters.
  #[inline]
  fn copy_until<C: ClassSpec>(&mut self, bytes: &[u8]) -> usize {
    let Some(dst) = self.buf.get_mut(self.len..) else {
      return 0;
    };
    dispatch(CopyUntil::<C> {
      bytes,
      dst,
      class: PhantomData,
    })
  }

  #[inline(always)]
  fn copy_until_in<C: ClassSpec, S: Scanner>(&mut self, scan: S, bytes: &[u8]) -> usize {
    let Some(dst) = self.buf.get_mut(self.len..) else {
      return 0;
    };
    CopyUntil::<C> {
      bytes,
      dst,
      class: PhantomData,
    }
    .call(scan)
  }

  /// Keeps the first `len` bytes. Returns `false` without changing anything
  /// if `len` is greater than the current length.
  #[inline]
  pub fn truncate(&mut self, len: usize) -> bool {
    if len > self.len {
      return false;
    }
    self.len = len;
    true
  }

  /// The bytes written so far.
  #[inline]
  pub fn as_bytes(&self) -> &[u8] {
    // SAFETY: Each append initializes its entire prefix before raising `len`
    // and truncate can only lower it. The rest of `buf` stays out of this view.
    unsafe { self.buf.get_unchecked(..self.len).assume_init_ref() }
  }

  /// Splits the buffer into the written bytes and all remaining space.
  #[inline]
  pub fn into_parts(self) -> (&'b mut [u8], &'b mut [MaybeUninit<u8>]) {
    // SAFETY: Only bytes copied into `buf` count towards `len`, so the split
    // is in bounds and its first part is initialized. The two parts are disjoint.
    unsafe {
      let (written, spare) = self.buf.split_at_mut_unchecked(self.len);
      (written.assume_init_mut(), spare)
    }
  }
}

/// A [`ByteRoom`] whose written bytes are always UTF-8.
///
/// Lengths and counts are in bytes. Both [`push_until`](Self::push_until)
/// and [`truncate`](Self::truncate) keep whole characters. A scan may
/// overwrite bytes in the spare part, so keep nothing there.
///
/// Every store into the backing buffer writes a copy of a byte from a pushed
/// `&str`, never an uninitialized byte — including in the spare part behind
/// the written text. Callers who lend an initialized `&mut [u8]` as
/// `&mut [MaybeUninit<u8>]` may therefore read all of its bytes back once the
/// `StrRoom` borrow ends.
///
/// ```
/// use core::mem::MaybeUninit;
/// use memspan::{Class, ClassSpec, StrRoom};
///
/// struct Comma;
/// impl ClassSpec for Comma {
///   const CLASS: Class = Class::new(b",", &[]).unwrap();
/// }
///
/// let mut buf = [MaybeUninit::uninit(); 8];
/// let mut room = StrRoom::new(&mut buf);
/// assert!(room.push("a="));
/// assert_eq!(room.push_until::<Comma>("café,tea"), 5);
/// let (text, spare) = room.into_parts();
/// assert_eq!(text, "a=café");
/// assert_eq!(spare.len(), 1);
/// ```
pub struct StrRoom<'b>(ByteRoom<'b>);

impl<'b> StrRoom<'b> {
  /// Starts empty, regardless of the previous contents of `buf`.
  #[inline]
  pub const fn new(buf: &'b mut [MaybeUninit<u8>]) -> Self {
    Self(ByteRoom::new(buf))
  }

  /// The number of bytes written.
  #[inline]
  pub const fn len(&self) -> usize {
    self.0.len()
  }

  /// Whether the written part is empty.
  #[inline]
  pub const fn is_empty(&self) -> bool {
    self.0.is_empty()
  }

  /// How many more bytes fit.
  #[inline]
  pub const fn spare(&self) -> usize {
    self.0.spare()
  }

  /// Appends all of `text`. Returns `false` without writing if it does not fit.
  #[inline]
  pub fn push(&mut self, text: &str) -> bool {
    self.0.push(text.as_bytes())
  }

  /// Appends as many whole characters as fit up to, but excluding, the
  /// first byte in `C`. Returns the number of bytes appended.
  ///
  /// The scan may write past the returned count into the spare part (for
  /// instance, up to the end of a scanned block or bytes of a character cut
  /// off by capacity), but every byte it stores is a copy of a byte from
  /// `text` and never uninitialized.
  ///
  /// A class containing any non-ASCII byte is a compile-time error.
  /// An ASCII match always starts a character.
  #[inline]
  pub fn push_until<C: ClassSpec>(&mut self, text: &str) -> usize {
    const { assert!(C::TABLE.ascii_only, "StrRoom requires an ASCII class") };
    // Capacity can end inside a character. Check the actual count too, so
    // even an incorrect match from a kernel cannot invalidate the text.
    let n = text.floor_char_boundary(self.0.copy_until::<C>(text.as_bytes()));
    self.0.len += n;
    n
  }

  /// [`push_until`](Self::push_until) inside a region, at the tier of `scan`.
  ///
  /// Like [`push_until`](Self::push_until), it may write past the returned
  /// count into the spare part, storing only copies of bytes from `text` and
  /// never uninitialized bytes.
  #[inline(always)]
  pub fn push_until_in<C: ClassSpec, S: Scanner>(&mut self, scan: S, text: &str) -> usize {
    const { assert!(C::TABLE.ascii_only, "StrRoom requires an ASCII class") };
    let n = text.floor_char_boundary(self.0.copy_until_in::<C, S>(scan, text.as_bytes()));
    self.0.len += n;
    n
  }

  /// Keeps the first `len` bytes. Returns `false` without changing anything
  /// if `len` lies beyond the text or inside a character.
  #[inline]
  pub fn truncate(&mut self, len: usize) -> bool {
    self.as_str().is_char_boundary(len) && self.0.truncate(len)
  }

  /// The text written so far.
  #[inline]
  pub fn as_str(&self) -> &str {
    // SAFETY: push appends whole strings. Both push_until and truncate
    // stop on character boundaries. The inner ByteRoom is private.
    unsafe { str::from_utf8_unchecked(self.0.as_bytes()) }
  }

  /// Splits the buffer into the written text and all remaining space.
  #[inline]
  pub fn into_parts(self) -> (&'b mut str, &'b mut [MaybeUninit<u8>]) {
    let (written, spare) = self.0.into_parts();
    // SAFETY: The same whole-character invariant as in as_str holds for
    // this prefix, and `spare` does not overlap it.
    (unsafe { str::from_utf8_unchecked_mut(written) }, spare)
  }
}

struct CopyUntil<'a, C> {
  bytes: &'a [u8],
  dst: &'a mut [MaybeUninit<u8>],
  class: PhantomData<C>,
}

impl<C: ClassSpec> WithTier for CopyUntil<'_, C> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    let n = self.bytes.len().min(self.dst.len());
    if n == 0 {
      return 0;
    }
    let (Some(src), Some(dst)) = (self.bytes.get(..n), self.dst.get_mut(..n)) else {
      return 0;
    };

    // Every store writes a fixed-size chunk before returning the match index,
    // so the caller's length never counts an unwritten byte.
    if n >= 32 {
      let (Some((first_src, rest_src)), Some((first_dst, rest_dst))) = (
        src.split_first_chunk::<32>(),
        dst.split_first_chunk_mut::<32>(),
      ) else {
        return 0;
      };
      let mask = scan.class_mask_32::<C>(first_src);
      first_dst.write_copy_of_slice(first_src);
      if mask != 0 {
        return mask.trailing_zeros() as usize;
      }

      let mut copied = 32;
      let (blocks, mut tail_src) = rest_src.as_chunks::<64>();
      let (slots, tail_dst) = rest_dst.as_chunks_mut::<64>();
      for (block, slot) in blocks.iter().zip(slots) {
        let mask = scan.class_mask::<C>(block);
        slot.write_copy_of_slice(block);
        if mask != 0 {
          return copied + mask.trailing_zeros() as usize;
        }
        copied += 64;
      }

      if let (Some((mid_src, rem_src)), Some((mid_dst, _))) = (
        tail_src.split_first_chunk::<32>(),
        tail_dst.split_first_chunk_mut::<32>(),
      ) {
        let mask = scan.class_mask_32::<C>(mid_src);
        mid_dst.write_copy_of_slice(mid_src);
        if mask != 0 {
          return copied + mask.trailing_zeros() as usize;
        }
        copied += 32;
        tail_src = rem_src;
      }

      if !tail_src.is_empty() {
        let (Some(last_src), Some(last_dst)) = (src.last_chunk::<32>(), dst.last_chunk_mut::<32>())
        else {
          return copied;
        };
        let mask = scan.class_mask_32::<C>(last_src);
        last_dst.write_copy_of_slice(last_src);
        if mask != 0 {
          // Every byte before the overlapping tail already had no match, so
          // the first set bit here is still the first match overall.
          return (n - 32) + mask.trailing_zeros() as usize;
        }
      }
      return n;
    }

    if n >= 16 {
      let (Some(first_src), Some(first_dst)) =
        (src.first_chunk::<16>(), dst.first_chunk_mut::<16>())
      else {
        return 0;
      };
      first_dst.write_copy_of_slice(first_src);
      let first = crate::first_of_class_16::<C>(first_src);
      if first < 16 || n == 16 {
        return first;
      }
      let (Some(last_src), Some(last_dst)) = (src.last_chunk::<16>(), dst.last_chunk_mut::<16>())
      else {
        return 16;
      };
      last_dst.write_copy_of_slice(last_src);
      let last = crate::first_of_class_16::<C>(last_src);
      if last < 16 {
        return (n - 16) + last;
      }
      return n;
    }

    if n >= 8 {
      let (Some(&first_src), Some(&last_src)) = (src.first_chunk::<8>(), src.last_chunk::<8>())
      else {
        return 0;
      };
      let Some(first_dst) = dst.first_chunk_mut::<8>() else {
        return 0;
      };
      first_dst.write_copy_of_slice(&first_src);
      let Some(last_dst) = dst.last_chunk_mut::<8>() else {
        return 0;
      };
      last_dst.write_copy_of_slice(&last_src);
      let mut block = [0u8; 16];
      if let ([low, high], _) = block.as_chunks_mut::<8>() {
        *low = first_src;
        *high = last_src;
      }
      let lane = crate::first_of_class_16::<C>(&block);
      return if lane < 8 {
        lane
      } else if lane < 16 {
        (n - 8) + (lane - 8)
      } else {
        n
      };
    }

    if n >= 4 {
      let (Some(&first_src), Some(&last_src)) = (src.first_chunk::<4>(), src.last_chunk::<4>())
      else {
        return 0;
      };
      let Some(first_dst) = dst.first_chunk_mut::<4>() else {
        return 0;
      };
      first_dst.write_copy_of_slice(&first_src);
      let Some(last_dst) = dst.last_chunk_mut::<4>() else {
        return 0;
      };
      last_dst.write_copy_of_slice(&last_src);
      let mut block = [0u8; 16];
      if let ([a, b, c, d], _) = block.as_chunks_mut::<4>() {
        *a = first_src;
        *b = last_src;
        *c = first_src;
        *d = last_src;
      }
      let lane = crate::first_of_class_16::<C>(&block);
      return if lane < 4 {
        lane
      } else if lane < 8 {
        (n - 4) + (lane - 4)
      } else {
        n
      };
    }

    let mid = n / 2;
    let last = n - 1;
    let (Some(&b0), Some(&b1), Some(&b2)) = (src.first(), src.get(mid), src.last()) else {
      return 0;
    };
    let Some(slot) = dst.first_mut() else {
      return 0;
    };
    slot.write(b0);
    let Some(slot) = dst.get_mut(mid) else {
      return 0;
    };
    slot.write(b1);
    let Some(slot) = dst.last_mut() else {
      return 0;
    };
    slot.write(b2);
    let mut block = [b0; 16];
    block[1] = b1;
    block[2] = b2;
    match crate::first_of_class_16::<C>(&block) {
      0 => 0,
      1 => mid,
      2 => last,
      _ => n,
    }
  }
}

#[cfg(all(test, feature = "std", memspan_canary_uninit))]
#[test]
fn unwritten_room_byte() {
  let mut buf = std::boxed::Box::<[u8]>::new_uninit_slice(4);
  let mut room = StrRoom::new(&mut buf);
  assert!(room.push("abc"));
  // Deliberate defect for MemorySanitizer. Count one byte never written.
  room.0.len += 1;
  std::eprintln!("reading the unwritten room byte");
  let (text, _) = room.into_parts();
  assert_eq!(text.as_bytes().last(), Some(&0));
}
