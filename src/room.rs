//! Writing into a caller's possibly uninitialized bytes.

use core::{fmt, marker::PhantomData, mem::MaybeUninit, ptr, str};

use crate::{ClassSpec, Scanner, WithTier, class::table::ClassTable, dispatch};

/// Memory of a caller for a [`ByteWriter`] or a [`StrWriter`] to fill.
///
/// [`new`](Self::new) lends a plain `&mut [u8]` and [`uninit`](Self::uninit) a
/// `&mut [MaybeUninit<u8>]`. Like `str`, the type has no size of its own, so it
/// is passed around as a `&mut Room`, at no more cost than the slice.
///
/// Its contents cannot be looked at, since they may never have been written.
/// Nor can anything uninitialized be stored, so the owner of plain bytes may
/// read all of them afterwards, also those behind the text.
///
/// ```
/// use memspan::{ByteWriter, Room, StrWriter};
///
/// let mut packet = [0; 12];
/// let mut header = ByteWriter::new(Room::new(&mut packet));
/// assert!(header.push(b"\x01\xff"));
/// let (header, rest) = header.into_parts();
///
/// let mut body = StrWriter::new(rest);
/// assert!(body.push("naïve"));
/// let (body, rest) = body.into_parts();
///
/// assert_eq!((header.len(), body.len(), rest.len()), (2, 6, 4));
/// assert_eq!(&packet, b"\x01\xffna\xc3\xafve\0\0\0\0");
/// ```
//
// Invariant: nothing uninitialized is ever stored through a `Room`. The owner
// of plain `u8`s reads them as such again, whatever a scan did to them.
//
// - Only this file reaches the slice. Handed out in any form, by a getter,
//   `Deref` or an index, it would take `MaybeUninit::uninit()` from safe code.
// - This file stores `u8`s out of a `&[u8]`. Spare bytes are no source to copy
//   from, and neither is a block that is only partly filled.
// - A slice has no fixed size, so `mem::swap` cannot exchange the contents of
//   two rooms.
#[repr(transparent)]
pub struct Room([MaybeUninit<u8>]);

impl Room {
  /// Lends initialized bytes. They can all be read again once the borrow ends,
  /// but any of them may have been overwritten.
  #[inline]
  pub const fn new(bytes: &mut [u8]) -> &mut Self {
    // SAFETY: A `MaybeUninit<u8>` is laid out as a `u8` and accepts each of its
    // values, and the new slice is as long and as unique as the old one. When
    // the borrow ends, its bytes count as `u8`s again. That holds by the
    // invariant of `Room`: all that is ever stored through one are `u8`s, by
    // `ByteWriter::push` and `CopyUntil`, in the spare part as well, and by the
    // caller through the `&mut [u8]` or `&mut str` of `into_parts`.
    Self::uninit(unsafe { &mut *(ptr::from_mut(bytes) as *mut [MaybeUninit<u8>]) })
  }

  /// Lends bytes that need not be initialized, such as those of
  /// `Vec::spare_capacity_mut`.
  #[inline]
  pub const fn uninit(bytes: &mut [MaybeUninit<u8>]) -> &mut Self {
    // SAFETY: `repr(transparent)` gives `Room` the layout of its only field,
    // which is this slice, length included. The result borrows `bytes` for as
    // long as it lives.
    unsafe { &mut *(ptr::from_mut(bytes) as *mut Self) }
  }

  /// The number of bytes lent.
  #[inline]
  pub const fn len(&self) -> usize {
    self.0.len()
  }

  /// Whether no byte is lent.
  #[inline]
  pub const fn is_empty(&self) -> bool {
    self.0.is_empty()
  }
}

/// Prints the length alone. The contents may never have been written.
impl fmt::Debug for Room {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_struct("Room").field("len", &self.len()).finish()
  }
}

/// Writes into a caller's [`Room`] and lends out just the bytes written so far.
///
/// [`push`](Self::push) appends a whole slice or nothing.
/// [`push_until`](Self::push_until) and [`push_until_in`](Self::push_until_in)
/// stop at a byte of a given class or when the room is full. Keep nothing in
/// its spare part, which a scan may overwrite.
///
/// For UTF-8, see [`StrWriter`].
pub struct ByteWriter<'b> {
  buf: &'b mut Room,
  // buf.0[..len] is initialized. Only a copy into the spare part can grow it.
  len: usize,
}

impl<'b> ByteWriter<'b> {
  /// Starts empty, regardless of the previous contents of `room`.
  #[inline]
  pub const fn new(room: &'b mut Room) -> Self {
    Self { buf: room, len: 0 }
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
    let Some(dst) = self.buf.0.get_mut(self.len..end) else {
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
    let Some(dst) = self.buf.0.get_mut(self.len..) else {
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
    let Some(dst) = self.buf.0.get_mut(self.len..) else {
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
    unsafe { self.buf.0.get_unchecked(..self.len).assume_init_ref() }
  }

  /// Splits the buffer into the written bytes and all remaining space.
  #[inline]
  pub fn into_parts(self) -> (&'b mut [u8], &'b mut Room) {
    // SAFETY: Only bytes copied into `buf` count towards `len`, so the split
    // is in bounds and its first part is initialized. The two parts are disjoint.
    let (written, spare) = unsafe {
      let (written, spare) = self.buf.0.split_at_mut_unchecked(self.len);
      (written.assume_init_mut(), spare)
    };
    (written, Room::uninit(spare))
  }

  /// Returns the whole room; what was written is forgotten.
  #[inline]
  pub fn into_room(self) -> &'b mut Room {
    self.buf
  }
}

/// A [`ByteWriter`] whose written bytes are always UTF-8.
///
/// Lengths and counts are in bytes. Both [`push_until`](Self::push_until)
/// and [`truncate`](Self::truncate) keep whole characters. A scan may
/// overwrite bytes in the spare part, so keep nothing there.
///
/// ```
/// use memspan::{Class, ClassSpec, Room, StrWriter};
///
/// struct Comma;
/// impl ClassSpec for Comma {
///   const CLASS: Class = Class::new(b",", &[]).unwrap();
/// }
///
/// let mut buf = [0; 8];
/// let mut writer = StrWriter::new(Room::new(&mut buf));
/// assert!(writer.push("a="));
/// assert_eq!(writer.push_until::<Comma>("café,tea"), 5);
/// let (text, spare) = writer.into_parts();
/// assert_eq!(text, "a=café");
/// assert_eq!(spare.len(), 1);
/// ```
pub struct StrWriter<'b>(ByteWriter<'b>);

impl<'b> StrWriter<'b> {
  /// Starts empty, regardless of the previous contents of `room`.
  #[inline]
  pub const fn new(room: &'b mut Room) -> Self {
    Self(ByteWriter::new(room))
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
  /// first byte in `C`. Returns the number of bytes appended. The scan may
  /// overwrite spare bytes.
  ///
  /// A class containing any non-ASCII byte is a compile-time error.
  /// An ASCII match always starts a character.
  #[inline]
  pub fn push_until<C: ClassSpec>(&mut self, text: &str) -> usize {
    const { assert!(C::TABLE.ascii_only, "StrWriter requires an ASCII class") };
    // Capacity can end inside a character. Check the actual count too, so
    // even an incorrect match from a kernel cannot invalidate the text.
    let n = text.floor_char_boundary(self.0.copy_until::<C>(text.as_bytes()));
    self.0.len += n;
    n
  }

  /// [`push_until`](Self::push_until) inside a region, at the tier of `scan`.
  #[inline(always)]
  pub fn push_until_in<C: ClassSpec, S: Scanner>(&mut self, scan: S, text: &str) -> usize {
    const { assert!(C::TABLE.ascii_only, "StrWriter requires an ASCII class") };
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
    // stop on character boundaries. The inner ByteWriter is private.
    unsafe { str::from_utf8_unchecked(self.0.as_bytes()) }
  }

  /// Splits the buffer into the written text and all remaining space.
  #[inline]
  pub fn into_parts(self) -> (&'b mut str, &'b mut Room) {
    let (written, spare) = self.0.into_parts();
    // SAFETY: The same whole-character invariant as in as_str holds for
    // this prefix, and `spare` does not overlap it.
    (unsafe { str::from_utf8_unchecked_mut(written) }, spare)
  }

  /// Returns the whole room; what was written is forgotten.
  #[inline]
  pub fn into_room(self) -> &'b mut Room {
    self.0.into_room()
  }
}

/// What does not compile over a [`Room`]. The first three would leave the owner
/// of plain bytes with an uninitialized one, by way of the field, of an index
/// and of a swap:
///
/// ```compile_fail,E0616
/// let mut plain = [0u8; 2];
/// memspan::Room::new(&mut plain).0[1] = core::mem::MaybeUninit::uninit();
/// ```
///
/// ```compile_fail,E0608
/// let mut plain = [0u8; 2];
/// memspan::Room::new(&mut plain)[1] = core::mem::MaybeUninit::uninit();
/// ```
///
/// ```compile_fail,E0277
/// let mut plain = [0u8; 2];
/// let mut blank = [core::mem::MaybeUninit::uninit(); 2];
/// core::mem::swap(
///   memspan::Room::new(&mut plain),
///   memspan::Room::uninit(&mut blank),
/// );
/// ```
///
/// The fourth would write over a text that is still in use:
///
/// ```compile_fail,E0499
/// use memspan::{Room, StrWriter};
///
/// let mut plain = [0u8; 2];
/// let room = Room::new(&mut plain);
/// let (kept, _) = StrWriter::new(room).into_parts();
/// assert!(StrWriter::new(room).push("no"));
/// assert!(kept.is_empty());
/// ```
#[cfg(doctest)]
struct Rejected;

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
    // Deliberate defect for Miri and MemorySanitizer: the copy also reaches the
    // byte behind `n`, for which it has no value. Unset in every shipped build.
    #[cfg(memspan_canary_uninit)]
    if let Some(slot) = self.dst.get_mut(n) {
      *slot = MaybeUninit::uninit();
    }
    let (Some(src), Some(dst)) = (self.bytes.get(..n), self.dst.get_mut(..n)) else {
      return 0;
    };

    // Every store writes a fixed-size chunk before returning the match index,
    // so the caller's length never counts an unwritten byte. What a chunk leaves
    // behind the match is not counted, but it comes from `src` too: no store
    // puts an uninitialized byte into the room.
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
  let mut writer = StrWriter::new(Room::uninit(&mut buf));
  assert!(writer.push("abc"));
  // Deliberate defect for MemorySanitizer. Count one byte never written.
  writer.0.len += 1;
  std::eprintln!("reading the unwritten room byte");
  let (text, _) = writer.into_parts();
  assert_eq!(text.as_bytes().last(), Some(&0));
}
