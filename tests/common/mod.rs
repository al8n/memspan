//! Exact-size, end-aligned heap copies of the sweeps' inputs.
//!
//! A sweep that carves its input out of a longer buffer leaves the bytes after
//! the input inside the same allocation. A kernel that reads past the end of
//! the slice then reads memory the allocation owns, and neither miri, ASan nor
//! memcheck can report it. A copy whose last byte is its allocation's last byte
//! has nothing after it that those tools do not watch.

/// Copies `input` into a heap allocation of exactly `offset + input.len()`
/// bytes, starting `offset` bytes in, so the copy ends where the allocation
/// ends. Scan `&copy[offset..]`.
///
/// A nonzero `offset` moves the start off the allocation's alignment, as the
/// carved alignment sweeps do, while the end stays flush with the allocation.
pub fn end_aligned(input: &[u8], offset: usize) -> Box<[u8]> {
  let mut copy = vec![0; offset + input.len()];
  copy[offset..].copy_from_slice(input);
  copy.into_boxed_slice()
}
