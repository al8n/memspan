//! Empty-writer invariants, auto-trait bounds, and layout niches for `Room`,
//! `ByteWriter`, and `StrWriter`.

use core::mem::{MaybeUninit, size_of};

use memspan::{ByteWriter, Room, StrWriter};

#[test]
fn empty_writers_report_zero_len_empty_flag_and_empty_views() {
  // Zero-capacity uninitialized and initialized rooms.
  {
    let w = ByteWriter::new(Room::uninit(&mut []));
    assert_eq!(w.len(), 0);
    assert!(w.is_empty());
    assert_eq!(w.spare(), 0);
    assert_eq!(w.as_bytes(), b"");
    let (written, spare) = w.into_parts();
    assert!(written.is_empty());
    assert!(spare.is_empty());
  }
  {
    let w = ByteWriter::new(Room::new(&mut []));
    assert_eq!(w.len(), 0);
    assert!(w.is_empty());
    assert_eq!(w.spare(), 0);
    assert_eq!(w.as_bytes(), b"");
    let (written, spare) = w.into_parts();
    assert!(written.is_empty());
    assert!(spare.is_empty());
  }
  {
    let w = StrWriter::new(Room::uninit(&mut []));
    assert_eq!(w.len(), 0);
    assert!(w.is_empty());
    assert_eq!(w.spare(), 0);
    assert_eq!(w.as_str(), "");
    let (written, spare) = w.into_parts();
    assert!(written.is_empty());
    assert!(spare.is_empty());
  }
  {
    let w = StrWriter::new(Room::new(&mut []));
    assert_eq!(w.len(), 0);
    assert!(w.is_empty());
    assert_eq!(w.spare(), 0);
    assert_eq!(w.as_str(), "");
    let (written, spare) = w.into_parts();
    assert!(written.is_empty());
    assert!(spare.is_empty());
  }

  // Non-zero-capacity uninitialized and pre-filled rooms start empty.
  {
    let mut raw = [MaybeUninit::<u8>::uninit(); 16];
    let mut w = ByteWriter::new(Room::uninit(&mut raw));
    assert_eq!(w.len(), 0);
    assert!(w.is_empty());
    assert_eq!(w.spare(), 16);
    assert_eq!(w.as_bytes(), b"");
    assert!(w.push(b"abc"));
    assert_eq!(w.len(), 3);
    assert!(w.truncate(0));
    assert_eq!(w.len(), 0);
    assert!(w.is_empty());
    assert_eq!(w.spare(), 16);
    assert_eq!(w.as_bytes(), b"");
    let (written, spare) = w.into_parts();
    assert!(written.is_empty());
    assert_eq!(spare.len(), 16);
  }
  {
    let mut raw = [0xAA_u8; 16];
    let w = ByteWriter::new(Room::new(&mut raw));
    assert_eq!(w.len(), 0);
    assert!(w.is_empty());
    assert_eq!(w.spare(), 16);
    assert_eq!(w.as_bytes(), b"");
    let (written, spare) = w.into_parts();
    assert!(written.is_empty());
    assert_eq!(spare.len(), 16);
  }
  {
    let mut raw = [MaybeUninit::<u8>::uninit(); 16];
    let mut w = StrWriter::new(Room::uninit(&mut raw));
    assert_eq!(w.len(), 0);
    assert!(w.is_empty());
    assert_eq!(w.spare(), 16);
    assert_eq!(w.as_str(), "");
    assert!(w.push("héllo"));
    assert_eq!(w.len(), 6);
    assert!(w.truncate(0));
    assert_eq!(w.len(), 0);
    assert!(w.is_empty());
    assert_eq!(w.spare(), 16);
    assert_eq!(w.as_str(), "");
    let (written, spare) = w.into_parts();
    assert!(written.is_empty());
    assert_eq!(spare.len(), 16);
  }
  {
    let mut raw = [b'X'; 16];
    let w = StrWriter::new(Room::new(&mut raw));
    assert_eq!(w.len(), 0);
    assert!(w.is_empty());
    assert_eq!(w.spare(), 16);
    assert_eq!(w.as_str(), "");
    let (written, spare) = w.into_parts();
    assert!(written.is_empty());
    assert_eq!(spare.len(), 16);
  }
}

#[test]
fn room_and_writers_implement_send_and_sync() {
  fn assert_send_sync<T: ?Sized + Send + Sync>() {}
  fn assert_send_sync_val<T: Send + Sync>(_val: &T) {}

  assert_send_sync::<Room>();
  assert_send_sync::<&Room>();
  assert_send_sync::<&mut Room>();
  assert_send_sync::<ByteWriter<'_>>();
  assert_send_sync::<StrWriter<'_>>();

  let mut buf_a = [0_u8; 8];
  let bw = ByteWriter::new(Room::new(&mut buf_a));
  assert_send_sync_val(&bw);

  let mut buf_b = [0_u8; 8];
  let sw = StrWriter::new(Room::new(&mut buf_b));
  assert_send_sync_val(&sw);
}

#[test]
fn writer_handles_have_compact_size_and_option_niche() {
  assert_eq!(size_of::<&mut Room>(), 2 * size_of::<usize>());
  assert_eq!(size_of::<Option<&mut Room>>(), size_of::<&mut Room>());

  assert_eq!(size_of::<ByteWriter<'_>>(), 3 * size_of::<usize>());
  assert_eq!(
    size_of::<Option<ByteWriter<'_>>>(),
    size_of::<ByteWriter<'_>>()
  );

  assert_eq!(size_of::<StrWriter<'_>>(), 3 * size_of::<usize>());
  assert_eq!(
    size_of::<Option<StrWriter<'_>>>(),
    size_of::<StrWriter<'_>>()
  );
}
