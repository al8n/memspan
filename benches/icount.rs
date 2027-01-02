//! Deterministic instruction-count and zero-noise allocation benchmark driver for `memspan`.
//!
//! Exercises every public scanning, classification, room, ASCII validation, and enter-once region
//! dispatch operation for `ci/bench/icount_run.py` under Valgrind Callgrind (two-point `k1`/`k2`
//! iteration differencing) and exact zero-noise allocation counting.

#![forbid(unsafe_op_in_unsafe_fn)]

#[cfg(not(miri))]
mod driver {
  use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    env,
    hint::black_box,
    mem::MaybeUninit,
    process,
    sync::atomic::{AtomicBool, Ordering},
  };

  use memspan::{
    ByteWriter, Class, ClassSpec, Needles, Room, Scanner, StrWriter, WithTier, ascii_str, dispatch,
    first_of_class_16, skip,
  };

  const INPUT_LEN: usize = 2048;
  const WARMUP_ITERS: usize = 4;

  static COUNTING_ACTIVE: AtomicBool = AtomicBool::new(false);

  thread_local! {
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
    static LIVE_BYTES: Cell<usize> = const { Cell::new(0) };
    static PEAK_BYTES: Cell<usize> = const { Cell::new(0) };
  }

  struct CountingAllocator;

  // SAFETY: Every method forwards directly to `std::alloc::System` with identical arguments,
  // upholding `GlobalAlloc`'s contract exactly as `System` does. Bookkeeping runs only while
  // `COUNTING_ACTIVE` is true and accesses `const`-initialized `Cell` thread-locals via `try_with`,
  // never allocating or re-entering the global allocator.
  unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
      // SAFETY: Caller upholds `GlobalAlloc::alloc`'s contract, forwarded verbatim to `System`.
      let ptr = unsafe { System.alloc(layout) };
      if !ptr.is_null() && COUNTING_ACTIVE.load(Ordering::Relaxed) {
        record_alloc(layout.size());
      }
      ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
      // SAFETY: Caller upholds `GlobalAlloc::alloc_zeroed`'s contract, forwarded verbatim to
      // `System`.
      let ptr = unsafe { System.alloc_zeroed(layout) };
      if !ptr.is_null() && COUNTING_ACTIVE.load(Ordering::Relaxed) {
        record_alloc(layout.size());
      }
      ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
      // SAFETY: Caller upholds `GlobalAlloc::realloc`'s contract (`ptr` originated from `System`
      // with `layout`), forwarded verbatim to `System`.
      let out = unsafe { System.realloc(ptr, layout, new_size) };
      if !out.is_null() && COUNTING_ACTIVE.load(Ordering::Relaxed) {
        record_realloc(layout.size(), new_size);
      }
      out
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
      if COUNTING_ACTIVE.load(Ordering::Relaxed) {
        record_dealloc(layout.size());
      }
      // SAFETY: Caller upholds `GlobalAlloc::dealloc`'s contract (`ptr` originated from `System`
      // with `layout`), forwarded verbatim to `System`.
      unsafe { System.dealloc(ptr, layout) }
    }
  }

  #[global_allocator]
  static ALLOCATOR: CountingAllocator = CountingAllocator;

  fn record_alloc(size: usize) {
    let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
    let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(size)));
    let _ = LIVE_BYTES.try_with(|live| {
      let now = live.get().saturating_add(size);
      live.set(now);
      let _ = PEAK_BYTES.try_with(|peak| {
        if now > peak.get() {
          peak.set(now);
        }
      });
    });
  }

  fn record_realloc(old_size: usize, new_size: usize) {
    let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
    let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(new_size)));
    let _ = LIVE_BYTES.try_with(|live| {
      let now = if new_size >= old_size {
        live.get().saturating_add(new_size - old_size)
      } else {
        live.get().saturating_sub(old_size - new_size)
      };
      live.set(now);
      let _ = PEAK_BYTES.try_with(|peak| {
        if now > peak.get() {
          peak.set(now);
        }
      });
    });
  }

  fn record_dealloc(size: usize) {
    let _ = LIVE_BYTES.try_with(|live| live.set(live.get().saturating_sub(size)));
  }

  #[derive(Debug, Clone, Copy, PartialEq, Eq)]
  struct AllocStats {
    alloc_count: usize,
    alloc_bytes: usize,
    peak_bytes: usize,
  }

  struct CountingGuard;

  impl Drop for CountingGuard {
    fn drop(&mut self) {
      COUNTING_ACTIVE.store(false, Ordering::Relaxed);
    }
  }

  fn measure_alloc(body: impl FnOnce() -> u64) -> (u64, AllocStats) {
    ALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    LIVE_BYTES.with(|l| l.set(0));
    PEAK_BYTES.with(|p| p.set(0));

    COUNTING_ACTIVE.store(true, Ordering::Relaxed);
    let guard = CountingGuard;
    let checksum = black_box(body());
    drop(guard);

    let stats = AllocStats {
      alloc_count: ALLOC_COUNT.with(Cell::get),
      alloc_bytes: ALLOC_BYTES.with(Cell::get),
      peak_bytes: PEAK_BYTES.with(Cell::get),
    };
    (checksum, stats)
  }

  struct CustomIdentClass;
  impl ClassSpec for CustomIdentClass {
    const CLASS: Class =
      Class::new(b"_-", &[(b'a', b'z'), (b'A', b'Z'), (b'0', b'9')]).expect("valid class");
  }

  struct DelimClass;
  impl ClassSpec for DelimClass {
    const CLASS: Class = Class::new(b",;:\r\n", &[]).expect("valid delim class");
  }

  memspan::skip_class! {
    fn skip_macro_ident(
      bytes = [b'_', b'-'],
      ranges = [b'a'..=b'z', b'A'..=b'Z', b'0'..=b'9'],
    );
  }

  fn repeat_to_len(fragment: &[u8], target_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(target_len + fragment.len());
    while out.len() < target_len {
      out.extend_from_slice(fragment);
    }
    out.truncate(target_len);
    out
  }

  /// Shared 0..=7 octet run lengths (each length appears twice) for all `*_short` rows.
  const SHORT_RUN_LENS: [usize; 16] = [3, 0, 6, 1, 5, 2, 7, 4, 1, 6, 0, 4, 7, 2, 5, 3];

  fn build_short_runs(fill: &[u8], delim: &[u8]) -> Fixture {
    let mut out = Vec::with_capacity(INPUT_LEN + 16);
    let mut fill_idx = 0usize;
    let mut delim_idx = 0usize;
    let mut run_idx = 0usize;
    while out.len() < INPUT_LEN {
      let run_len = SHORT_RUN_LENS[run_idx % SHORT_RUN_LENS.len()];
      for _ in 0..run_len {
        out.push(fill[fill_idx % fill.len()]);
        fill_idx += 1;
      }
      out.push(delim[delim_idx % delim.len()]);
      delim_idx += 1;
      run_idx += 1;
    }
    out.truncate(INPUT_LEN);
    Fixture::Bytes(out)
  }

  fn build_short_runs_seq(fill: &[u8], delim_seq: &[u8]) -> Fixture {
    let mut out = Vec::with_capacity(INPUT_LEN + 16);
    let mut fill_idx = 0usize;
    let mut run_idx = 0usize;
    while out.len() < INPUT_LEN {
      let run_len = SHORT_RUN_LENS[run_idx % SHORT_RUN_LENS.len()];
      for _ in 0..run_len {
        out.push(fill[fill_idx % fill.len()]);
        fill_idx += 1;
      }
      out.extend_from_slice(delim_seq);
      run_idx += 1;
    }
    out.truncate(INPUT_LEN);
    Fixture::Bytes(out)
  }

  #[inline(always)]
  fn scan_all_until<Nd: Needles + Copy>(input: &[u8], needles: Nd) -> u64 {
    let mut pos = 0usize;
    let mut acc = 1u64;
    while pos < input.len() {
      let Some(hit) = skip::skip_until(&input[pos..], needles) else {
        break;
      };
      pos += hit;
      acc = acc
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(pos as u64);
      pos += 1;
    }
    acc
  }

  #[inline(always)]
  fn scan_all_while_fn(input: &[u8], f: impl Fn(&[u8]) -> usize) -> u64 {
    let mut pos = 0usize;
    let mut acc = 1u64;
    while pos < input.len() {
      let n = f(&input[pos..]);
      pos += n;
      acc = acc
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(pos as u64);
      pos += 1;
    }
    acc
  }

  struct HeaderScan<'a>(&'a [u8]);

  impl WithTier for HeaderScan<'_> {
    type Output = u64;

    #[inline(always)]
    fn call<S: Scanner>(self, scan: S) -> u64 {
      let mut rest = self.0;
      let mut acc = 1u64;
      while !rest.is_empty() {
        let name = scan.skip_tchar(rest);
        if let Some(s) = scan.ascii_str(&rest[..name]) {
          acc = acc.wrapping_add(s.len() as u64);
        }
        let Some(after_name) = rest.get(name..) else {
          break;
        };
        let Some(after_colon) = after_name.strip_prefix(b":") else {
          break;
        };
        let val = scan.skip_field_content(after_colon);
        acc = acc
          .wrapping_mul(0x9e37_79b9_7f4a_7c15)
          .wrapping_add(val as u64);
        let Some(tail) = after_colon.get(val..) else {
          break;
        };
        let nl = scan.skip_until_newline(tail);
        rest = tail.get(nl.saturating_add(1)..).unwrap_or(&[]);
      }
      acc
    }
  }

  struct ByteWriterPushUntilIn<'a>(&'a [u8]);

  impl WithTier for ByteWriterPushUntilIn<'_> {
    type Output = u64;

    #[inline(always)]
    fn call<S: Scanner>(self, scan: S) -> u64 {
      let mut storage = [MaybeUninit::<u8>::uninit(); 128];
      let mut pos = 0usize;
      let mut acc = 1u64;
      while pos < self.0.len() {
        let mut writer = ByteWriter::new(Room::uninit(&mut storage));
        assert!(writer.push(b"k="));
        let n = writer.push_until_in::<DelimClass, S>(scan, &self.0[pos..]);
        acc = acc
          .wrapping_mul(0x9e37_79b9_7f4a_7c15)
          .wrapping_add(writer.as_bytes().len() as u64);
        pos += n.saturating_add(1);
      }
      acc
    }
  }

  struct StrWriterPushUntilIn<'a>(&'a str);

  impl WithTier for StrWriterPushUntilIn<'_> {
    type Output = u64;

    #[inline(always)]
    fn call<S: Scanner>(self, scan: S) -> u64 {
      let mut storage = [0u8; 128];
      let mut pos = 0usize;
      let mut acc = 1u64;
      while pos < self.0.len() {
        let mut writer = StrWriter::new(Room::new(&mut storage));
        assert!(writer.push("v="));
        let n = writer.push_until_in::<DelimClass, S>(scan, &self.0[pos..]);
        let (written, _) = writer.into_parts();
        acc = acc
          .wrapping_mul(0x9e37_79b9_7f4a_7c15)
          .wrapping_add(written.len() as u64);
        pos += n;
        if let Some(ch) = self.0[pos..].chars().next() {
          pos += ch.len_utf8();
        } else {
          break;
        }
      }
      acc
    }
  }

  enum Fixture {
    Bytes(Vec<u8>),
    Text(String),
    Blocks(Vec<[u8; 16]>),
  }

  struct Case {
    name: &'static str,
    build: fn() -> Fixture,
    run: fn(&Fixture) -> u64,
  }

  fn build_comments() -> Fixture {
    Fixture::Bytes(repeat_to_len(
      b"# warm cache comment line before newline\n# second line with payload data\n# short\n",
      INPUT_LEN,
    ))
  }

  fn build_graphql() -> Fixture {
    Fixture::Bytes(repeat_to_len(
      b"query GetUser($id: ID!, $limit: Int = 10) { user(id: $id) { id, name, bio } }\n",
      INPUT_LEN,
    ))
  }

  fn build_crlf() -> Fixture {
    Fixture::Bytes(repeat_to_len(
      b"Host: example.com\r\nContent-Type: application/json\r\nAccept: */*\r\n",
      INPUT_LEN,
    ))
  }

  fn build_quotes_utf8() -> Fixture {
    Fixture::Bytes(repeat_to_len(
      "name: \"Ada Lovelace\", city: \"caf\u{00e9} \\\"notes\\\" \\\\ ok\"\n".as_bytes(),
      INPUT_LEN,
    ))
  }

  fn build_spaces() -> Fixture {
    Fixture::Bytes(repeat_to_len(
      b"        key=value        # trailing spaces                \n",
      INPUT_LEN,
    ))
  }

  fn build_ws() -> Fixture {
    Fixture::Bytes(repeat_to_len(
      b" \t\r\n  alpha \t\t\n\r beta    gamma\r\n\t ",
      INPUT_LEN,
    ))
  }

  fn build_binary() -> Fixture {
    Fixture::Bytes(repeat_to_len(
      b"01011001010111001010x011010101010y",
      INPUT_LEN,
    ))
  }

  fn build_octal() -> Fixture {
    Fixture::Bytes(repeat_to_len(b"01234567765432100123x76543210y", INPUT_LEN))
  }

  fn build_digits() -> Fixture {
    Fixture::Bytes(repeat_to_len(
      b"12345678909876543210x420987654321y",
      INPUT_LEN,
    ))
  }

  fn build_hex() -> Fixture {
    Fixture::Bytes(repeat_to_len(
      b"deadBEEF0123456789abcdefABCDEFx00ffz",
      INPUT_LEN,
    ))
  }

  fn build_alpha() -> Fixture {
    Fixture::Bytes(repeat_to_len(
      b"HelloWorldAsciiLettersOnly1alphaBeta2",
      INPUT_LEN,
    ))
  }

  fn build_alnum() -> Fixture {
    Fixture::Bytes(repeat_to_len(b"AlphaNum1234567890xyz_fooBar99!", INPUT_LEN))
  }

  fn build_ident_start() -> Fixture {
    Fixture::Bytes(repeat_to_len(b"_alphaBeta_GammaDelta0_ident1", INPUT_LEN))
  }

  fn build_ident() -> Fixture {
    Fixture::Bytes(repeat_to_len(
      b"identifier_name_0123456789-next_ident_99;",
      INPUT_LEN,
    ))
  }

  fn build_lower() -> Fixture {
    Fixture::Bytes(repeat_to_len(
      b"abcdefghijklmnopqrstuvwxyzabcXdefghijklY",
      INPUT_LEN,
    ))
  }

  fn build_upper() -> Fixture {
    Fixture::Bytes(repeat_to_len(
      b"ABCDEFGHIJKLMNOPQRSTUVWXYZABCxDEFGHIJKLy",
      INPUT_LEN,
    ))
  }

  fn build_ascii() -> Fixture {
    Fixture::Bytes(repeat_to_len(
      "plain ascii prefix of reasonable length before utf8 \u{00e9} more ascii text \u{00fc}"
        .as_bytes(),
      INPUT_LEN,
    ))
  }

  fn build_non_ascii() -> Fixture {
    Fixture::Bytes(repeat_to_len(
      "\u{00e9}\u{00fc}\u{00f6}\u{00e4}\u{00df}\u{00e9}\u{00fc}\u{00f6}a\u{00e4}\u{00df}\u{00e9}\u{00fc}b".as_bytes(),
      INPUT_LEN,
    ))
  }

  fn build_graphic() -> Fixture {
    Fixture::Bytes(repeat_to_len(
      b"visible!@#$%^&*()_+-=[]{}|;:',.<>/? 1234567890\t",
      INPUT_LEN,
    ))
  }

  fn build_control() -> Fixture {
    Fixture::Bytes(repeat_to_len(
      b"\x00\x01\x02\x07\x08\x09\x0a\x0d\x1b\x1f\x7fA\x00\x01\x02\x03\x04\x05\x06\x07B",
      INPUT_LEN,
    ))
  }

  fn build_tchar() -> Fixture {
    Fixture::Bytes(repeat_to_len(
      b"Content-Type!#$%&'*+-.^_`|~0123: value\r\n",
      INPUT_LEN,
    ))
  }

  fn build_field_content() -> Fixture {
    Fixture::Bytes(repeat_to_len(
      b"application/json; charset=utf-8\tkeep-alive\r\n",
      INPUT_LEN,
    ))
  }

  fn build_custom_ident() -> Fixture {
    Fixture::Bytes(repeat_to_len(
      b"my-custom_ident-0123456789:next_tok-42,",
      INPUT_LEN,
    ))
  }

  fn build_str_room() -> Fixture {
    let mut s = String::with_capacity(INPUT_LEN + 64);
    let frag = "alpha_beta_gamma_delta,caf\u{00e9}_tea_coffee;omega_1234567890:";
    while s.len() < INPUT_LEN {
      s.push_str(frag);
    }
    Fixture::Text(s)
  }

  fn build_blocks() -> Fixture {
    let mut blocks = Vec::with_capacity(128);
    for i in 0..128usize {
      let mut blk = [b'a'; 16];
      let pos = i % 17;
      if pos < 16 {
        blk[pos] = b',';
      }
      blocks.push(blk);
    }
    Fixture::Blocks(blocks)
  }

  fn build_short_until_newline() -> Fixture {
    build_short_runs(b"abcdefgh", b"\n")
  }

  fn build_short_until_delim() -> Fixture {
    build_short_runs(b"abcdefgh", b" \t\r\n,")
  }

  fn build_short_until_crlf() -> Fixture {
    build_short_runs_seq(b"abcdefgh", b"\r\n")
  }

  fn build_short_until_quote_or_non_ascii() -> Fixture {
    build_short_runs(b"abcdefgh", &[b'"', b'\\', 0x80])
  }

  fn build_short_until_line_break() -> Fixture {
    build_short_runs(b"abcdefgh", b"\n\r")
  }

  fn build_short_while_space() -> Fixture {
    build_short_runs(b" ", b"x")
  }

  fn build_short_while_ws() -> Fixture {
    build_short_runs(b" \t\r\n", b"x")
  }

  fn build_short_binary() -> Fixture {
    build_short_runs(b"0110", b"x")
  }

  fn build_short_octal() -> Fixture {
    build_short_runs(b"01234567", b"8")
  }

  fn build_short_digits() -> Fixture {
    build_short_runs(b"0123456789", b"x")
  }

  fn build_short_hex() -> Fixture {
    build_short_runs(b"09afAF", b"g")
  }

  fn build_short_alpha() -> Fixture {
    build_short_runs(b"aZbY", b"0")
  }

  fn build_short_alnum() -> Fixture {
    build_short_runs(b"aZ09", b"_")
  }

  fn build_short_ident_start() -> Fixture {
    build_short_runs(b"_aZb", b"0")
  }

  fn build_short_ident() -> Fixture {
    build_short_runs(b"_aZ0", b"-")
  }

  fn build_short_lower() -> Fixture {
    build_short_runs(b"abcd", b"A")
  }

  fn build_short_upper() -> Fixture {
    build_short_runs(b"ABCD", b"a")
  }

  fn build_short_ascii() -> Fixture {
    build_short_runs(b"abcdefgh", &[0x80])
  }

  fn build_short_non_ascii() -> Fixture {
    build_short_runs(b"\xc3\xa9\xc3\xbc\xc3\xb6\xc3\xa4", b"a")
  }

  fn build_short_graphic() -> Fixture {
    build_short_runs(b"a!0~", b" ")
  }

  fn build_short_control() -> Fixture {
    build_short_runs(b"\x00\x09\x0a\x1f\x7f", b"A")
  }

  fn build_short_tchar() -> Fixture {
    build_short_runs(b"aZ09!#$%&'*+-.^_`|~", b":")
  }

  fn build_short_field_content() -> Fixture {
    build_short_runs(b"aB0 \t;=", b"\r")
  }

  fn build_short_custom_ident() -> Fixture {
    build_short_runs(b"aB_9-z", b":,")
  }

  #[inline(never)]
  fn run_skip_until_u8(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    black_box(scan_all_until(black_box(input), black_box(b'\n')))
  }

  #[inline(never)]
  fn run_skip_until_array(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    black_box(scan_all_until(black_box(input), black_box(*b" \t\r\n,")))
  }

  #[inline(never)]
  fn run_skip_until_slice(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    let needles: &[u8] = b" \t\r\n,";
    black_box(scan_all_until(black_box(input), black_box(needles)))
  }

  #[inline(never)]
  fn run_skip_until_pair(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    let input = black_box(input.as_slice());
    let mut pos = 0usize;
    let mut acc = 1u64;
    while pos < input.len() {
      let Some(hit) = skip::skip_until_pair(&input[pos..], b'\r', b'\n') else {
        break;
      };
      pos += hit;
      acc = acc
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(pos as u64);
      pos += 2;
    }
    black_box(acc)
  }

  #[inline(never)]
  fn run_skip_until_or_non_ascii(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    let input = black_box(input.as_slice());
    let mut pos = 0usize;
    let mut acc = 1u64;
    while pos < input.len() {
      let Some(hit) = skip::skip_until_or_non_ascii(&input[pos..], *b"\"\\") else {
        break;
      };
      pos += hit;
      acc = acc
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(pos as u64);
      pos += 1;
    }
    black_box(acc)
  }

  #[inline(never)]
  fn run_skip_while_u8(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    black_box(scan_all_while_fn(black_box(input), |s| {
      skip::skip_while(s, b' ')
    }))
  }

  #[inline(never)]
  fn run_skip_while_array(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    black_box(scan_all_while_fn(black_box(input), |s| {
      skip::skip_while(s, *b" \t\r\n")
    }))
  }

  #[inline(never)]
  fn run_skip_binary(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    black_box(scan_all_while_fn(black_box(input), skip::skip_binary))
  }

  #[inline(never)]
  fn run_skip_octal_digits(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    black_box(scan_all_while_fn(black_box(input), skip::skip_octal_digits))
  }

  #[inline(never)]
  fn run_skip_digits(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    black_box(scan_all_while_fn(black_box(input), skip::skip_digits))
  }

  #[inline(never)]
  fn run_skip_hex_digits(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    black_box(scan_all_while_fn(black_box(input), skip::skip_hex_digits))
  }

  #[inline(never)]
  fn run_skip_whitespace(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    black_box(scan_all_while_fn(black_box(input), skip::skip_whitespace))
  }

  #[inline(never)]
  fn run_skip_alpha(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    black_box(scan_all_while_fn(black_box(input), skip::skip_alpha))
  }

  #[inline(never)]
  fn run_skip_alphanumeric(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    black_box(scan_all_while_fn(black_box(input), skip::skip_alphanumeric))
  }

  #[inline(never)]
  fn run_skip_ident_start(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    black_box(scan_all_while_fn(black_box(input), skip::skip_ident_start))
  }

  #[inline(never)]
  fn run_skip_ident(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    black_box(scan_all_while_fn(black_box(input), skip::skip_ident))
  }

  #[inline(never)]
  fn run_skip_lower(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    black_box(scan_all_while_fn(black_box(input), skip::skip_lower))
  }

  #[inline(never)]
  fn run_skip_upper(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    black_box(scan_all_while_fn(black_box(input), skip::skip_upper))
  }

  #[inline(never)]
  fn run_skip_ascii(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    black_box(scan_all_while_fn(black_box(input), skip::skip_ascii))
  }

  #[inline(never)]
  fn run_skip_non_ascii(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    black_box(scan_all_while_fn(black_box(input), skip::skip_non_ascii))
  }

  #[inline(never)]
  fn run_skip_ascii_graphic(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    black_box(scan_all_while_fn(
      black_box(input),
      skip::skip_ascii_graphic,
    ))
  }

  #[inline(never)]
  fn run_skip_ascii_control(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    black_box(scan_all_while_fn(
      black_box(input),
      skip::skip_ascii_control,
    ))
  }

  #[inline(never)]
  fn run_skip_tchar(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    black_box(scan_all_while_fn(black_box(input), skip::skip_tchar))
  }

  #[inline(never)]
  fn run_skip_field_content(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    black_box(scan_all_while_fn(
      black_box(input),
      skip::skip_field_content,
    ))
  }

  #[inline(never)]
  fn run_skip_while_class(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    black_box(scan_all_while_fn(
      black_box(input),
      skip::skip_while_class::<CustomIdentClass>,
    ))
  }

  #[inline(never)]
  fn run_skip_until_class(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    let input = black_box(input.as_slice());
    let mut pos = 0usize;
    let mut acc = 1u64;
    while pos < input.len() {
      let Some(hit) = skip::skip_until_class::<DelimClass>(&input[pos..]) else {
        break;
      };
      pos += hit;
      acc = acc
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(pos as u64);
      pos += 1;
    }
    black_box(acc)
  }

  #[inline(never)]
  fn run_skip_class_macro(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    black_box(scan_all_while_fn(black_box(input), skip_macro_ident))
  }

  #[inline(never)]
  fn run_count_matches(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    let input = black_box(input.as_slice());
    let mut acc = 1u64;
    for chunk in input.chunks(128) {
      acc = acc
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(skip::count_matches(chunk, *b" \t\r\n,") as u64);
    }
    black_box(acc)
  }

  #[inline(never)]
  fn run_find_last(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    let input = black_box(input.as_slice());
    let mut acc = 1u64;
    for chunk in input.chunks(64) {
      let idx = skip::find_last(chunk, *b" \t\r\n,").unwrap_or(chunk.len());
      acc = acc
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(idx as u64);
    }
    black_box(acc)
  }

  #[inline(never)]
  fn run_skip_until_newline(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    let input = black_box(input.as_slice());
    let mut pos = 0usize;
    let mut acc = 1u64;
    while pos < input.len() {
      let n = skip::skip_until_newline(&input[pos..]);
      pos += n;
      acc = acc
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(pos as u64);
      pos += 1;
    }
    black_box(acc)
  }

  #[inline(never)]
  fn run_contains_any(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    let input = black_box(input.as_slice());
    let mut acc = 1u64;
    for chunk in input.chunks(32) {
      acc = acc
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(u64::from(skip::contains_any(chunk, *b"\r\n,")));
    }
    black_box(acc)
  }

  #[inline(never)]
  fn run_ascii_str(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    let input = black_box(input.as_slice());
    let mut acc = 1u64;
    for chunk in input.chunks(48) {
      let val = match ascii_str(chunk) {
        Some(s) => s.len() as u64 + 1,
        None => 0x55,
      };
      acc = acc.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(val);
    }
    black_box(acc)
  }

  #[inline(never)]
  fn run_byte_writer_push_until(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    let input = black_box(input.as_slice());
    let mut storage = [MaybeUninit::<u8>::uninit(); 128];
    let mut pos = 0usize;
    let mut acc = 1u64;
    while pos < input.len() {
      let mut writer = ByteWriter::new(Room::uninit(&mut storage));
      assert!(writer.push(b"k="));
      let n = writer.push_until::<DelimClass>(&input[pos..]);
      acc = acc
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(writer.as_bytes().len() as u64);
      pos += n.saturating_add(1);
    }
    black_box(acc)
  }

  #[inline(never)]
  fn run_byte_writer_push_until_plain(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    let input = black_box(input.as_slice());
    let mut storage = [0u8; 128];
    let mut pos = 0usize;
    let mut acc = 1u64;
    while pos < input.len() {
      let mut writer = ByteWriter::new(Room::new(&mut storage));
      assert!(writer.push(b"k="));
      let n = writer.push_until::<DelimClass>(&input[pos..]);
      acc = acc
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(writer.as_bytes().len() as u64);
      pos += n.saturating_add(1);
    }
    black_box(acc)
  }

  #[inline(never)]
  fn run_byte_writer_push_until_in(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    black_box(dispatch(ByteWriterPushUntilIn(black_box(input.as_slice()))))
  }

  #[inline(never)]
  fn run_str_writer_push_until(f: &Fixture) -> u64 {
    let Fixture::Text(text) = f else {
      unreachable!()
    };
    let text = black_box(text.as_str());
    let mut storage = [MaybeUninit::<u8>::uninit(); 128];
    let mut pos = 0usize;
    let mut acc = 1u64;
    while pos < text.len() {
      let mut writer = StrWriter::new(Room::uninit(&mut storage));
      assert!(writer.push("v="));
      let n = writer.push_until::<DelimClass>(&text[pos..]);
      let (written, _) = writer.into_parts();
      acc = acc
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(written.len() as u64);
      pos += n;
      if let Some(ch) = text[pos..].chars().next() {
        pos += ch.len_utf8();
      } else {
        break;
      }
    }
    black_box(acc)
  }

  #[inline(never)]
  fn run_str_writer_push_until_plain(f: &Fixture) -> u64 {
    let Fixture::Text(text) = f else {
      unreachable!()
    };
    let text = black_box(text.as_str());
    let mut storage = [0u8; 128];
    let mut pos = 0usize;
    let mut acc = 1u64;
    while pos < text.len() {
      let mut writer = StrWriter::new(Room::new(&mut storage));
      assert!(writer.push("v="));
      let n = writer.push_until::<DelimClass>(&text[pos..]);
      let (written, _) = writer.into_parts();
      acc = acc
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(written.len() as u64);
      pos += n;
      if let Some(ch) = text[pos..].chars().next() {
        pos += ch.len_utf8();
      } else {
        break;
      }
    }
    black_box(acc)
  }

  #[inline(never)]
  fn run_str_writer_push_until_in(f: &Fixture) -> u64 {
    let Fixture::Text(text) = f else {
      unreachable!()
    };
    black_box(dispatch(StrWriterPushUntilIn(black_box(text.as_str()))))
  }

  #[inline(never)]
  fn run_dispatch_region(f: &Fixture) -> u64 {
    let Fixture::Bytes(input) = f else {
      unreachable!()
    };
    black_box(dispatch(HeaderScan(black_box(input.as_slice()))))
  }

  #[inline(never)]
  fn run_first_of_class_16(f: &Fixture) -> u64 {
    let Fixture::Blocks(blocks) = f else {
      unreachable!()
    };
    let mut acc = 1u64;
    for blk in black_box(blocks.as_slice()) {
      acc = acc
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(first_of_class_16::<DelimClass>(blk) as u64);
    }
    black_box(acc)
  }

  const CASES: &[Case] = &[
    Case {
      name: "skip_until_u8",
      build: build_comments,
      run: run_skip_until_u8,
    },
    Case {
      name: "skip_until_array",
      build: build_graphql,
      run: run_skip_until_array,
    },
    Case {
      name: "skip_until_slice",
      build: build_graphql,
      run: run_skip_until_slice,
    },
    Case {
      name: "skip_until_pair",
      build: build_crlf,
      run: run_skip_until_pair,
    },
    Case {
      name: "skip_until_or_non_ascii",
      build: build_quotes_utf8,
      run: run_skip_until_or_non_ascii,
    },
    Case {
      name: "skip_while_u8",
      build: build_spaces,
      run: run_skip_while_u8,
    },
    Case {
      name: "skip_while_array",
      build: build_ws,
      run: run_skip_while_array,
    },
    Case {
      name: "skip_binary",
      build: build_binary,
      run: run_skip_binary,
    },
    Case {
      name: "skip_octal_digits",
      build: build_octal,
      run: run_skip_octal_digits,
    },
    Case {
      name: "skip_digits",
      build: build_digits,
      run: run_skip_digits,
    },
    Case {
      name: "skip_hex_digits",
      build: build_hex,
      run: run_skip_hex_digits,
    },
    Case {
      name: "skip_whitespace",
      build: build_ws,
      run: run_skip_whitespace,
    },
    Case {
      name: "skip_alpha",
      build: build_alpha,
      run: run_skip_alpha,
    },
    Case {
      name: "skip_alphanumeric",
      build: build_alnum,
      run: run_skip_alphanumeric,
    },
    Case {
      name: "skip_ident_start",
      build: build_ident_start,
      run: run_skip_ident_start,
    },
    Case {
      name: "skip_ident",
      build: build_ident,
      run: run_skip_ident,
    },
    Case {
      name: "skip_lower",
      build: build_lower,
      run: run_skip_lower,
    },
    Case {
      name: "skip_upper",
      build: build_upper,
      run: run_skip_upper,
    },
    Case {
      name: "skip_ascii",
      build: build_ascii,
      run: run_skip_ascii,
    },
    Case {
      name: "skip_non_ascii",
      build: build_non_ascii,
      run: run_skip_non_ascii,
    },
    Case {
      name: "skip_ascii_graphic",
      build: build_graphic,
      run: run_skip_ascii_graphic,
    },
    Case {
      name: "skip_ascii_control",
      build: build_control,
      run: run_skip_ascii_control,
    },
    Case {
      name: "skip_tchar",
      build: build_tchar,
      run: run_skip_tchar,
    },
    Case {
      name: "skip_field_content",
      build: build_field_content,
      run: run_skip_field_content,
    },
    Case {
      name: "skip_while_class",
      build: build_custom_ident,
      run: run_skip_while_class,
    },
    Case {
      name: "skip_until_class",
      build: build_custom_ident,
      run: run_skip_until_class,
    },
    Case {
      name: "skip_class_macro",
      build: build_custom_ident,
      run: run_skip_class_macro,
    },
    Case {
      name: "count_matches",
      build: build_graphql,
      run: run_count_matches,
    },
    Case {
      name: "find_last",
      build: build_graphql,
      run: run_find_last,
    },
    Case {
      name: "skip_until_newline",
      build: build_crlf,
      run: run_skip_until_newline,
    },
    Case {
      name: "contains_any",
      build: build_graphql,
      run: run_contains_any,
    },
    Case {
      name: "ascii_str",
      build: build_ascii,
      run: run_ascii_str,
    },
    Case {
      name: "byte_writer_push_until",
      build: build_custom_ident,
      run: run_byte_writer_push_until,
    },
    Case {
      name: "byte_writer_push_until_plain",
      build: build_custom_ident,
      run: run_byte_writer_push_until_plain,
    },
    Case {
      name: "byte_writer_push_until_in",
      build: build_custom_ident,
      run: run_byte_writer_push_until_in,
    },
    Case {
      name: "str_writer_push_until",
      build: build_str_room,
      run: run_str_writer_push_until,
    },
    Case {
      name: "str_writer_push_until_plain",
      build: build_str_room,
      run: run_str_writer_push_until_plain,
    },
    Case {
      name: "str_writer_push_until_in",
      build: build_str_room,
      run: run_str_writer_push_until_in,
    },
    Case {
      name: "dispatch_region",
      build: build_crlf,
      run: run_dispatch_region,
    },
    Case {
      name: "first_of_class_16",
      build: build_blocks,
      run: run_first_of_class_16,
    },
    Case {
      name: "skip_until_u8_short",
      build: build_short_until_newline,
      run: run_skip_until_u8,
    },
    Case {
      name: "skip_until_array_short",
      build: build_short_until_delim,
      run: run_skip_until_array,
    },
    Case {
      name: "skip_until_slice_short",
      build: build_short_until_delim,
      run: run_skip_until_slice,
    },
    Case {
      name: "skip_until_pair_short",
      build: build_short_until_crlf,
      run: run_skip_until_pair,
    },
    Case {
      name: "skip_until_or_non_ascii_short",
      build: build_short_until_quote_or_non_ascii,
      run: run_skip_until_or_non_ascii,
    },
    Case {
      name: "skip_until_newline_short",
      build: build_short_until_line_break,
      run: run_skip_until_newline,
    },
    Case {
      name: "skip_while_u8_short",
      build: build_short_while_space,
      run: run_skip_while_u8,
    },
    Case {
      name: "skip_while_array_short",
      build: build_short_while_ws,
      run: run_skip_while_array,
    },
    Case {
      name: "skip_binary_short",
      build: build_short_binary,
      run: run_skip_binary,
    },
    Case {
      name: "skip_octal_digits_short",
      build: build_short_octal,
      run: run_skip_octal_digits,
    },
    Case {
      name: "skip_digits_short",
      build: build_short_digits,
      run: run_skip_digits,
    },
    Case {
      name: "skip_hex_digits_short",
      build: build_short_hex,
      run: run_skip_hex_digits,
    },
    Case {
      name: "skip_whitespace_short",
      build: build_short_while_ws,
      run: run_skip_whitespace,
    },
    Case {
      name: "skip_alpha_short",
      build: build_short_alpha,
      run: run_skip_alpha,
    },
    Case {
      name: "skip_alphanumeric_short",
      build: build_short_alnum,
      run: run_skip_alphanumeric,
    },
    Case {
      name: "skip_ident_start_short",
      build: build_short_ident_start,
      run: run_skip_ident_start,
    },
    Case {
      name: "skip_ident_short",
      build: build_short_ident,
      run: run_skip_ident,
    },
    Case {
      name: "skip_lower_short",
      build: build_short_lower,
      run: run_skip_lower,
    },
    Case {
      name: "skip_upper_short",
      build: build_short_upper,
      run: run_skip_upper,
    },
    Case {
      name: "skip_ascii_short",
      build: build_short_ascii,
      run: run_skip_ascii,
    },
    Case {
      name: "skip_non_ascii_short",
      build: build_short_non_ascii,
      run: run_skip_non_ascii,
    },
    Case {
      name: "skip_ascii_graphic_short",
      build: build_short_graphic,
      run: run_skip_ascii_graphic,
    },
    Case {
      name: "skip_ascii_control_short",
      build: build_short_control,
      run: run_skip_ascii_control,
    },
    Case {
      name: "skip_tchar_short",
      build: build_short_tchar,
      run: run_skip_tchar,
    },
    Case {
      name: "skip_field_content_short",
      build: build_short_field_content,
      run: run_skip_field_content,
    },
    Case {
      name: "skip_while_class_short",
      build: build_short_custom_ident,
      run: run_skip_while_class,
    },
    Case {
      name: "skip_until_class_short",
      build: build_short_custom_ident,
      run: run_skip_until_class,
    },
    Case {
      name: "skip_class_macro_short",
      build: build_short_custom_ident,
      run: run_skip_class_macro,
    },
  ];

  fn find_case(name: &str) -> &'static Case {
    CASES.iter().find(|c| c.name == name).unwrap_or_else(|| {
      eprintln!("unknown icount case: `{name}`");
      process::exit(2);
    })
  }

  fn check_cases() {
    for case in CASES {
      let fixture = (case.build)();
      let first = (case.run)(&fixture);
      let second = (case.run)(&fixture);
      if first == 0 || first != second {
        eprintln!(
          "icount check failed for `{}`: checksums ({first:#x}, {second:#x}) must be deterministic and non-zero",
          case.name
        );
        process::exit(1);
      }
    }
    println!("icount check ok ({} cases)", CASES.len());
  }

  fn check_alloc_cases() {
    let (_, probe) = measure_alloc(|| {
      let b = black_box(Box::new([0xA5u64; 4]));
      b[0]
    });
    if probe.alloc_count == 0 || probe.alloc_bytes == 0 {
      eprintln!("icount alloc check failed: counting allocator did not observe probe allocation");
      process::exit(1);
    }

    for case in CASES {
      let fixture = (case.build)();
      for _ in 0..WARMUP_ITERS {
        black_box((case.run)(black_box(&fixture)));
      }
      let (sum1, stats1) = measure_alloc(|| (case.run)(black_box(&fixture)));
      let (sum2, stats2) = measure_alloc(|| (case.run)(black_box(&fixture)));
      if sum1 == 0 || sum1 != sum2 {
        eprintln!(
          "icount alloc check failed for `{}`: checksum ({sum1:#x}, {sum2:#x}) must be deterministic and non-zero",
          case.name
        );
        process::exit(1);
      }
      if stats1 != stats2
        || stats1.alloc_count != 0
        || stats1.alloc_bytes != 0
        || stats1.peak_bytes != 0
      {
        eprintln!(
          "icount alloc check failed for `{}`: expected 0 global allocations, got ({stats1:?}, {stats2:?})",
          case.name
        );
        process::exit(1);
      }
    }
    println!("icount alloc check ok ({} cases)", CASES.len());
  }

  fn emit_alloc_json(selected: Option<&str>) {
    let _ = measure_alloc(|| 0);
    let targets: Vec<&'static Case> = match selected {
      Some(name) => vec![find_case(name)],
      None => CASES.iter().collect(),
    };
    println!("{{");
    println!("  \"cases\": {{");
    for (idx, case) in targets.iter().enumerate() {
      let fixture = (case.build)();
      for _ in 0..WARMUP_ITERS {
        black_box((case.run)(black_box(&fixture)));
      }
      let (_, stats) = measure_alloc(|| (case.run)(black_box(&fixture)));
      let comma = if idx + 1 < targets.len() { "," } else { "" };
      println!(
        "    \"{}\": {{\"alloc_count\": {}, \"alloc_bytes\": {}, \"peak_bytes\": {}}}{comma}",
        case.name, stats.alloc_count, stats.alloc_bytes, stats.peak_bytes
      );
    }
    println!("  }}");
    println!("}}");
  }

  fn run_counted(name: &str, iters: usize) {
    let case = find_case(name);
    let fixture = (case.build)();
    for _ in 0..WARMUP_ITERS {
      black_box((case.run)(black_box(&fixture)));
    }
    let mut checksum = 0u64;
    for _ in 0..iters {
      checksum = checksum.wrapping_add(black_box((case.run)(black_box(&fixture))));
    }
    black_box(checksum);
    println!("{name} {iters:08} {checksum:016x}");
  }

  fn usage() -> ! {
    eprintln!(
      "usage: icount --list | --check | --alloc [--check | <case>] | <case> <iters> | --only <case> --iterations <iters>"
    );
    process::exit(2);
  }

  pub(super) fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
      check_cases();
      return;
    }

    let mut list = false;
    let mut check = false;
    let mut alloc = false;
    let mut only: Option<String> = None;
    let mut iterations: Option<usize> = None;
    let mut positional: Vec<String> = Vec::new();

    let mut idx = 0;
    while idx < args.len() {
      match args[idx].as_str() {
        "--list" => {
          list = true;
          idx += 1;
        }
        "--check" | "--test" | "--verify" => {
          check = true;
          idx += 1;
        }
        "--alloc" => {
          alloc = true;
          idx += 1;
        }
        "--only" => {
          idx += 1;
          if idx >= args.len() {
            usage();
          }
          only = Some(args[idx].clone());
          idx += 1;
        }
        "--iterations" => {
          idx += 1;
          if idx >= args.len() {
            usage();
          }
          iterations = Some(args[idx].parse::<usize>().unwrap_or_else(|_| usage()));
          idx += 1;
        }
        // Criterion flags passed by `cargo bench --benches -- --quick --output-format criterion`.
        "--bench" | "--quick" => {
          idx += 1;
        }
        "--output-format" => {
          idx += 2;
        }
        flag if flag.starts_with('-') => usage(),
        value => {
          positional.push(value.to_owned());
          idx += 1;
        }
      }
    }

    if list {
      if check || alloc || only.is_some() || iterations.is_some() || !positional.is_empty() {
        usage();
      }
      for case in CASES {
        println!("{}", case.name);
      }
      return;
    }

    if alloc {
      if iterations.is_some() {
        usage();
      }
      if check {
        if only.is_some() || !positional.is_empty() {
          usage();
        }
        check_alloc_cases();
        return;
      }
      let selected = match (only.as_deref(), positional.as_slice()) {
        (Some(name), []) => Some(name),
        (None, [name]) => Some(name.as_str()),
        (None, []) => None,
        _ => usage(),
      };
      emit_alloc_json(selected);
      return;
    }

    if check {
      if only.is_some() || iterations.is_some() || !positional.is_empty() {
        usage();
      }
      check_cases();
      return;
    }

    if only.is_none() && iterations.is_none() && positional.is_empty() {
      check_cases();
      return;
    }

    let (case_name, iters) = match (only, iterations, positional.as_slice()) {
      (Some(name), Some(n), []) => (name, n),
      (None, None, [name, n_str]) => {
        let n = n_str.parse::<usize>().unwrap_or_else(|_| usage());
        (name.clone(), n)
      }
      _ => usage(),
    };

    if iters == 0 {
      eprintln!("iterations must be positive");
      process::exit(2);
    }

    run_counted(&case_name, iters);
  }
}

#[cfg(not(miri))]
fn main() {
  driver::main();
}

#[cfg(miri)]
fn main() {}
