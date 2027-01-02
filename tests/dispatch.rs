//! Differential, escape-soundness, and tier-probe tests for enter-once SIMD
//! region dispatch (`Tier::dispatch`, `memspan::dispatch`, `WithTier`, and
//! `Scanner`).

mod common;

use std::{
  mem::MaybeUninit,
  sync::{Mutex, MutexGuard, PoisonError},
};

use common::end_aligned;
use memspan::{
  ByteWriter, Class, ClassSpec, Needles, Room, Scanner, StrWriter, Tier, TierKind, WithTier,
};

const KINDS: [TierKind; 6] = [
  TierKind::Scalar,
  TierKind::Sse2,
  TierKind::Avx2,
  TierKind::Avx512,
  TierKind::Neon,
  TierKind::Simd128,
];

const FILLER: u8 = b'.';
const NON_ASCII: u8 = 0xE9;

const MIRI_LENGTHS: [usize; 15] = [0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 129, 256, 260];

fn lengths() -> Vec<usize> {
  if cfg!(miri) {
    MIRI_LENGTHS.to_vec()
  } else {
    (0..=260)
      .chain([
        511, 512, 513, 527, 528, 544, 576, 1023, 1024, 1025, 1039, 1040, 1056, 1088, 4096,
      ])
      .collect()
  }
}

static LOCK: Mutex<()> = Mutex::new(());

fn lock() -> MutexGuard<'static, ()> {
  LOCK.lock().unwrap_or_else(PoisonError::into_inner)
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

fn tiers() -> Vec<Tier> {
  let roots = [Tier::scalar(), Tier::baseline(), Tier::current()]
    .into_iter()
    .chain(detected())
    .chain(assumed());
  let mut out = Vec::new();
  for root in roots {
    for tier in std::iter::once(root).chain(KINDS.map(|k| root.at_most(k))) {
      if !out.contains(&tier) {
        out.push(tier);
      }
    }
  }
  out
}

fn positions(len: usize) -> Vec<Option<usize>> {
  let mut out = Vec::new();
  if let Some(last) = len.checked_sub(1) {
    for at in [0, len / 2, last] {
      if !out.contains(&Some(at)) {
        out.push(Some(at));
      }
    }
  }
  out.push(None);
  out
}

// ── Test classes ─────────────────────────────────────────────────────────────

struct MixedClass;
impl ClassSpec for MixedClass {
  const CLASS: Class = match Class::new(b"_-", &[(b'a', b'z'), (b'A', b'Z')]) {
    Some(c) => c,
    None => panic!("invalid MixedClass"),
  };
}

struct UniversalClass;
impl ClassSpec for UniversalClass {
  const CLASS: Class = match Class::new(b"\x00\x11\x22\x33\x44\x55\x66\x77\x88", &[]) {
    Some(c) => c,
    None => panic!("invalid UniversalClass"),
  };
}

struct SmallClass;
impl ClassSpec for SmallClass {
  const CLASS: Class = match Class::new(b"\t", &[(b'a', b'z')]) {
    Some(c) => c,
    None => panic!("invalid SmallClass"),
  };
}

struct EmptyClass;
impl ClassSpec for EmptyClass {
  const CLASS: Class = match Class::new(b"", &[]) {
    Some(c) => c,
    None => panic!("invalid EmptyClass"),
  };
}

/// Exactly `COST == 24` (the upper inline edge for SSE2 `Scanner` class scans).
struct Cost24Class;
impl ClassSpec for Cost24Class {
  const CLASS: Class = match Class::new(b"abcdefghijklmnopqrstuvwx", &[]) {
    Some(c) => c,
    None => panic!("invalid Cost24Class"),
  };
}

/// `COST == 25 > 24` (triggers SSE2 cold fallback on `Scanner::skip_{while,until}_class`).
struct Cost25Class;
impl ClassSpec for Cost25Class {
  const CLASS: Class = match Class::new(b"abcdefghijklmnopqrstuvwxy", &[]) {
    Some(c) => c,
    None => panic!("invalid Cost25Class"),
  };
}

// ── Metadata & trait bounds ──────────────────────────────────────────────────

fn assert_scanner_bounds<S: Scanner>() {
  assert_eq!(core::mem::size_of::<S>(), 0);
}

struct CheckMeta;
impl WithTier for CheckMeta {
  type Output = (Tier, TierKind);

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> Self::Output {
    assert_scanner_bounds::<S>();
    (scan.tier(), scan.kind())
  }
}

#[test]
fn scanner_metadata_and_bounds_match_dispatched_tier() {
  let _guard = lock();
  for tier in tiers() {
    let (got_tier, got_kind) = tier.dispatch(CheckMeta);
    assert_eq!(got_tier, tier);
    assert_eq!(got_kind, tier.kind());
  }
  let (cur_tier, cur_kind) = memspan::dispatch(CheckMeta);
  assert_eq!(cur_tier, Tier::current());
  assert_eq!(cur_kind, Tier::current().kind());
}

// ── Differential tests for all 7 needle methods ──────────────────────────────

#[derive(Debug, PartialEq, Eq)]
struct NeedleResults {
  skip_until: Option<usize>,
  skip_until_or_non_ascii: Option<usize>,
  skip_while: usize,
  count_matches: usize,
  find_last: Option<usize>,
  skip_until_newline: usize,
  contains_any: bool,
}

struct RunNeedle<'a, Nd> {
  input: &'a [u8],
  needles: Nd,
}

impl<Nd: Needles + Copy> WithTier for RunNeedle<'_, Nd> {
  type Output = NeedleResults;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> Self::Output {
    NeedleResults {
      skip_until: scan.skip_until(self.input, self.needles),
      skip_until_or_non_ascii: scan.skip_until_or_non_ascii(self.input, self.needles),
      skip_while: scan.skip_while(self.input, self.needles),
      count_matches: scan.count_matches(self.input, self.needles),
      find_last: scan.find_last(self.input, self.needles),
      skip_until_newline: scan.skip_until_newline(self.input),
      contains_any: scan.contains_any(self.input, self.needles),
    }
  }
}

fn needle_oracle(input: &[u8], set: &[u8]) -> NeedleResults {
  let hit = |b: &u8| set.contains(b);
  NeedleResults {
    skip_until: input.iter().position(hit),
    skip_until_or_non_ascii: input.iter().position(|b| hit(b) || !b.is_ascii()),
    skip_while: input.iter().position(|b| !hit(b)).unwrap_or(input.len()),
    count_matches: input.iter().filter(|&b| hit(b)).count(),
    find_last: input.iter().rposition(hit),
    skip_until_newline: input
      .iter()
      .position(|&b| b == b'\n')
      .unwrap_or(input.len()),
    contains_any: input.iter().any(hit),
  }
}

fn check_needle_shape<Nd: Needles + Copy>(
  tiers: &[Tier],
  lengths: &[usize],
  label: &str,
  needles: Nd,
  set: &[u8],
) {
  for &len in lengths {
    // 1. Filler with optional needle at first / mid / last / none
    for at in positions(len) {
      if at.is_some() && set.is_empty() {
        continue;
      }
      let mut buf = vec![FILLER; len];
      if let Some(i) = at {
        buf[i] = set[i % set.len()];
      }
      let buf = end_aligned(&buf, 0);
      let want = needle_oracle(&buf, set);
      for &tier in tiers {
        let got = tier.dispatch(RunNeedle {
          input: &buf,
          needles,
        });
        assert_eq!(got, want, "{label} needle@{at:?} len={len} tier={tier:?}");
      }
    }
    // 2. Non-ASCII byte and newline
    if len > 0 {
      let mut buf = vec![FILLER; len];
      buf[len / 2] = NON_ASCII;
      if len > 2 {
        buf[len - 1] = b'\n';
      }
      let buf = end_aligned(&buf, 0);
      let want = needle_oracle(&buf, set);
      for &tier in tiers {
        let got = tier.dispatch(RunNeedle {
          input: &buf,
          needles,
        });
        assert_eq!(got, want, "{label} non-ascii len={len} tier={tier:?}");
      }
    }
    // 3. Run of needles broken at first / mid / last / unbroken
    if !set.is_empty() {
      for at in positions(len) {
        let mut buf: Vec<u8> = (0..len).map(|i| set[i % set.len()]).collect();
        if let Some(i) = at {
          buf[i] = FILLER;
        }
        let buf = end_aligned(&buf, 0);
        let want = needle_oracle(&buf, set);
        for &tier in tiers {
          let got = tier.dispatch(RunNeedle {
            input: &buf,
            needles,
          });
          assert_eq!(
            got, want,
            "{label} run-break@{at:?} len={len} tier={tier:?}"
          );
        }
      }
    }
  }
}

#[test]
fn dispatch_needle_methods_match_oracle_across_all_tiers() {
  let _guard = lock();
  let all_tiers = tiers();
  let lens = lengths();

  let one = b'"';
  check_needle_shape(&all_tiers, &lens, "u8", one, &[one]);
  let a1 = *b"\\";
  check_needle_shape(&all_tiers, &lens, "[u8; 1]", a1, &a1);
  let a2 = *b"\"\\";
  check_needle_shape(&all_tiers, &lens, "[u8; 2]", a2, &a2);
  let a8 = *b"\"\\{}[]()";
  check_needle_shape(&all_tiers, &lens, "[u8; 8]", a8, &a8);
  let a9 = *b"\"\\{}[]()\xff";
  check_needle_shape(&all_tiers, &lens, "[u8; 9]", a9, &a9);
  let a16 = *b"\"\\{}[]()<>;:,=+-";
  check_needle_shape(&all_tiers, &lens, "[u8; 16]", a16, &a16);
  let empty: &[u8] = b"";
  check_needle_shape(&all_tiers, &lens, "&[u8] empty", empty, empty);
  let short_slice: &[u8] = b"xyz";
  check_needle_shape(&all_tiers, &lens, "&[u8] 3", short_slice, short_slice);
  let long_slice: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789!#$%";
  check_needle_shape(&all_tiers, &lens, "&[u8] 40", long_slice, long_slice);
}

// ── Differential tests for all 19 class & built-in prefix methods ────────────

#[derive(Debug, PartialEq, Eq)]
struct ClassResults {
  skip_binary: usize,
  skip_digits: usize,
  skip_hex_digits: usize,
  skip_octal_digits: usize,
  skip_whitespace: usize,
  skip_alpha: usize,
  skip_alphanumeric: usize,
  skip_ident_start: usize,
  skip_ident: usize,
  skip_lower: usize,
  skip_upper: usize,
  skip_ascii: usize,
  skip_non_ascii: usize,
  skip_ascii_graphic: usize,
  skip_ascii_control: usize,
  skip_while_mixed: usize,
  skip_until_mixed: Option<usize>,
  skip_while_small: usize,
  skip_until_small: Option<usize>,
  skip_while_univ: usize,
  skip_until_univ: Option<usize>,
  skip_while_empty: usize,
  skip_until_empty: Option<usize>,
  skip_tchar: usize,
  skip_field_content: usize,
}

struct RunAllClasses<'a>(&'a [u8]);

impl WithTier for RunAllClasses<'_> {
  type Output = ClassResults;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> Self::Output {
    let i = self.0;
    ClassResults {
      skip_binary: scan.skip_binary(i),
      skip_digits: scan.skip_digits(i),
      skip_hex_digits: scan.skip_hex_digits(i),
      skip_octal_digits: scan.skip_octal_digits(i),
      skip_whitespace: scan.skip_whitespace(i),
      skip_alpha: scan.skip_alpha(i),
      skip_alphanumeric: scan.skip_alphanumeric(i),
      skip_ident_start: scan.skip_ident_start(i),
      skip_ident: scan.skip_ident(i),
      skip_lower: scan.skip_lower(i),
      skip_upper: scan.skip_upper(i),
      skip_ascii: scan.skip_ascii(i),
      skip_non_ascii: scan.skip_non_ascii(i),
      skip_ascii_graphic: scan.skip_ascii_graphic(i),
      skip_ascii_control: scan.skip_ascii_control(i),
      skip_while_mixed: scan.skip_while_class::<MixedClass>(i),
      skip_until_mixed: scan.skip_until_class::<MixedClass>(i),
      skip_while_small: scan.skip_while_class::<SmallClass>(i),
      skip_until_small: scan.skip_until_class::<SmallClass>(i),
      skip_while_univ: scan.skip_while_class::<UniversalClass>(i),
      skip_until_univ: scan.skip_until_class::<UniversalClass>(i),
      skip_while_empty: scan.skip_while_class::<EmptyClass>(i),
      skip_until_empty: scan.skip_until_class::<EmptyClass>(i),
      skip_tchar: scan.skip_tchar(i),
      skip_field_content: scan.skip_field_content(i),
    }
  }
}

fn scalar_class_results(i: &[u8]) -> ClassResults {
  let s = Tier::scalar();
  ClassResults {
    skip_binary: memspan::skip_binary_with(s, i),
    skip_digits: memspan::skip_digits_with(s, i),
    skip_hex_digits: memspan::skip_hex_digits_with(s, i),
    skip_octal_digits: memspan::skip_octal_digits_with(s, i),
    skip_whitespace: memspan::skip_whitespace_with(s, i),
    skip_alpha: memspan::skip_alpha_with(s, i),
    skip_alphanumeric: memspan::skip_alphanumeric_with(s, i),
    skip_ident_start: memspan::skip_ident_start_with(s, i),
    skip_ident: memspan::skip_ident_with(s, i),
    skip_lower: memspan::skip_lower_with(s, i),
    skip_upper: memspan::skip_upper_with(s, i),
    skip_ascii: memspan::skip_ascii_with(s, i),
    skip_non_ascii: memspan::skip_non_ascii_with(s, i),
    skip_ascii_graphic: memspan::skip_ascii_graphic_with(s, i),
    skip_ascii_control: memspan::skip_ascii_control_with(s, i),
    skip_while_mixed: memspan::skip_while_class_with::<MixedClass>(s, i),
    skip_until_mixed: memspan::skip_until_class_with::<MixedClass>(s, i),
    skip_while_small: memspan::skip_while_class_with::<SmallClass>(s, i),
    skip_until_small: memspan::skip_until_class_with::<SmallClass>(s, i),
    skip_while_univ: memspan::skip_while_class_with::<UniversalClass>(s, i),
    skip_until_univ: memspan::skip_until_class_with::<UniversalClass>(s, i),
    skip_while_empty: memspan::skip_while_class_with::<EmptyClass>(s, i),
    skip_until_empty: memspan::skip_until_class_with::<EmptyClass>(s, i),
    skip_tchar: memspan::skip_tchar_with(s, i),
    skip_field_content: memspan::skip_field_content_with(s, i),
  }
}

#[test]
fn dispatch_all_class_methods_match_scalar_across_all_tiers() {
  let _guard = lock();
  let all_tiers = tiers();
  let lens = lengths();

  // One representative (members, stop) corpus per class family so every kernel
  // actually traverses its full SIMD vector loop and stops at first/mid/last/none.
  const CORPORA: [(&str, &[u8], u8); 14] = [
    ("binary", b"01", b'2'),
    ("octal", b"01234567", b'8'),
    ("digits", b"0123456789", b':'),
    ("hex", b"0123456789abcdefABCDEF", b'g'),
    ("whitespace", b" \t\n\r", b'x'),
    ("lower", b"az", b'A'),
    ("upper", b"AZ", b'a'),
    ("ident", b"_az09AZ", b'-'),
    ("ascii_graphic", b"!~a", b' '),
    ("ascii_control", b"\x00\x1f\x7f", b' '),
    ("ascii", b"\x00 ~\x7f", 0x80),
    ("non_ascii", b"\x80\xc3\xff", 0x7F),
    ("tchar_and_field", b"Content-Type!#$%&'*+-.^_`|~", b':'),
    ("universal", b"\x00\x11\x22\x33\x44\x55\x66\x77\x88", 0x89),
  ];

  for (name, members, stop) in CORPORA {
    for &len in &lens {
      for at in positions(len) {
        let mut buf: Vec<u8> = (0..len).map(|i| members[i % members.len()]).collect();
        if let Some(i) = at {
          buf[i] = stop;
        }
        let buf = end_aligned(&buf, 0);
        let want = scalar_class_results(&buf);
        for &tier in &all_tiers {
          let got = tier.dispatch(RunAllClasses(&buf));
          assert_eq!(got, want, "{name} stop@{at:?} len={len} tier={tier:?}");
        }
      }
    }
  }
}

// ── Inline-loop cutoff boundary test ─────────────────────────────────────────
//
// Under Miri it keeps a shorter list of lengths, and CI's `miri-tier` legs run
// it at the SSE2, AVX2 and AVX-512 tiers.

struct RunCutoff<'a>(&'a [u8]);

impl WithTier for RunCutoff<'_> {
  type Output = (
    Option<usize>,
    Option<usize>,
    usize,
    usize,
    usize,
    usize,
    usize,
    Option<usize>,
    usize,
    Option<usize>,
  );

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> Self::Output {
    let i = self.0;
    (
      scan.skip_until(i, b':'),
      scan.skip_until(i, *b"\r\n"),
      scan.skip_while(i, *b"a\t"),
      scan.skip_ascii(i),
      scan.skip_tchar(i),
      scan.skip_field_content(i),
      scan.skip_while_class::<SmallClass>(i),
      scan.skip_until_class::<SmallClass>(i),
      scan.skip_while_class::<UniversalClass>(i),
      scan.skip_until_class::<UniversalClass>(i),
    )
  }
}

#[test]
fn dispatch_inline_cutoff_boundaries_match_scalar() {
  let _guard = lock();
  let all_tiers = tiers();
  // Cover exact 512 and 1024 inline-to-cold handoff edges across 16/32/64B tiers.
  const LENS: &[usize] = if cfg!(miri) {
    &[512, 528, 544, 576, 1024, 1040, 1056, 1088]
  } else {
    &[
      511, 512, 513, 527, 528, 543, 544, 575, 576, 1023, 1024, 1025, 1039, 1040, 1055, 1056, 1087,
      1088,
    ]
  };
  for &len in LENS {
    for &(fill, stop) in &[
      (b'a', b':'),
      (b'a', b'\r'),
      (b'a', 0x80),
      (b'a', 0x00),
      (b'\x00', b'a'),
    ] {
      // Plain places, and `len` for no stop byte at all. An optimized build may
      // compare the payload of a `None` before its tag, and memcheck reports
      // that branch.
      for at in [511, 512, 1023, 1024, len - 1, len] {
        let mut buf = vec![fill; len];
        if let Some(byte) = buf.get_mut(at) {
          *byte = stop;
        }
        let buf = end_aligned(&buf, 0);
        let want = Tier::scalar().dispatch(RunCutoff(&buf));
        for &tier in &all_tiers {
          let got = tier.dispatch(RunCutoff(&buf));
          assert_eq!(
            got, want,
            "cutoff len={len} fill={fill:#x} stop={stop:#x} at={at} tier={tier:?}"
          );
        }
      }
    }
  }
}

// ── Escaped Scanner closure soundness test ───────────────────────────────────

type EscapedOut = (
  Option<usize>,
  usize,
  usize,
  usize,
  usize,
  Option<usize>,
  Option<usize>,
);
type EscapedFn = Box<dyn Fn(&[u8]) -> EscapedOut + Send + Sync>;

struct EscapeScanner;

impl WithTier for EscapeScanner {
  type Output = EscapedFn;

  fn call<S: Scanner>(self, scan: S) -> Self::Output {
    Box::new(move |buf: &[u8]| {
      (
        scan.skip_until(buf, *b":\r\n"),
        scan.skip_while(buf, *b"X- \t"),
        scan.skip_ascii(buf),
        scan.skip_tchar(buf),
        scan.skip_field_content(buf),
        scan.skip_until_class::<MixedClass>(buf),
        scan.find_last(buf, b'\n'),
      )
    })
  }
}

#[test]
fn escaped_scanner_closure_remains_sound_and_exact_after_dispatch() {
  let _guard = lock();
  let long_line = end_aligned(
    &[
      b"X-Long-Custom-Header-Name-0123456789-ABCDEFGHIJKLMNOPQRSTUVWXYZ".as_slice(),
      b": ",
      b"application/json; charset=utf-8; boundary=0123456789abcdefghijklmnopqrstuvwxyz\r\n",
    ]
    .concat(),
    0,
  );
  let short_line = end_aligned(b"Host: a.b\r\n", 0);
  let mid_line = end_aligned(b"Content-Length: 4096\r\n", 0);
  let empty = end_aligned(b"", 0);

  let scalar_fn = Tier::scalar().dispatch(EscapeScanner);
  let want_long = scalar_fn(&long_line);
  let want_mid = scalar_fn(&mid_line);
  let want_short = scalar_fn(&short_line);
  let want_empty = scalar_fn(&empty);

  for tier in tiers() {
    let escaped = tier.dispatch(EscapeScanner);
    assert_eq!(escaped(&long_line), want_long, "escaped long at {tier:?}");
    assert_eq!(escaped(&mid_line), want_mid, "escaped mid at {tier:?}");
    assert_eq!(
      escaped(&short_line),
      want_short,
      "escaped short at {tier:?}"
    );
    assert_eq!(escaped(&empty), want_empty, "escaped empty at {tier:?}");

    #[cfg(not(target_family = "wasm"))]
    {
      let long_copy = long_line.clone();
      let handle = std::thread::spawn(move || escaped(&long_copy));
      assert_eq!(
        handle.join().expect("thread panicked"),
        want_long,
        "escaped cross-thread at {tier:?}"
      );
    }
  }
}

// ── Multi-call HTTP header block integration test ────────────────────────────

struct ParseHeaders<'a>(&'a [u8]);

impl WithTier for ParseHeaders<'_> {
  type Output = Vec<(usize, usize)>;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> Self::Output {
    let mut out = Vec::new();
    let mut rest = self.0;
    while !rest.is_empty() {
      let name_len = scan.skip_tchar(rest);
      let Some(after_name) = rest.get(name_len..) else {
        break;
      };
      let Some(after_colon) = after_name.strip_prefix(b":") else {
        break;
      };
      let ws = scan.skip_while(after_colon, *b" \t");
      let val_start = &after_colon[ws..];
      let val_len = scan.skip_field_content(val_start);
      out.push((name_len, val_len));
      let after_val = &val_start[val_len..];
      let nl = scan.skip_until_newline(after_val);
      rest = after_val.get(nl.saturating_add(1)..).unwrap_or(&[]);
    }
    out
  }
}

#[test]
fn multi_call_header_block_parse_matches_across_all_tiers() {
  let _guard = lock();
  let block = end_aligned(
    b"Host: api.example.com:8443\r\n\
      User-Agent: fulmar-client/0.1.0 (x86_64-linux)\r\n\
      Accept: text/html,application/xhtml+xml,application/xml;q=0.9\r\n\
      Content-Type: application/json; charset=utf-8\r\n\
      Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig\r\n\
      X-Custom-Header: alpha=1; beta=\"two\\\\three\"\r\n\
      TE: trailers\r\n",
    0,
  );
  let want = Tier::scalar().dispatch(ParseHeaders(&block));
  assert_eq!(want.len(), 7);
  for tier in tiers() {
    assert_eq!(
      tier.dispatch(ParseHeaders(&block)),
      want,
      "header parse mismatch at {tier:?}"
    );
  }
  assert_eq!(memspan::dispatch(ParseHeaders(&block)), want);
}

// ── High-cost (`C::COST == 24` vs `25`) SSE2 inline/cold boundary ────────────

#[derive(Debug, PartialEq, Eq)]
struct HighCostOut {
  while_24: usize,
  until_24: Option<usize>,
  while_25: usize,
  until_25: Option<usize>,
  mask64_25: u64,
  mask32_25: u32,
}

struct RunHighCost<'a>(&'a [u8], &'a [u8; 64], &'a [u8; 32]);

impl WithTier for RunHighCost<'_> {
  type Output = HighCostOut;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> HighCostOut {
    HighCostOut {
      while_24: scan.skip_while_class::<Cost24Class>(self.0),
      until_24: scan.skip_until_class::<Cost24Class>(self.0),
      while_25: scan.skip_while_class::<Cost25Class>(self.0),
      until_25: scan.skip_until_class::<Cost25Class>(self.0),
      mask64_25: scan.class_mask::<Cost25Class>(self.1),
      mask32_25: scan.class_mask_32::<Cost25Class>(self.2),
    }
  }
}

#[test]
fn dispatch_high_cost_class_boundary_cost_24_and_25() {
  let _guard = lock();
  let all_tiers = tiers();
  let lens: &[usize] = if cfg!(miri) {
    &[0, 1, 15, 16, 17, 32, 64, 129, 513, 1089]
  } else {
    &[
      0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129, 256, 512, 513, 1024, 1089,
    ]
  };
  let block64: [u8; 64] = std::array::from_fn(|i| b'a'.wrapping_add((i % 28) as u8));
  let block32: [u8; 32] = std::array::from_fn(|i| b'a'.wrapping_add((i % 28) as u8));

  for &len in lens {
    // `b'y'` is in `Cost25Class` but NOT in `Cost24Class`; `b'z'` is in neither.
    for (fill, stop) in [(b'a', b'y'), (b'a', b'z'), (b'z', b'y'), (b'z', b'a')] {
      for at in positions(len) {
        let mut raw = vec![fill; len];
        if let Some(i) = at {
          raw[i] = stop;
        }
        let buf = end_aligned(&raw, 0);
        let want = Tier::scalar().dispatch(RunHighCost(&buf, &block64, &block32));
        for &tier in &all_tiers {
          let got = tier.dispatch(RunHighCost(&buf, &block64, &block32));
          assert_eq!(
            got, want,
            "high-cost len={len} fill={fill:#x} stop={stop:#x} at={at:?} tier={tier:?}"
          );
        }
      }
    }
  }
}

// ── Escaped Scanner covering all 33 Scanner methods + rooms + Copy + Sync ────

#[derive(Debug, PartialEq, Eq)]
struct EscapedAllScan {
  skip_until_u8: Option<usize>,
  skip_until_slice: Option<usize>,
  skip_until_arr9: Option<usize>,
  skip_until_dyn: Option<usize>,
  skip_until_pair: Option<usize>,
  skip_until_or_non_ascii: Option<usize>,
  skip_until_or_non_ascii_empty: Option<usize>,
  skip_until_or_non_ascii_dyn: Option<usize>,
  skip_while: usize,
  skip_binary: usize,
  skip_digits: usize,
  skip_hex_digits: usize,
  skip_octal_digits: usize,
  skip_whitespace: usize,
  skip_alpha: usize,
  skip_alphanumeric: usize,
  skip_ident_start: usize,
  skip_ident: usize,
  skip_lower: usize,
  skip_upper: usize,
  skip_ascii: usize,
  ascii_str_len: Option<usize>,
  skip_non_ascii: usize,
  skip_ascii_graphic: usize,
  skip_ascii_control: usize,
  skip_while_small: usize,
  skip_until_small: Option<usize>,
  skip_while_cost25: usize,
  skip_until_cost25: Option<usize>,
  class_mask: u64,
  class_mask_32: u32,
  positions_count: usize,
  positions_head: [u16; 8],
  skip_tchar: usize,
  skip_field_content: usize,
  count_matches: usize,
  find_last: Option<usize>,
  skip_until_newline: usize,
  contains_any: bool,
  byte_room_pushed: usize,
  str_room_pushed: usize,
}

struct EscapedAllOut {
  tier: Tier,
  kind: TierKind,
  scan: EscapedAllScan,
}

type EscapedAllFn = Box<dyn Fn(&[u8], &[u8; 64], &[u8; 32]) -> EscapedAllOut + Send + Sync>;

struct EscapeAllScanner;

impl WithTier for EscapeAllScanner {
  type Output = EscapedAllFn;

  fn call<S: Scanner>(self, scan: S) -> Self::Output {
    let scan_copy = scan;
    Box::new(move |buf: &[u8], block64: &[u8; 64], block32: &[u8; 32]| {
      let slice: &[u8] = b":;\r\n";
      let dyn_needles: &dyn Needles = &slice;
      let arr9 = *b":;\r\n{}[]!";
      let mask = scan.class_mask::<MixedClass>(block64);
      let mask32 = scan_copy.class_mask_32::<MixedClass>(block32);
      let mut pos_out = [0u16; 64];
      let positions_count = scan.positions(mask, 10, &mut pos_out);
      let mut positions_head = [0u16; 8];
      for (dst, &src) in positions_head
        .iter_mut()
        .zip(pos_out.iter().take(positions_count))
      {
        *dst = src;
      }

      let mut b_buf = [MaybeUninit::uninit(); 192];
      let mut broom = ByteWriter::new(Room::uninit(&mut b_buf));
      let byte_room_pushed = broom.push_until_in::<MixedClass, _>(scan, buf);
      let (bw, _) = broom.into_parts();
      assert_eq!(bw, &buf[..byte_room_pushed]);

      let str_src = std::str::from_utf8(buf).unwrap_or("0123456789abcdef_hello:world");
      let mut s_buf = [MaybeUninit::uninit(); 192];
      let mut sroom = StrWriter::new(Room::uninit(&mut s_buf));
      let str_room_pushed = sroom.push_until_in::<SmallClass, _>(scan_copy, str_src);
      let (sw, _) = sroom.into_parts();
      assert_eq!(sw, &str_src[..str_room_pushed]);

      let ascii_str_len = scan.ascii_str(buf).map(|s| {
        assert_eq!(s.as_bytes().as_ptr_range(), buf.as_ptr_range());
        s.len()
      });

      EscapedAllOut {
        tier: scan.tier(),
        kind: scan_copy.kind(),
        scan: EscapedAllScan {
          skip_until_u8: scan.skip_until(buf, b':'),
          skip_until_slice: scan.skip_until(buf, slice),
          skip_until_arr9: scan.skip_until(buf, arr9),
          skip_until_dyn: scan.skip_until(buf, dyn_needles),
          skip_until_pair: scan.skip_until_pair(buf, b'\r', b'\n'),
          skip_until_or_non_ascii: scan.skip_until_or_non_ascii(buf, b':'),
          skip_until_or_non_ascii_empty: scan.skip_until_or_non_ascii(buf, []),
          skip_until_or_non_ascii_dyn: scan.skip_until_or_non_ascii(buf, dyn_needles),
          skip_while: scan.skip_while(buf, *b"0123456789aA \t"),
          skip_binary: scan.skip_binary(buf),
          skip_digits: scan.skip_digits(buf),
          skip_hex_digits: scan.skip_hex_digits(buf),
          skip_octal_digits: scan.skip_octal_digits(buf),
          skip_whitespace: scan.skip_whitespace(buf),
          skip_alpha: scan.skip_alpha(buf),
          skip_alphanumeric: scan.skip_alphanumeric(buf),
          skip_ident_start: scan.skip_ident_start(buf),
          skip_ident: scan.skip_ident(buf),
          skip_lower: scan.skip_lower(buf),
          skip_upper: scan.skip_upper(buf),
          skip_ascii: scan.skip_ascii(buf),
          ascii_str_len,
          skip_non_ascii: scan.skip_non_ascii(buf),
          skip_ascii_graphic: scan.skip_ascii_graphic(buf),
          skip_ascii_control: scan.skip_ascii_control(buf),
          skip_while_small: scan.skip_while_class::<SmallClass>(buf),
          skip_until_small: scan.skip_until_class::<SmallClass>(buf),
          skip_while_cost25: scan.skip_while_class::<Cost25Class>(buf),
          skip_until_cost25: scan.skip_until_class::<Cost25Class>(buf),
          class_mask: mask,
          class_mask_32: mask32,
          positions_count,
          positions_head,
          skip_tchar: scan.skip_tchar(buf),
          skip_field_content: scan.skip_field_content(buf),
          count_matches: scan.count_matches(buf, slice),
          find_last: scan.find_last(buf, slice),
          skip_until_newline: scan.skip_until_newline(buf),
          contains_any: scan.contains_any(buf, dyn_needles),
          byte_room_pushed,
          str_room_pushed,
        },
      }
    })
  }
}

#[test]
fn escaped_scanner_all_33_methods_long_inputs_copy_and_sync() {
  let _guard = lock();
  let short = end_aligned(b"01aA :;\r\n", 0);
  let mut long_ascii = vec![b'0'; 1120];
  long_ascii[1080] = b':';
  long_ascii[1118] = b'\r';
  long_ascii[1119] = b'\n';
  let long_ascii = end_aligned(&long_ascii, 0);
  let mut long_non_ascii = vec![b'a'; 1120];
  long_non_ascii[1060] = 0xE9;
  let long_non_ascii = end_aligned(&long_non_ascii, 0);

  let block64: [u8; 64] = std::array::from_fn(|i| b'0'.wrapping_add((i % 75) as u8));
  let block32: [u8; 32] = std::array::from_fn(|i| b'0'.wrapping_add((i % 75) as u8));

  let scalar_fn = Tier::scalar().dispatch(EscapeAllScanner);
  let inputs: [&[u8]; 3] = [&short, &long_ascii, &long_non_ascii];
  let wants: Vec<EscapedAllScan> = inputs
    .iter()
    .map(|inp| scalar_fn(inp, &block64, &block32).scan)
    .collect();

  for tier in tiers() {
    let escaped = tier.dispatch(EscapeAllScanner);
    for (idx, (&inp, want)) in inputs.iter().zip(&wants).enumerate() {
      let got = escaped(inp, &block64, &block32);
      assert_eq!(got.tier, tier);
      assert_eq!(got.kind, tier.kind());
      assert_eq!(&got.scan, want, "escaped all-33 input#{idx} at {tier:?}");
    }

    #[cfg(not(target_family = "wasm"))]
    std::thread::scope(|scope| {
      let escaped_ref = &escaped;
      let b64 = &block64;
      let b32 = &block32;
      let wants_ref = &wants;
      let inputs_ref = &inputs;
      for worker in 0..4usize {
        scope.spawn(move || {
          let idx = worker % inputs_ref.len();
          let got = escaped_ref(inputs_ref[idx], b64, b32);
          assert_eq!(got.tier, tier);
          assert_eq!(got.kind, tier.kind());
          assert_eq!(&got.scan, &wants_ref[idx]);
        });
      }
    });
  }
}

// ── Non-multiple-of-16 cutoffs, AVX-512 compare-path quads & `&dyn Needles` ──

#[derive(Debug, PartialEq, Eq)]
struct ExtendedCutoffOut {
  or_non_ascii_u8: Option<usize>,
  or_non_ascii_empty: Option<usize>,
  or_non_ascii_dyn: Option<usize>,
  until_slice: Option<usize>,
  until_arr9: Option<usize>,
  until_dyn_empty: Option<usize>,
  until_dyn_arr9: Option<usize>,
  while_slice: usize,
  while_dyn_arr9: usize,
  count_dyn_arr9: usize,
  find_last_dyn_arr9: Option<usize>,
  contains_dyn_arr9: bool,
  while_small: usize,
  until_small: Option<usize>,
}

struct RunExtendedCutoff<'a> {
  input: &'a [u8],
  slice: &'a [u8],
  arr9: [u8; 9],
  dyn_empty: &'a dyn Needles,
  dyn_arr9: &'a dyn Needles,
}

impl WithTier for RunExtendedCutoff<'_> {
  type Output = ExtendedCutoffOut;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> ExtendedCutoffOut {
    let i = self.input;
    ExtendedCutoffOut {
      or_non_ascii_u8: scan.skip_until_or_non_ascii(i, b':'),
      or_non_ascii_empty: scan.skip_until_or_non_ascii(i, []),
      or_non_ascii_dyn: scan.skip_until_or_non_ascii(i, self.dyn_arr9),
      until_slice: scan.skip_until(i, self.slice),
      until_arr9: scan.skip_until(i, self.arr9),
      until_dyn_empty: scan.skip_until(i, self.dyn_empty),
      until_dyn_arr9: scan.skip_until(i, self.dyn_arr9),
      while_slice: scan.skip_while(i, self.slice),
      while_dyn_arr9: scan.skip_while(i, self.dyn_arr9),
      count_dyn_arr9: scan.count_matches(i, self.dyn_arr9),
      find_last_dyn_arr9: scan.find_last(i, self.dyn_arr9),
      contains_dyn_arr9: scan.contains_any(i, self.dyn_arr9),
      while_small: scan.skip_while_class::<SmallClass>(i),
      until_small: scan.skip_until_class::<SmallClass>(i),
    }
  }
}

#[test]
fn dispatch_non_multiple_of_16_cutoffs_avx512_quads_and_dyn_needles() {
  let _guard = lock();
  let all_tiers = tiers();
  let lens: &[usize] = if cfg!(miri) {
    &[450, 513, 1025, 1089]
  } else {
    &[385, 450, 513, 529, 545, 577, 1025, 1041, 1057, 1089]
  };
  let slice: &[u8] = b":;!?@#$%^";
  let arr9 = *b":;!?@#$%^";
  let empty: [u8; 0] = [];
  let dyn_empty: &dyn Needles = &empty;
  let dyn_arr9: &dyn Needles = &arr9;

  for &len in lens {
    let base_candidates: &[usize] = if cfg!(miri) {
      &[128, 256, 384, 512, 1024]
    } else {
      &[0, 63, 64, 128, 192, 256, 320, 384, 511, 512, 1023, 1024]
    };
    let mut spots = Vec::new();
    for p in base_candidates.iter().copied().chain([len - 1, len]) {
      if p <= len && !spots.contains(&p) {
        spots.push(p);
      }
    }

    for (fill, stop) in [(b'a', b':'), (b'a', 0xE9), (b':', b'a')] {
      for &at in &spots {
        let mut raw = vec![fill; len];
        if at < len {
          raw[at] = stop;
        }
        let buf = end_aligned(&raw, 0);
        let make = || RunExtendedCutoff {
          input: &buf,
          slice,
          arr9,
          dyn_empty,
          dyn_arr9,
        };
        let want = Tier::scalar().dispatch(make());
        for &tier in &all_tiers {
          let got = tier.dispatch(make());
          assert_eq!(
            got, want,
            "extended cutoff len={len} fill={fill:#x} stop={stop:#x} at={at} tier={tier:?}"
          );
        }
      }
    }
  }
}

// ── `Scanner::skip_ascii` `len > 256` 16-byte SWAR early-exit seams ──────────

struct SkipAsciiOnly<'a>(&'a [u8]);

impl WithTier for SkipAsciiOnly<'_> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    scan.skip_ascii(self.0)
  }
}

#[test]
fn dispatch_skip_ascii_long_swar_head_every_offset_0_to_15() {
  let _guard = lock();
  let all_tiers = tiers();

  for len in [256usize, 257, 300] {
    let mut raw = vec![b'a'; len];
    let buf = end_aligned(&raw, 0);
    for &tier in &all_tiers {
      assert_eq!(tier.dispatch(SkipAsciiOnly(&buf)), len);
    }

    for at in (0..16).chain([16, 17, len - 1]) {
      raw[at] = if at % 2 == 0 { 0x80 } else { 0xFF };
      let buf = end_aligned(&raw, 0);
      for &tier in &all_tiers {
        assert_eq!(
          tier.dispatch(SkipAsciiOnly(&buf)),
          at,
          "skip_ascii len={len} at={at} tier={tier:?}"
        );
      }
      raw[at] = b'a';
    }

    // Two non-ASCII bytes in `0..16` must return the lowest index.
    let pairs: &[(usize, usize)] = if cfg!(miri) {
      &[(0, 1), (0, 15), (3, 12), (7, 8), (14, 15)]
    } else {
      &[
        (0, 1),
        (0, 7),
        (0, 15),
        (1, 2),
        (3, 12),
        (7, 8),
        (8, 15),
        (14, 15),
      ]
    };
    for &(first, second) in pairs {
      raw[first] = 0x80;
      raw[second] = 0xFF;
      let buf = end_aligned(&raw, 0);
      for &tier in &all_tiers {
        assert_eq!(
          tier.dispatch(SkipAsciiOnly(&buf)),
          first,
          "skip_ascii pair ({first},{second}) len={len} tier={tier:?}"
        );
      }
      raw[first] = b'a';
      raw[second] = b'a';
    }
  }
}

// ── Tier probe parity tests ──────────────────────────────────────────────────

#[cfg(memspan_tier_probe)]
mod probe {
  use std::hint::black_box;

  use memspan::{
    __tier_probe::{self, TIERS, Tier as Counter},
    Scanner, Tier, TierKind, WithTier,
  };

  use super::{Cost25Class, FILLER, MixedClass, end_aligned, lock, tiers};

  const LEN: usize = 4096;

  fn kernels_entered(f: impl FnOnce()) -> [usize; TIERS] {
    let _guard = lock();
    __tier_probe::reset();
    f();
    __tier_probe::snapshot()
  }

  fn counter_of(kind: TierKind) -> Counter {
    match kind {
      TierKind::Scalar => Counter::Scalar,
      TierKind::Sse2 if cfg!(memspan_disable_sse2) => Counter::Scalar,
      TierKind::Sse2 => Counter::Sse2,
      TierKind::Avx2 => Counter::Avx2,
      TierKind::Avx512 => Counter::Avx512,
      TierKind::Neon => Counter::Neon,
      TierKind::Simd128 => Counter::Simd128,
      other => panic!("no counter for {other:?}"),
    }
  }

  struct ProbeAll26<'a> {
    fill: &'a [u8],
    run: &'a [u8],
    digits: &'a [u8],
    binary: &'a [u8],
    hex: &'a [u8],
    octal: &'a [u8],
    ws: &'a [u8],
    lower: &'a [u8],
    upper: &'a [u8],
    non_ascii: &'a [u8],
    ctrl: &'a [u8],
  }

  impl WithTier for ProbeAll26<'_> {
    type Output = usize;

    #[inline(always)]
    fn call<S: Scanner>(self, scan: S) -> usize {
      let mut acc = 0usize;
      let slice: &[u8] = b"\"\\{";
      acc = acc.wrapping_add(scan.skip_until(self.fill, b'"').unwrap_or(0));
      acc = acc.wrapping_add(scan.skip_until(self.fill, *b"\"\\").unwrap_or(0));
      acc = acc.wrapping_add(scan.skip_until(self.fill, slice).unwrap_or(0));
      acc = acc.wrapping_add(scan.skip_until_or_non_ascii(self.fill, b'"').unwrap_or(0));
      acc = acc.wrapping_add(scan.skip_until_or_non_ascii(self.fill, []).unwrap_or(0));
      acc = acc.wrapping_add(scan.skip_while(self.run, *b"\"\\"));
      acc = acc.wrapping_add(scan.skip_while(self.run, slice));
      acc = acc.wrapping_add(scan.skip_binary(self.binary));
      acc = acc.wrapping_add(scan.skip_digits(self.digits));
      acc = acc.wrapping_add(scan.skip_hex_digits(self.hex));
      acc = acc.wrapping_add(scan.skip_octal_digits(self.octal));
      acc = acc.wrapping_add(scan.skip_whitespace(self.ws));
      acc = acc.wrapping_add(scan.skip_alpha(self.lower));
      acc = acc.wrapping_add(scan.skip_alphanumeric(self.lower));
      acc = acc.wrapping_add(scan.skip_ident_start(self.lower));
      acc = acc.wrapping_add(scan.skip_ident(self.lower));
      acc = acc.wrapping_add(scan.skip_lower(self.lower));
      acc = acc.wrapping_add(scan.skip_upper(self.upper));
      acc = acc.wrapping_add(scan.skip_ascii(self.lower));
      acc = acc.wrapping_add(scan.skip_non_ascii(self.non_ascii));
      acc = acc.wrapping_add(scan.skip_ascii_graphic(self.lower));
      acc = acc.wrapping_add(scan.skip_ascii_control(self.ctrl));
      acc = acc.wrapping_add(scan.skip_while_class::<MixedClass>(self.lower));
      acc = acc.wrapping_add(scan.skip_until_class::<MixedClass>(self.fill).unwrap_or(0));
      acc = acc.wrapping_add(scan.skip_tchar(self.lower));
      acc = acc.wrapping_add(scan.skip_field_content(self.lower));
      acc = acc.wrapping_add(scan.count_matches(self.run, *b"\"\\"));
      acc = acc.wrapping_add(scan.find_last(self.run, *b"\"\\").unwrap_or(0));
      acc = acc.wrapping_add(scan.skip_until_newline(self.fill));
      acc = acc.wrapping_add(usize::from(scan.contains_any(self.fill, b'"')));
      acc
    }
  }

  fn run_with_all26(tier: Tier, p: &ProbeAll26<'_>) -> usize {
    let mut acc = 0usize;
    let slice: &[u8] = b"\"\\{";
    acc = acc.wrapping_add(memspan::skip_until_with(tier, p.fill, b'"').unwrap_or(0));
    acc = acc.wrapping_add(memspan::skip_until_with(tier, p.fill, *b"\"\\").unwrap_or(0));
    acc = acc.wrapping_add(memspan::skip_until_with(tier, p.fill, slice).unwrap_or(0));
    acc = acc.wrapping_add(memspan::skip_until_or_non_ascii_with(tier, p.fill, b'"').unwrap_or(0));
    acc = acc.wrapping_add(memspan::skip_until_or_non_ascii_with(tier, p.fill, []).unwrap_or(0));
    acc = acc.wrapping_add(memspan::skip_while_with(tier, p.run, *b"\"\\"));
    acc = acc.wrapping_add(memspan::skip_while_with(tier, p.run, slice));
    acc = acc.wrapping_add(memspan::skip_binary_with(tier, p.binary));
    acc = acc.wrapping_add(memspan::skip_digits_with(tier, p.digits));
    acc = acc.wrapping_add(memspan::skip_hex_digits_with(tier, p.hex));
    acc = acc.wrapping_add(memspan::skip_octal_digits_with(tier, p.octal));
    acc = acc.wrapping_add(memspan::skip_whitespace_with(tier, p.ws));
    acc = acc.wrapping_add(memspan::skip_alpha_with(tier, p.lower));
    acc = acc.wrapping_add(memspan::skip_alphanumeric_with(tier, p.lower));
    acc = acc.wrapping_add(memspan::skip_ident_start_with(tier, p.lower));
    acc = acc.wrapping_add(memspan::skip_ident_with(tier, p.lower));
    acc = acc.wrapping_add(memspan::skip_lower_with(tier, p.lower));
    acc = acc.wrapping_add(memspan::skip_upper_with(tier, p.upper));
    acc = acc.wrapping_add(memspan::skip_ascii_with(tier, p.lower));
    acc = acc.wrapping_add(memspan::skip_non_ascii_with(tier, p.non_ascii));
    acc = acc.wrapping_add(memspan::skip_ascii_graphic_with(tier, p.lower));
    acc = acc.wrapping_add(memspan::skip_ascii_control_with(tier, p.ctrl));
    acc = acc.wrapping_add(memspan::skip_while_class_with::<MixedClass>(tier, p.lower));
    acc = acc.wrapping_add(memspan::skip_until_class_with::<MixedClass>(tier, p.fill).unwrap_or(0));
    acc = acc.wrapping_add(memspan::skip_tchar_with(tier, p.lower));
    acc = acc.wrapping_add(memspan::skip_field_content_with(tier, p.lower));
    acc = acc.wrapping_add(memspan::count_matches_with(tier, p.run, *b"\"\\"));
    acc = acc.wrapping_add(memspan::find_last_with(tier, p.run, *b"\"\\").unwrap_or(0));
    acc = acc.wrapping_add(memspan::skip_until_newline_with(tier, p.fill));
    acc = acc.wrapping_add(usize::from(memspan::contains_any_with(tier, p.fill, b'"')));
    acc
  }

  #[test]
  fn dispatch_matches_per_call_tier_probe_counts_at_every_length_and_tier() {
    for len in [8usize, 16, 24, 32, 48, 64, 200, LEN] {
      let fill = end_aligned(&vec![FILLER; len], 0);
      let run = end_aligned(&vec![b'"'; len], 0);
      let digits = end_aligned(&vec![b'7'; len], 0);
      let binary = end_aligned(&vec![b'1'; len], 0);
      let hex = end_aligned(&vec![b'f'; len], 0);
      let octal = end_aligned(&vec![b'7'; len], 0);
      let ws = end_aligned(&vec![b' '; len], 0);
      let lower = end_aligned(&vec![b'a'; len], 0);
      let upper = end_aligned(&vec![b'A'; len], 0);
      let non_ascii = end_aligned(&vec![0xFF; len], 0);
      let ctrl = end_aligned(&vec![0x7F; len], 0);

      for tier in tiers() {
        let make_probe = || ProbeAll26 {
          fill: &fill,
          run: &run,
          digits: &digits,
          binary: &binary,
          hex: &hex,
          octal: &octal,
          ws: &ws,
          lower: &lower,
          upper: &upper,
          non_ascii: &non_ascii,
          ctrl: &ctrl,
        };
        let p = make_probe();
        let mut got_ans = 0;
        let mut want_ans = 0;
        let got_hits = kernels_entered(|| got_ans = black_box(tier.dispatch(make_probe())));
        let want_hits = kernels_entered(|| want_ans = black_box(run_with_all26(tier, &p)));
        assert_eq!(got_ans, want_ans, "answer mismatch len={len} tier={tier:?}");
        assert_eq!(
          got_hits, want_hits,
          "tier_probe hit mismatch len={len} tier={tier:?}"
        );
      }
    }
  }

  #[test]
  fn scalar_dispatch_never_enters_simd_kernels() {
    let fill = end_aligned(&[FILLER; LEN], 0);
    let run = end_aligned(&[b'"'; LEN], 0);
    let digits = end_aligned(&[b'7'; LEN], 0);
    let binary = end_aligned(&[b'1'; LEN], 0);
    let hex = end_aligned(&[b'f'; LEN], 0);
    let octal = end_aligned(&[b'7'; LEN], 0);
    let ws = end_aligned(&[b' '; LEN], 0);
    let lower = end_aligned(&[b'a'; LEN], 0);
    let upper = end_aligned(&[b'A'; LEN], 0);
    let non_ascii = end_aligned(&[0xFF; LEN], 0);
    let ctrl = end_aligned(&[0x7F; LEN], 0);

    let entered = kernels_entered(|| {
      black_box(Tier::scalar().dispatch(ProbeAll26 {
        fill: &fill,
        run: &run,
        digits: &digits,
        binary: &binary,
        hex: &hex,
        octal: &octal,
        ws: &ws,
        lower: &lower,
        upper: &upper,
        non_ascii: &non_ascii,
        ctrl: &ctrl,
      }));
    });
    assert!(entered[Counter::Scalar as usize] > 0);
    for counter in Counter::ALL {
      if counter != Counter::Scalar {
        assert_eq!(
          entered[counter as usize],
          0,
          "Tier::scalar().dispatch entered {} kernel",
          counter.name()
        );
      }
    }
  }

  #[test]
  fn dispatch_at_every_tier_hits_expected_counter_on_long_input() {
    let lower = end_aligned(&[b'a'; LEN], 0);
    struct TcharOnly<'a>(&'a [u8]);
    impl WithTier for TcharOnly<'_> {
      type Output = usize;
      #[inline(always)]
      fn call<S: Scanner>(self, scan: S) -> usize {
        scan.skip_tchar(self.0)
      }
    }
    for tier in tiers() {
      let expected = counter_of(tier.kind());
      let entered = kernels_entered(|| {
        assert_eq!(black_box(tier.dispatch(TcharOnly(&lower))), LEN);
      });
      for counter in Counter::ALL {
        assert_eq!(
          entered[counter as usize],
          usize::from(counter == expected),
          "dispatch skip_tchar at {tier:?} entered {} {} time(s)",
          counter.name(),
          entered[counter as usize]
        );
      }
    }
  }

  #[test]
  fn the_mask_step_enters_kernels_of_its_own_tier_only() {
    struct MaskStep<'a>(&'a [u8; 64], &'a [u8; 32], &'a mut [u16; 64]);

    impl WithTier for MaskStep<'_> {
      type Output = usize;

      #[inline(always)]
      fn call<S: Scanner>(self, scan: S) -> usize {
        let mask = scan.class_mask::<MixedClass>(self.0);
        let half = scan.class_mask_32::<MixedClass>(self.1);
        scan.positions(mask ^ u64::from(half), 0, self.2)
      }
    }

    for tier in tiers() {
      let expected = counter_of(tier.kind());
      let mut out = [0; 64];
      let entered = kernels_entered(|| {
        black_box(tier.dispatch(MaskStep(&[b'a'; 64], &[b'a'; 32], &mut out)));
      });
      // Below AVX2 the positions come from scalar code.
      let positions = match expected {
        Counter::Avx2 | Counter::Avx512 => expected,
        _ => Counter::Scalar,
      };
      for counter in Counter::ALL {
        let want = 2 * usize::from(counter == expected) + usize::from(counter == positions);
        assert_eq!(
          entered[counter as usize],
          want,
          "the mask step at {tier:?} entered {}",
          counter.name()
        );
      }
    }
  }

  #[test]
  fn cost25_and_disable_sse2_probe_invariants() {
    struct RunCost25<'a>(&'a [u8], &'a [u8]);

    impl WithTier for RunCost25<'_> {
      type Output = (usize, Option<usize>, usize, Option<usize>);

      #[inline(always)]
      fn call<S: Scanner>(self, scan: S) -> Self::Output {
        (
          scan.skip_while_class::<Cost25Class>(self.0),
          scan.skip_until_class::<Cost25Class>(self.1),
          scan.skip_ascii(self.0),
          scan.ascii_str(self.0).map(str::len),
        )
      }
    }

    for len in [0usize, 8, 16, 24, 32, 48, 63, 64, 65, 200] {
      let run = end_aligned(&vec![b'a'; len], 0);
      let fill = end_aligned(&vec![b'z'; len], 0);
      for tier in tiers() {
        let mut got_ans = (0, None, 0, None);
        let mut want_ans = (0, None, 0, None);
        let got_hits =
          kernels_entered(|| got_ans = black_box(tier.dispatch(RunCost25(&run, &fill))));
        let want_hits = kernels_entered(|| {
          want_ans = black_box((
            memspan::skip_while_class_with::<Cost25Class>(tier, &run),
            memspan::skip_until_class_with::<Cost25Class>(tier, &fill),
            memspan::skip_ascii_with(tier, &run),
            memspan::ascii_str_with(tier, &run).map(str::len),
          ));
        });
        assert_eq!(got_ans, want_ans, "cost25 answer len={len} tier={tier:?}");
        assert_eq!(got_hits, want_hits, "cost25 hits len={len} tier={tier:?}");
        if cfg!(memspan_disable_sse2) {
          assert_eq!(
            got_hits[Counter::Sse2 as usize],
            0,
            "memspan_disable_sse2 entered SSE2 at len={len} tier={tier:?}"
          );
        }
      }
    }
  }
}
