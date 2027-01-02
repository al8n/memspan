//! Targeted tests filling coverage gaps that the topical test files miss.
//!
//! Three classes of gap addressed here:
//!
//! 1. **Needle counts that aren't otherwise exercised**: the `&[u8]` and
//!    `[u8; N]` impls dispatch on needle count via per-arm `match`. The
//!    existing topical tests cover N ∈ {1, 3, 4, 6, 7, 8} but skip 2 and 5
//!    for slices — and for fixed arrays they skip 2 and 5 entirely in the
//!    long-input (SIMD) paths. Each missing arm corresponds to a distinct
//!    `eq_any_mask_const_{sse2,avx2,avx512}` instantiation and a distinct
//!    `prefix_len{N}` / `tail_find{N}` scalar function.
//!
//! 2. **Inputs long enough to enter the unrolled 2×CHUNK loop**: the
//!    AVX-512 path has CHUNK=64 with a 64-byte probe, so the unrolled
//!    loop is only entered at len ≥ 192. The AVX2 path has CHUNK=32
//!    (probe 32, 2×CHUNK 64), so the unrolled loop is only entered at
//!    len ≥ 96. Existing ASCII-class tests cap at len=96 (just barely
//!    misses AVX-512 unrolled).
//!
//! 3. **Empty / dynamic slice arms** at long lengths — covers the
//!    `[] => …` empty arm and the `_ => eq_any_mask_dynamic_*` fallback
//!    arm in each slice impl.

mod common;

use common::end_aligned;
use memspan::{Class, Needles, Tier, TierKind, skip};

const KINDS: [TierKind; 6] = [
  TierKind::Scalar,
  TierKind::Sse2,
  TierKind::Avx2,
  TierKind::Avx512,
  TierKind::Neon,
  TierKind::Simd128,
];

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

// Lengths picked to traverse every chunk-loop branch on every backend:
// - SSE  CHUNK=16 → unrolled loop at len ≥ 48; tail-overlap at len % 16 != 0
// - AVX2 CHUNK=32 → unrolled loop at len ≥ 96; tail-overlap at len % 32 != 0
// - AVX-512 CHUNK=64 → unrolled loop at len ≥ 192; tail-overlap at len % 64 != 0
const LONG_LENS: &[usize] = &[
  16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 95, 96, 97, 127, 128, 129, 191, 192, 193, 255, 256, 257,
  319, 320, 384, 385,
];

fn scalar_count(input: &[u8], needles: &[u8]) -> usize {
  input.iter().filter(|&&b| needles.contains(&b)).count()
}

fn scalar_find_last(input: &[u8], needles: &[u8]) -> Option<usize> {
  input
    .iter()
    .enumerate()
    .rev()
    .find(|&(_, &b)| needles.contains(&b))
    .map(|(i, _)| i)
}

fn scalar_skip_until(input: &[u8], needles: &[u8]) -> Option<usize> {
  input.iter().position(|b| needles.contains(b))
}

fn scalar_skip_while(input: &[u8], needles: &[u8]) -> usize {
  input
    .iter()
    .position(|b| !needles.contains(b))
    .unwrap_or(input.len())
}

// ── Slice needle: count = 2 ──────────────────────────────────────────────────
// Fills the `[u8]::{tail_find, prefix_len}` `[a, b]` arms and the matching
// crate-internal `eq_any_mask_*` (`needles::arch`) arms across every SIMD tier.

#[test]
fn slice_n2_skip_until_long() {
  let n: &[u8] = b"XY";
  for &len in LONG_LENS {
    let mut input = vec![b'a'; len];
    input[len - 1] = b'Y';
    assert_eq!(
      skip::skip_until(input.as_slice(), n),
      Some(len - 1),
      "len={len}"
    );
    let miss = vec![b'a'; len];
    assert_eq!(skip::skip_until(miss.as_slice(), n), None, "len={len}");
  }
}

#[test]
fn slice_n2_skip_while_long() {
  let n: &[u8] = b"AB";
  for &len in LONG_LENS {
    let pattern: Vec<u8> = (0..len)
      .map(|i| if i % 2 == 0 { b'A' } else { b'B' })
      .collect();
    assert_eq!(
      skip::skip_while(pattern.as_slice(), n),
      len,
      "len={len}, all-match"
    );
    let mut miss = pattern.clone();
    miss[len - 1] = b'z';
    assert_eq!(
      skip::skip_while(miss.as_slice(), n),
      len - 1,
      "len={len}, miss tail"
    );
  }
}

#[test]
fn slice_n2_count_and_find_last_long() {
  let n: &[u8] = b"ae";
  for &len in LONG_LENS {
    let input: Vec<u8> = (0..len)
      .map(|i| match i % 5 {
        0 => b'a',
        1 => b'e',
        _ => b'z',
      })
      .collect();
    assert_eq!(
      skip::count_matches(input.as_slice(), n),
      scalar_count(&input, n),
      "len={len}"
    );
    assert_eq!(
      skip::find_last(input.as_slice(), n),
      scalar_find_last(&input, n),
      "len={len}"
    );
  }
}

// ── Slice needle: counts 1, 3, 6, 7, 8 at lengths past the probe chunk ──────
// The existing `slice_n{1,3,6,7,8}_skip_until` tests cap at len=64, which on
// the AVX-512 path is fully consumed by the 64-byte probe (`tail_find`),
// never invoking `eq_any_mask_avx512`. These tests add lengths past the
// probe so each per-arity dispatch arm in the crate-internal
// `eq_any_mask_{sse2,avx2,avx512}` (`needles::arch`) actually runs.
//
// Inputs are built with the hit at `len-1` so `tail_find` on the first chunk
// returns `None`, forcing the SIMD main loop to load and mask later chunks.

fn slice_post_probe<F>(n: &[u8], hit: u8, f: F)
where
  F: Fn(&[u8], &[u8], usize),
{
  for &len in LONG_LENS {
    if len < 65 {
      // Need at least one byte past the AVX-512 probe (CHUNK=64) so the
      // SIMD main loop is entered. SSE/AVX2 are already exercised by the
      // existing topical slice tests at len ∈ {16, 32, 64}.
      continue;
    }
    let mut input = vec![b'A'; len];
    input[len - 1] = hit;
    f(input.as_slice(), n, len);
  }
}

#[test]
fn slice_n1_post_probe() {
  slice_post_probe(b"X", b'X', |input, n, len| {
    assert_eq!(skip::skip_until(input, n), Some(len - 1), "len={len}");
  });
}

#[test]
fn slice_n3_post_probe() {
  slice_post_probe(b"XYZ", b'Z', |input, n, len| {
    assert_eq!(skip::skip_until(input, n), Some(len - 1), "len={len}");
  });
}

#[test]
fn slice_n6_post_probe() {
  slice_post_probe(b"123456", b'6', |input, n, len| {
    assert_eq!(skip::skip_until(input, n), Some(len - 1), "len={len}");
  });
}

#[test]
fn slice_n7_post_probe() {
  slice_post_probe(b"1234567", b'7', |input, n, len| {
    assert_eq!(skip::skip_until(input, n), Some(len - 1), "len={len}");
  });
}

#[test]
fn slice_n8_post_probe() {
  slice_post_probe(b"12345678", b'8', |input, n, len| {
    assert_eq!(skip::skip_until(input, n), Some(len - 1), "len={len}");
  });
}

// Same family, but for skip_while → exercises the crate-internal
// `eq_any_mask_*` arms (`needles::arch`) via the all-match SIMD scan path.

fn slice_skip_while_post_probe(n: &[u8]) {
  for &len in LONG_LENS {
    if len < 65 {
      continue;
    }
    let pattern: Vec<u8> = (0..len).map(|i| n[i % n.len()]).collect();
    assert_eq!(
      skip::skip_while(pattern.as_slice(), n),
      len,
      "len={len}, all-match"
    );
    let mut miss = pattern.clone();
    miss[len - 1] = b'!';
    assert_eq!(
      skip::skip_while(miss.as_slice(), n),
      len - 1,
      "len={len}, miss tail"
    );
  }
}

#[test]
fn slice_skip_while_n3_post_probe() {
  slice_skip_while_post_probe(b"abc");
}

#[test]
fn slice_skip_while_n6_post_probe() {
  slice_skip_while_post_probe(b"abcdef");
}

#[test]
fn slice_skip_while_n7_post_probe() {
  slice_skip_while_post_probe(b"abcdefg");
}

#[test]
fn slice_skip_while_n8_post_probe() {
  slice_skip_while_post_probe(b"abcdefgh");
}

// ── Slice needle: count = 5 ──────────────────────────────────────────────────
// Fills the `[u8]::{tail_find, prefix_len}` `[a, b, c, d, e]` arms and the
// matching crate-internal `eq_any_mask_*` (`needles::arch`) arms, and indirectly
// `prefix_len5` / `tail_find5` (the only fixed-N scalar helpers in the 1..=8
// family that no other slice test reaches).

#[test]
fn slice_n5_skip_until_long() {
  let n: &[u8] = b"12345";
  for &len in LONG_LENS {
    let mut input = vec![b'a'; len];
    input[len - 1] = b'5';
    assert_eq!(
      skip::skip_until(input.as_slice(), n),
      Some(len - 1),
      "len={len}"
    );
    let miss = vec![b'a'; len];
    assert_eq!(skip::skip_until(miss.as_slice(), n), None, "len={len}");
  }
}

#[test]
fn slice_n5_skip_while_long() {
  let n: &[u8] = b"aeiou";
  for &len in LONG_LENS {
    let pattern: Vec<u8> = (0..len).map(|i| n[i % 5]).collect();
    assert_eq!(
      skip::skip_while(pattern.as_slice(), n),
      len,
      "len={len}, all-match"
    );
    for &miss_pos in &[0usize, len / 2, len - 1] {
      let mut miss = pattern.clone();
      miss[miss_pos] = b'Z';
      assert_eq!(
        skip::skip_while(miss.as_slice(), n),
        miss_pos,
        "len={len}, miss_pos={miss_pos}"
      );
    }
  }
}

#[test]
fn slice_n5_count_and_find_last_long() {
  let n: &[u8] = b"aeiou";
  for &len in LONG_LENS {
    let input: Vec<u8> = (0..len)
      .map(|i| match i % 7 {
        0 => b'a',
        1 => b'e',
        2 => b'i',
        3 => b'o',
        4 => b'u',
        _ => b'z',
      })
      .collect();
    assert_eq!(
      skip::count_matches(input.as_slice(), n),
      scalar_count(&input, n),
      "len={len}"
    );
    assert_eq!(
      skip::find_last(input.as_slice(), n),
      scalar_find_last(&input, n),
      "len={len}"
    );
  }
}

// ── Fixed arrays [u8; 2] and [u8; 5] at SIMD-loop lengths ────────────────────
// Fills the `eq_any_mask_const_{sse2,avx2,avx512}` N=2 and N=5 arms
// (existing tests reach N ∈ {1, 3, 4, 6, 7, 8, 9} for fixed arrays).

#[test]
fn fixed_array_n2_long() {
  let n = *b"XY";
  for &len in LONG_LENS {
    let mut input = vec![b'a'; len];
    input[len - 1] = b'Y';
    assert_eq!(skip::skip_until(&input, n), Some(len - 1), "len={len}");
    let miss = vec![b'a'; len];
    assert_eq!(skip::skip_until(&miss, n), None, "len={len}");
    let pattern: Vec<u8> = (0..len)
      .map(|i| if i % 2 == 0 { b'X' } else { b'Y' })
      .collect();
    assert_eq!(skip::skip_while(&pattern, n), len, "len={len}, all-match");
    assert_eq!(skip::count_matches(&pattern, n), len, "len={len}, count");
    assert_eq!(
      skip::find_last(&pattern, n),
      Some(len - 1),
      "len={len}, find_last"
    );
  }
}

#[test]
fn fixed_array_n5_long() {
  let n = *b"12345";
  for &len in LONG_LENS {
    let mut input = vec![b'a'; len];
    input[len - 1] = b'5';
    assert_eq!(skip::skip_until(&input, n), Some(len - 1), "len={len}");
    let miss = vec![b'a'; len];
    assert_eq!(skip::skip_until(&miss, n), None, "len={len}");
    let pattern: Vec<u8> = (0..len).map(|i| n[i % 5]).collect();
    assert_eq!(skip::skip_while(&pattern, n), len, "len={len}, all-match");
    assert_eq!(skip::count_matches(&pattern, n), len, "len={len}, count");
    assert_eq!(
      skip::find_last(&pattern, n),
      Some(len - 1),
      "len={len}, find_last"
    );
  }
}

// ── Built-in ASCII classes at AVX-512-unrolled-loop lengths ──────────────────
// The existing `tests/skip_ascii_classes.rs` boundary helper caps at len=96,
// which only just enters the AVX2 unrolled loop and never enters the AVX-512
// unrolled loop (needs len ≥ 192). These tests close that gap with miss
// positions inside each chunk of the unrolled loop on every tier.

fn assert_class_long<F>(scan: F, fill: u8, miss: u8, name: &str)
where
  F: Fn(&[u8]) -> usize,
{
  for &len in LONG_LENS {
    if len < 96 {
      continue;
    }
    // All-match.
    let input = vec![fill; len];
    assert_eq!(scan(&input), len, "{name}: len={len}, all-match");
    // Miss at every position spanning the AVX-512 unrolled loop region
    // (probe + first-unrolled-chunk + second-unrolled-chunk + tail).
    // Sampling positions instead of exhaustive keeps the test fast.
    for &miss_pos in &[
      0usize,
      15,
      31,
      63,  // boundary of AVX-512 probe chunk
      64,  // first byte after probe
      95,  // first byte of AVX2 unrolled second chunk
      127, // last byte of AVX-512 first unrolled chunk
      128, // first byte of AVX-512 second unrolled chunk
      191, // last byte of AVX-512 unrolled iteration
      len / 2,
      len - 65,
      len - 33,
      len - 1,
    ] {
      if miss_pos >= len {
        continue;
      }
      let mut input = vec![fill; len];
      input[miss_pos] = miss;
      assert_eq!(
        scan(&input),
        miss_pos,
        "{name}: len={len}, miss_pos={miss_pos}"
      );
    }
  }
}

#[test]
fn ascii_classes_long_inputs() {
  assert_class_long(skip::skip_binary, b'1', b'2', "skip_binary");
  assert_class_long(skip::skip_octal_digits, b'7', b'8', "skip_octal_digits");
  assert_class_long(skip::skip_digits, b'9', b'a', "skip_digits");
  assert_class_long(skip::skip_hex_digits, b'F', b'g', "skip_hex_digits");
  assert_class_long(skip::skip_whitespace, b' ', b'a', "skip_whitespace");
  assert_class_long(skip::skip_alpha, b'a', b'1', "skip_alpha");
  assert_class_long(skip::skip_alphanumeric, b'A', b'!', "skip_alphanumeric");
  assert_class_long(skip::skip_ident_start, b'_', b'1', "skip_ident_start");
  assert_class_long(skip::skip_ident, b'_', b'!', "skip_ident");
  assert_class_long(skip::skip_lower, b'a', b'A', "skip_lower");
  assert_class_long(skip::skip_upper, b'Z', b'z', "skip_upper");
  assert_class_long(skip::skip_ascii, b'A', 0x80, "skip_ascii");
  assert_class_long(skip::skip_non_ascii, 0x80, b'A', "skip_non_ascii");
  assert_class_long(skip::skip_ascii_graphic, b'a', b' ', "skip_ascii_graphic");
  assert_class_long(skip::skip_ascii_control, 0x01, b' ', "skip_ascii_control");
}

// ── Generic skip_until / skip_while at AVX-512-unrolled lengths ──────────────
// Same gap as above but for the needle-driven generic SIMD functions
// (sse2::{skip_until,skip_while,count_matches,find_last} and the AVX2 /
// AVX-512 analogues). Exercises miss positions specifically inside each
// unrolled-loop chunk so both `b0 != …` and `b1 != …` branches fire.

#[test]
fn skip_until_unrolled_loop_branches() {
  // 4-needle (covers the [a,b,c,d] arms broadly); 2 and 5 are covered above.
  let n_arr = *b"!@#$";
  let n_slice: &[u8] = b"!@#$";
  for &len in LONG_LENS {
    if len < 96 {
      continue;
    }
    for &hit_pos in &[64usize, 95, 127, 128, 191, len - 65, len - 32, len - 1] {
      if hit_pos >= len {
        continue;
      }
      let mut input = vec![b'a'; len];
      input[hit_pos] = b'#';
      assert_eq!(
        skip::skip_until(&input, n_arr),
        Some(hit_pos),
        "arr: len={len}, hit_pos={hit_pos}"
      );
      assert_eq!(
        skip::skip_until(input.as_slice(), n_slice),
        Some(hit_pos),
        "slice: len={len}, hit_pos={hit_pos}"
      );
    }
  }
}

#[test]
fn skip_while_unrolled_loop_branches() {
  let n_arr = *b" \t\r\n,";
  let n_slice: &[u8] = b" \t\r\n,";
  for &len in LONG_LENS {
    if len < 96 {
      continue;
    }
    for &miss_pos in &[64usize, 95, 127, 128, 191, len - 65, len - 32, len - 1] {
      if miss_pos >= len {
        continue;
      }
      let mut input = vec![b' '; len];
      input[miss_pos] = b'a';
      assert_eq!(
        skip::skip_while(&input, n_arr),
        miss_pos,
        "arr: len={len}, miss_pos={miss_pos}"
      );
      assert_eq!(
        skip::skip_while(input.as_slice(), n_slice),
        miss_pos,
        "slice: len={len}, miss_pos={miss_pos}"
      );
    }
  }
}

#[test]
fn count_and_find_last_unrolled_loop_long() {
  let n_arr = *b"aeiou";
  let n_slice: &[u8] = b"aeiou";
  for &len in LONG_LENS {
    if len < 96 {
      continue;
    }
    let input: Vec<u8> = (0..len)
      .map(|i| match i % 7 {
        0 => b'a',
        1 => b'e',
        2 => b'i',
        3 => b'o',
        4 => b'u',
        _ => b'z',
      })
      .collect();
    assert_eq!(
      skip::count_matches(&input, n_arr),
      scalar_count(&input, n_slice),
      "arr count len={len}"
    );
    assert_eq!(
      skip::count_matches(input.as_slice(), n_slice),
      scalar_count(&input, n_slice),
      "slice count len={len}"
    );
    assert_eq!(
      skip::find_last(&input, n_arr),
      scalar_find_last(&input, n_slice),
      "arr find_last len={len}"
    );
    assert_eq!(
      skip::find_last(input.as_slice(), n_slice),
      scalar_find_last(&input, n_slice),
      "slice find_last len={len}"
    );
  }
}

// ── Empty needle slice at SIMD lengths ───────────────────────────────────────
// Exercises the `[] => …` arm in each crate-internal `eq_any_mask_*` (`needles::arch`).
// `skip_until` and `skip_while` short-circuit on `needle_count() == 0`
// before reaching the SIMD layer, so we go through `count_matches` and
// `find_last` (which don't have that early-return) to actually instantiate
// the empty arm.

#[test]
fn empty_slice_count_and_find_last_long() {
  let empty: &[u8] = &[];
  for &len in LONG_LENS {
    let input: Vec<u8> = (0..len).map(|i| (i as u8).wrapping_add(1)).collect();
    assert_eq!(skip::count_matches(input.as_slice(), empty), 0, "len={len}");
    assert_eq!(skip::find_last(input.as_slice(), empty), None, "len={len}");
  }
}

// ── Dynamic (>8 needles) slice at SIMD lengths ───────────────────────────────
// Exercises the `_ => eq_any_mask_dynamic_*` fallback arm in each crate-internal
// `eq_any_mask_*` (`needles::arch`).

#[test]
fn dynamic_slice_long_inputs() {
  let n: &[u8] = b"0123456789abcdef"; // 16 needles → dynamic arm
  for &len in LONG_LENS {
    let input: Vec<u8> = (0..len).map(|i| n[i % n.len()]).collect();
    assert_eq!(skip::skip_while(input.as_slice(), n), len, "len={len}");
    assert_eq!(
      skip::count_matches(input.as_slice(), n),
      scalar_count(&input, n),
      "len={len}"
    );
    assert_eq!(
      skip::find_last(input.as_slice(), n),
      scalar_find_last(&input, n),
      "len={len}"
    );

    let mut input = vec![b'!'; len];
    input[len - 1] = b'f';
    assert_eq!(
      skip::skip_until(input.as_slice(), n),
      Some(len - 1),
      "len={len}"
    );
    assert_eq!(
      skip::skip_until(input.as_slice(), n),
      scalar_skip_until(&input, n),
      "len={len}"
    );
    let pattern: Vec<u8> = (0..len).map(|i| n[i % n.len()]).collect();
    assert_eq!(
      skip::skip_while(pattern.as_slice(), n),
      scalar_skip_while(&pattern, n),
      "len={len}"
    );
  }
}

// ── &T delegation at long lengths ────────────────────────────────────────────
// Exercises the blanket `Needles for &T` impl across every SIMD tier — the
// delegation forwards `needle_count`, `tail_find`, `prefix_len`, and the
// needle set (`bytes`, `non_ascii`) the SIMD kernels read to `(**self)`.
// Existing `ref_delegation_*` tests only reach the scalar/short paths.

#[test]
fn ref_delegation_long() {
  let n: &[u8] = b"abcde";
  let rn: &&[u8] = &n;
  for &len in LONG_LENS {
    let input: Vec<u8> = (0..len).map(|i| n[i % n.len()]).collect();
    assert_eq!(skip::skip_while(input.as_slice(), rn), len, "len={len}");
    assert_eq!(skip::count_matches(input.as_slice(), rn), len, "len={len}");
    assert_eq!(
      skip::find_last(input.as_slice(), rn),
      Some(len - 1),
      "len={len}"
    );
    let mut needle_input = vec![b'!'; len];
    needle_input[len - 1] = b'a';
    assert_eq!(
      skip::skip_until(needle_input.as_slice(), rn),
      Some(len - 1),
      "len={len}"
    );
  }
}

// ── is_empty default-method body on Needles trait ────────────────────────────
// `Needles::is_empty` is a default trait method that delegates to
// `needle_count()`. None of the topical tests call it directly, so the
// default body itself shows as uncovered.

#[test]
fn is_empty_default_method() {
  fn check<N: Needles>(n: N, want_empty: bool) {
    assert_eq!(n.is_empty(), want_empty);
  }

  check(b'X', false);
  check(*b"ab", false);
  check::<[u8; 0]>([], true);
  let empty_slice: &[u8] = &[];
  check(empty_slice, true);
  let nonempty_slice: &[u8] = b"hello";
  check(nonempty_slice, false);
}

// ── Full `&dyn Needles` matrix across all functions and all tiers ────────────

#[test]
fn dyn_needles_full_api_and_tiers() {
  let all_tiers = tiers();
  let lens: &[usize] = if cfg!(miri) {
    &[0, 1, 15, 16, 33, 65, 129]
  } else {
    &[0, 1, 15, 16, 17, 32, 64, 65, 129, 257]
  };

  let empty_arr: [u8; 0] = [];
  let empty_slice: &[u8] = &[];
  let one = b'x';
  let arr2 = *b"xy";
  let arr5 = *b"12345";
  let arr8 = *b"abcdefgh";
  let arr9 = *b"abcdefghi";
  let slice16: &[u8] = b"0123456789abcdef";

  let sets: [(&str, &dyn Needles, &[u8]); 8] = [
    ("empty_arr", &empty_arr, &empty_arr),
    ("empty_slice", &empty_slice, empty_slice),
    ("u8", &one, std::slice::from_ref(&one)),
    ("arr2", &arr2, &arr2),
    ("arr5", &arr5, &arr5),
    ("arr8", &arr8, &arr8),
    ("arr9", &arr9, &arr9),
    ("slice16", &slice16, slice16),
  ];

  for (name, dyn_n, set) in sets {
    assert_eq!(dyn_n.needle_count(), set.len(), "{name}: needle_count");
    assert_eq!(dyn_n.is_empty(), set.is_empty(), "{name}: is_empty");

    for &len in lens {
      let mut cases: Vec<Vec<u8>> = vec![vec![b'.'; len]];
      if len > 0 {
        let mut non_ascii = vec![b'.'; len];
        non_ascii[len / 2] = 0xE9;
        cases.push(non_ascii);
      }
      if !set.is_empty() && len > 0 {
        let mut hit_last = vec![b'.'; len];
        hit_last[len - 1] = set[len % set.len()];
        cases.push(hit_last);

        let mut hit_and_non_ascii = vec![b'.'; len];
        hit_and_non_ascii[len - 1] = set[0];
        hit_and_non_ascii[len / 2] = 0x80;
        cases.push(hit_and_non_ascii);

        let mut run: Vec<u8> = (0..len).map(|i| set[i % set.len()]).collect();
        run[len - 1] = b'.';
        cases.push(run);
      }

      for raw in &cases {
        let buf = end_aligned(raw, 0);
        let want_until = scalar_skip_until(&buf, set);
        let want_or_na = buf.iter().position(|b| set.contains(b) || !b.is_ascii());
        let want_while = scalar_skip_while(&buf, set);
        let want_count = scalar_count(&buf, set);
        let want_last = scalar_find_last(&buf, set);
        let want_contains = want_until.is_some();

        assert_eq!(
          memspan::skip_until(&buf, dyn_n),
          want_until,
          "{name} len={len}"
        );
        assert_eq!(
          memspan::skip_until_or_non_ascii(&buf, dyn_n),
          want_or_na,
          "{name} or_na len={len}"
        );
        assert_eq!(
          memspan::skip_while(&buf, dyn_n),
          want_while,
          "{name} len={len}"
        );
        assert_eq!(
          memspan::count_matches(&buf, dyn_n),
          want_count,
          "{name} len={len}"
        );
        assert_eq!(
          memspan::find_last(&buf, dyn_n),
          want_last,
          "{name} len={len}"
        );
        assert_eq!(
          memspan::contains_any(&buf, dyn_n),
          want_contains,
          "{name} len={len}"
        );

        for &tier in &all_tiers {
          assert_eq!(memspan::skip_until_with(tier, &buf, dyn_n), want_until);
          assert_eq!(
            memspan::skip_until_or_non_ascii_with(tier, &buf, dyn_n),
            want_or_na
          );
          assert_eq!(memspan::skip_while_with(tier, &buf, dyn_n), want_while);
          assert_eq!(memspan::count_matches_with(tier, &buf, dyn_n), want_count);
          assert_eq!(memspan::find_last_with(tier, &buf, dyn_n), want_last);
          assert_eq!(memspan::contains_any_with(tier, &buf, dyn_n), want_contains);
        }
      }
    }
  }
}

// ── Direct `Needles::{tail_find, prefix_len}` & SWAR `holds()` (>8 needles) ─

#[test]
fn needles_direct_trait_methods_and_swar_holds() {
  fn verify_needles<N: Needles>(needles: N, set: &[u8], label: &str) {
    assert_eq!(needles.needle_count(), set.len(), "{label}: count");
    assert_eq!(needles.is_empty(), set.is_empty(), "{label}: is_empty");

    // Check every byte value in `tail_find` and `prefix_len`, catching SWAR
    // borrow bugs around `0x00`, `0x01`, `0x7F`, `0x80`, `0xFF` in `holds()`.
    for byte in 0u8..=255 {
      let input = [byte];
      let has = set.contains(&byte);
      assert_eq!(
        needles.tail_find(&input),
        has.then_some(0),
        "{label}: tail_find({byte:#04x})"
      );
      assert_eq!(
        needles.prefix_len(&input),
        usize::from(has),
        "{label}: prefix_len({byte:#04x})"
      );
    }

    if let Some(&first) = set.first() {
      let mut hay = [0x5Au8; 25];
      if set.contains(&0x5A) {
        hay.fill(0xA5);
      }
      hay[19] = first;
      assert_eq!(needles.tail_find(&hay), Some(19), "{label}: tail_find mid");

      let mut run: [u8; 25] = std::array::from_fn(|i| set[i % set.len()]);
      assert_eq!(needles.prefix_len(&run), 25, "{label}: prefix_len full");
      run[17] = if set.contains(&0x5A) { 0xA5 } else { 0x5A };
      assert_eq!(needles.prefix_len(&run), 17, "{label}: prefix_len stop");
    } else {
      assert_eq!(needles.tail_find(b"abcdef"), None, "{label}: empty find");
      assert_eq!(needles.prefix_len(b"abcdef"), 0, "{label}: empty prefix");
    }
  }

  verify_needles(0x00u8, &[0x00], "u8 0x00");
  verify_needles(0xFFu8, &[0xFF], "u8 0xFF");
  verify_needles([0u8; 0], &[], "[u8; 0]");
  verify_needles(*b"a", b"a", "[u8; 1]");
  verify_needles(*b"ab", b"ab", "[u8; 2]");
  verify_needles(*b"abcde", b"abcde", "[u8; 5]");
  verify_needles(*b"abcdefgh", b"abcdefgh", "[u8; 8]");
  let arr9 = [0x00, 0x01, 0x02, 0x7E, 0x7F, 0x80, 0x81, 0xFE, 0xFF];
  verify_needles(arr9, &arr9, "[u8; 9] borrow-edge");
  let arr10 = [0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x80, 0xFF];
  verify_needles(arr10, &arr10, "[u8; 10]");

  // Slices of every length 0..=17 exercise every match arm + SWAR 8-byte words
  // and remainder tail in `holds()` (len 9..=17).
  let full: [u8; 17] = [
    0x00, 0x01, 0x02, 0x07, 0x08, 0x10, 0x7F, 0x80, 0x81, 0x90, 0xA0, 0xB0, 0xC0, 0xD0, 0xE0, 0xFE,
    0xFF,
  ];
  for n in 0..=full.len() {
    let slice = &full[..n];
    verify_needles(slice, slice, &format!("&[u8] len={n}"));
    let dyn_ref: &dyn Needles = &slice;
    verify_needles(dyn_ref, slice, &format!("&dyn Needles len={n}"));
  }
}

// ── `skip_ascii` `len > 256` SWAR head & `OrNonAscii` 64-byte scalar window ─

#[test]
fn skip_ascii_swar_head_and_scalar_or_non_ascii_window_seams() {
  let all_tiers = tiers();

  // `skip_ascii` and `skip_ascii_with` around the `len > 256` 16-byte SWAR early exit.
  for len in [255usize, 256, 257, 300] {
    let mut raw = vec![b'a'; len];
    let buf = end_aligned(&raw, 0);
    assert_eq!(memspan::skip_ascii(&buf), len);
    for &tier in &all_tiers {
      assert_eq!(memspan::skip_ascii_with(tier, &buf), len);
    }

    for at in (0..16).chain([16, 17, len - 1]) {
      raw[at] = if at % 2 == 0 { 0x80 } else { 0xFF };
      let buf = end_aligned(&raw, 0);
      assert_eq!(memspan::skip_ascii(&buf), at);
      for &tier in &all_tiers {
        assert_eq!(
          memspan::skip_ascii_with(tier, &buf),
          at,
          "skip_ascii_with len={len} at={at} tier={tier:?}"
        );
      }
      raw[at] = b'a';
    }

    // Two non-ASCII bytes in `0..16` confirm lowest-index selection.
    for (first, second) in [(0usize, 1), (0, 15), (4, 11), (7, 8), (14, 15)] {
      raw[first] = 0x80;
      raw[second] = 0xFF;
      let buf = end_aligned(&raw, 0);
      assert_eq!(memspan::skip_ascii(&buf), first);
      for &tier in &all_tiers {
        assert_eq!(memspan::skip_ascii_with(tier, &buf), first);
      }
      raw[first] = b'a';
      raw[second] = b'a';
    }
  }

  // `OrNonAscii::tail_find` 64-byte window boundaries (`OR_NON_ASCII_WINDOW = 64`)
  // reached directly on `Tier::scalar()` (and checked against all tiers) for
  // > 3 needles (`[u8; 4]`, `[u8; 9]`, and 10-byte `&[u8]`).
  let arr4 = *b"\"\\\r\n";
  let arr9 = *b"\"\\\r\n{}[]!";
  let slice10: &[u8] = b"\"\\\r\n{}[]!@";

  for len in [63usize, 64, 65, 127, 128, 129, 193] {
    let mut raw = vec![b'a'; len];
    let buf = end_aligned(&raw, 0);
    for &tier in &all_tiers {
      assert_eq!(
        memspan::skip_until_or_non_ascii_with(tier, &buf, arr4),
        None
      );
      assert_eq!(
        memspan::skip_until_or_non_ascii_with(tier, &buf, arr9),
        None
      );
      assert_eq!(
        memspan::skip_until_or_non_ascii_with(tier, &buf, slice10),
        None
      );
    }

    // Pairwise needle vs non-ASCII placements straddling 64 and 128 boundaries.
    let pairs: &[(usize, usize)] = &[
      (0, 63),
      (62, 63),
      (63, 64),
      (64, 65),
      (63, 127),
      (126, 127),
      (127, 128),
      (128, 129),
      (127, 192),
    ];
    for &(p1, p2) in pairs {
      if p2 >= len {
        continue;
      }
      for (b1, b2) in [(b'"', 0xE9), (0xE9, b'"'), (b'a', 0x80), (b'a', b'\\')] {
        raw[p1] = b1;
        raw[p2] = b2;
        let buf = end_aligned(&raw, 0);
        let want4 = buf.iter().position(|b| arr4.contains(b) || !b.is_ascii());
        let want9 = buf.iter().position(|b| arr9.contains(b) || !b.is_ascii());
        let want10 = buf
          .iter()
          .position(|b| slice10.contains(b) || !b.is_ascii());
        for &tier in &all_tiers {
          assert_eq!(
            memspan::skip_until_or_non_ascii_with(tier, &buf, arr4),
            want4,
            "or_na arr4 len={len} ({p1},{p2}) tier={tier:?}"
          );
          assert_eq!(
            memspan::skip_until_or_non_ascii_with(tier, &buf, arr9),
            want9,
            "or_na arr9 len={len} ({p1},{p2}) tier={tier:?}"
          );
          assert_eq!(
            memspan::skip_until_or_non_ascii_with(tier, &buf, slice10),
            want10,
            "or_na slice10 len={len} ({p1},{p2}) tier={tier:?}"
          );
        }
        raw[p1] = b'a';
        raw[p2] = b'a';
      }
    }
  }
}

// ── `Tier` public contracts & concurrent `Tier::current()` reads under TSan ─

#[test]
fn tier_public_contracts_and_concurrent_current_reads() {
  assert_eq!(Tier::scalar().kind(), TierKind::Scalar);
  for k in KINDS {
    assert_eq!(Tier::scalar().at_most(k), Tier::scalar());
  }

  for tier in tiers() {
    assert_eq!(tier.at_most(TierKind::Scalar), Tier::scalar());
    assert_eq!(tier.at_most(tier.kind()), tier);
    for k in KINDS {
      let lowered = tier.at_most(k);
      // Lowering never raises above `tier`: lowering back to `tier.kind()` is a no-op.
      assert_eq!(lowered.at_most(tier.kind()), lowered);
    }

    // Cross-architecture ceilings leave the tier unchanged.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
      assert_eq!(tier.at_most(TierKind::Neon), tier);
      assert_eq!(tier.at_most(TierKind::Simd128), tier);
    }
    #[cfg(target_arch = "aarch64")]
    {
      assert_eq!(tier.at_most(TierKind::Sse2), tier);
      assert_eq!(tier.at_most(TierKind::Avx2), tier);
      assert_eq!(tier.at_most(TierKind::Avx512), tier);
      assert_eq!(tier.at_most(TierKind::Simd128), tier);
    }
    #[cfg(target_arch = "wasm32")]
    {
      assert_eq!(tier.at_most(TierKind::Sse2), tier);
      assert_eq!(tier.at_most(TierKind::Avx2), tier);
      assert_eq!(tier.at_most(TierKind::Avx512), tier);
      assert_eq!(tier.at_most(TierKind::Neon), tier);
    }
  }

  #[cfg(feature = "std")]
  {
    assert_eq!(Tier::current(), Tier::detect());
    assert_eq!(
      Tier::detect().at_most(Tier::baseline().kind()),
      Tier::baseline()
    );
  }

  #[cfg(not(target_family = "wasm"))]
  {
    use memspan::{Scanner, WithTier};

    struct ConcurrentScan<'a>(&'a [u8]);
    impl WithTier for ConcurrentScan<'_> {
      type Output = Option<usize>;
      #[inline(always)]
      fn call<S: Scanner>(self, scan: S) -> Option<usize> {
        scan.skip_until(self.0, b':')
      }
    }

    let payload = end_aligned(&[b'a'; 192], 0);
    std::thread::scope(|scope| {
      // Join every scoped thread explicitly; dropping handles detaches musl threads,
      // whose self-unmapping stack teardown crashes Intel SDE.
      let handles: Vec<_> = (0..4)
        .map(|_| {
          let data = &payload;
          scope.spawn(move || {
            for _ in 0..16 {
              let cur = Tier::current();
              #[cfg(feature = "std")]
              assert_eq!(cur, Tier::detect());
              assert_eq!(memspan::skip_until(data, b':'), None);
              assert_eq!(memspan::ascii_str(data).map(str::len), Some(192));
              assert_eq!(memspan::dispatch(ConcurrentScan(data)), None);
              assert_eq!(cur.dispatch(ConcurrentScan(data)), None);
            }
          })
        })
        .collect();
      for handle in handles {
        handle.join().unwrap();
      }
    });
  }
}

// ── `Class` public API, 128-bit bitmap boundary ranges, Debug & Eq ──────────

#[test]
fn class_public_api_boundaries_debug_and_equality() {
  let low_half = Class::new(b"", &[(0x00, 0x7F)]).unwrap();
  let high_half = Class::new(b"", &[(0x80, 0xFF)]).unwrap();
  let both_halves = Class::new(b"", &[(0x00, 0x7F), (0x80, 0xFF)]).unwrap();
  let full = Class::new(b"", &[(0x00, 0xFF)]).unwrap();
  let cross_lo = Class::new(b"", &[(0x00, 0x80)]).unwrap();
  let cross_hi = Class::new(b"", &[(0x7F, 0xFF)]).unwrap();
  let cross_mid = Class::new(b"", &[(0x7E, 0x81)]).unwrap();

  assert_eq!(low_half.bytes(), b"");
  assert_eq!(low_half.ranges(), &[(0x00, 0x7F)]);
  assert_eq!(high_half.bytes(), b"");
  assert_eq!(high_half.ranges(), &[(0x80, 0xFF)]);

  for byte in 0u8..=255 {
    assert_eq!(low_half.contains(byte), byte <= 0x7F);
    assert_eq!(high_half.contains(byte), byte >= 0x80);
    assert!(full.contains(byte));
    assert_eq!(cross_lo.contains(byte), byte <= 0x80);
    assert_eq!(cross_hi.contains(byte), byte >= 0x7F);
    assert_eq!(cross_mid.contains(byte), (0x7E..=0x81).contains(&byte));
  }

  // Semantic equality across different spellings.
  assert_eq!(both_halves, full);
  assert_ne!(low_half, high_half);
  assert_ne!(low_half, full);
  assert_eq!(
    Class::new(b"abc", &[]).unwrap(),
    Class::new(b"", &[(b'a', b'c')]).unwrap()
  );
  assert_eq!(
    Class::new(b"a", &[(b'a', b'c')]).unwrap(),
    Class::new(b"c", &[(b'a', b'b')]).unwrap()
  );
  assert_eq!(
    Class::new(b"\x00\x7f\x80\xff", &[]).unwrap(),
    Class::new(
      b"",
      &[(0x00, 0x00), (0x7F, 0x7F), (0x80, 0x80), (0xFF, 0xFF)]
    )
    .unwrap()
  );

  // Reversed boundary ranges must be rejected.
  const BAD: &[&[(u8, u8)]] = &[
    &[(0x80, 0x7F)],
    &[(1, 0)],
    &[(255, 254)],
    &[(127, 0)],
    &[(255, 128)],
    &[(0, 10), (0x80, 0x7F)],
  ];
  for &bad in BAD {
    assert!(Class::new(b"", bad).is_none(), "expected None for {bad:?}");
  }

  // `Debug` output names `Class`, `bytes`, and `ranges`.
  let sample = Class::new(b":;", &[(b'a', b'z')]).unwrap();
  let dbg = format!("{sample:?}");
  assert!(dbg.contains("Class"), "{dbg}");
  assert!(dbg.contains("bytes"), "{dbg}");
  assert!(dbg.contains("ranges"), "{dbg}");
}
