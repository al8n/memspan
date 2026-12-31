//! Exhaustive offset, boundary, overlap, alignment, SWAR borrow-trap,
//! randomized property, and tier-probe tests for adjacent 2-byte pair search
//! (`skip_until_pair`, `skip_until_pair_with`, and `Scanner::skip_until_pair`).

mod common;

use std::sync::{Mutex, MutexGuard, PoisonError};

use common::end_aligned;
use memspan::{Scanner, Tier, TierKind, WithTier};

const KINDS: [TierKind; 6] = [
  TierKind::Scalar,
  TierKind::Sse2,
  TierKind::Avx2,
  TierKind::Avx512,
  TierKind::Neon,
  TierKind::Simd128,
];

/// Serializes tests in this binary so `#[cfg(memspan_tier_probe)]` checks
/// never observe hits from another test thread.
static LOCK: Mutex<()> = Mutex::new(());

fn lock() -> MutexGuard<'static, ()> {
  LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn oracle(input: &[u8], first: u8, second: u8) -> Option<usize> {
  input
    .windows(2)
    .position(|w| w[0] == first && w[1] == second)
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
    for tier in core::iter::once(root).chain(KINDS.map(|k| root.at_most(k))) {
      if !out.contains(&tier) {
        out.push(tier);
      }
    }
  }
  out
}

struct DispatchPair<'a> {
  input: &'a [u8],
  first: u8,
  second: u8,
}

impl WithTier for DispatchPair<'_> {
  type Output = Option<usize>;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> Option<usize> {
    scan.skip_until_pair(self.input, self.first, self.second)
  }
}

fn assert_all_entry_points(input: &[u8], first: u8, second: u8, all_tiers: &[Tier], ctx: &str) {
  let want = oracle(input, first, second);
  assert_eq!(
    memspan::skip_until_pair(input, first, second),
    want,
    "skip_until_pair mismatch ({ctx})"
  );
  assert_eq!(
    memspan::dispatch(DispatchPair {
      input,
      first,
      second,
    }),
    want,
    "memspan::dispatch mismatch ({ctx})"
  );
  for &tier in all_tiers {
    assert_eq!(
      memspan::skip_until_pair_with(tier, input, first, second),
      want,
      "skip_until_pair_with mismatch at {tier:?} ({ctx})"
    );
    assert_eq!(
      tier.dispatch(DispatchPair {
        input,
        first,
        second,
      }),
      want,
      "Tier::dispatch mismatch at {tier:?} ({ctx})"
    );
  }
}

#[test]
fn empty_len1_len2_and_short_inputs() {
  let _guard = lock();
  let all_tiers = tiers();
  let cases: &[(&[u8], u8, u8)] = &[
    (b"", b'\r', b'\n'),
    (b"", b'a', b'a'),
    (b"\r", b'\r', b'\n'),
    (b"\n", b'\r', b'\n'),
    (b"a", b'a', b'a'),
    (b"\r\n", b'\r', b'\n'),
    (b"\n\r", b'\r', b'\n'),
    (b"\r\r", b'\r', b'\n'),
    (b"\n\n", b'\r', b'\n'),
    (b"xx", b'\r', b'\n'),
    (b"aa", b'a', b'a'),
    (b"ab", b'a', b'a'),
    (b"ba", b'a', b'a'),
    (b"\r\r\n", b'\r', b'\n'),
    (b"\r\n\r\n", b'\r', b'\n'),
    (b"01234567\r", b'\r', b'\n'),
    (b"0123456\r\n", b'\r', b'\n'),
    (b"01234567\r\n", b'\r', b'\n'),
    (b"\x00\x00", 0x00, 0x00),
    (b"\xFF\xFF", 0xFF, 0xFF),
    (b"\x00\xFF", 0x00, 0xFF),
  ];

  for &(raw, first, second) in cases {
    let buf = end_aligned(raw, 0);
    assert_all_entry_points(
      &buf,
      first,
      second,
      &all_tiers,
      &format!("len={} pair=({first:#04x},{second:#04x})", raw.len()),
    );
  }
}

#[test]
fn every_match_offset_0_to_260_and_vector_boundaries() {
  let _guard = lock();
  let all_tiers = tiers();

  // Fixed 262-byte buffer: every match offset `0..=260` spans SWAR (8),
  // SSE2/NEON/SIMD128 (16, 32, 64), AVX2 (32, 64), and AVX-512 (64, 128, 256)
  // boundaries as well as the exact tail offset `len - 2`.
  const FULL_LEN: usize = 262;
  let mut buf = end_aligned(&[b'x'; FULL_LEN], 0);
  assert_all_entry_points(&buf, b'\r', b'\n', &all_tiers, "no-match len=262");

  let offsets: Vec<usize> = if cfg!(miri) {
    vec![
      0, 1, 6, 7, 8, 9, 14, 15, 16, 17, 30, 31, 32, 33, 47, 48, 62, 63, 64, 65, 79, 80, 95, 96,
      126, 127, 128, 129, 191, 192, 254, 255, 256, 259, 260,
    ]
  } else {
    (0..=260).collect()
  };

  for offset in offsets {
    buf[offset] = b'\r';
    buf[offset + 1] = b'\n';
    assert_all_entry_points(
      &buf,
      b'\r',
      b'\n',
      &all_tiers,
      &format!("len=262 match@{offset}"),
    );
    buf[offset] = b'x';
    buf[offset + 1] = b'x';
  }

  // Varying lengths: check no-match, match at 0, match at `len - 2`, and lone
  // `first` at `len - 1` on exact-size end-aligned allocations.
  let lens: Vec<usize> = if cfg!(miri) {
    vec![
      0, 1, 2, 3, 7, 8, 9, 10, 15, 16, 17, 18, 31, 32, 33, 34, 48, 63, 64, 65, 66, 79, 80, 81, 96,
      127, 128, 129, 130, 192, 256, 260, 262,
    ]
  } else {
    (0..=262).chain([512, 1024, 4096]).collect()
  };

  for len in lens {
    let mut b = end_aligned(&vec![b'a'; len], 0);
    assert_all_entry_points(&b, b'\r', b'\n', &all_tiers, &format!("no-match len={len}"));

    if len >= 1 {
      b[len - 1] = b'\r';
      assert_all_entry_points(
        &b,
        b'\r',
        b'\n',
        &all_tiers,
        &format!("trailing-first len={len}"),
      );
      b[len - 1] = b'a';
    }

    if len >= 2 {
      b[0] = b'\r';
      b[1] = b'\n';
      assert_all_entry_points(&b, b'\r', b'\n', &all_tiers, &format!("start len={len}"));
      b[0] = b'a';
      b[1] = b'a';

      b[len - 2] = b'\r';
      b[len - 1] = b'\n';
      assert_all_entry_points(&b, b'\r', b'\n', &all_tiers, &format!("end len={len}"));
      b[len - 2] = b'a';
      b[len - 1] = b'a';
    }
  }
}

#[test]
fn first_equals_second_and_overlapping_triples() {
  let _guard = lock();
  let all_tiers = tiers();

  // `first == second` across several byte values including 0x00 and 0xFF.
  const SAME_BYTES: &[u8] = &[b'a', 0x00, 0xFF, b'\r'];
  const LEN: usize = 262;
  let offsets: Vec<usize> = if cfg!(miri) {
    vec![
      0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 255, 260,
    ]
  } else {
    (0..=260).collect()
  };

  for &byte in SAME_BYTES {
    let fill = byte.wrapping_add(1);
    let mut buf = end_aligned(&[fill; LEN], 0);
    // Alternating `byte, fill, byte, fill, ...` has many `first` and `second`
    // bytes but never two adjacent matches.
    for slot in buf.iter_mut().step_by(2) {
      *slot = byte;
    }
    assert_all_entry_points(
      &buf,
      byte,
      byte,
      &all_tiers,
      &format!("alternating same byte={byte:#04x}"),
    );

    buf.fill(fill);
    for &offset in &offsets {
      buf[offset] = byte;
      buf[offset + 1] = byte;
      assert_all_entry_points(
        &buf,
        byte,
        byte,
        &all_tiers,
        &format!("same byte={byte:#04x} @{offset}"),
      );
      buf[offset] = fill;
      buf[offset + 1] = fill;
    }
  }

  // Overlapping `[first, first, second]` at every boundary: must match at
  // `offset + 1`, never skip the second `first`.
  let mut buf = end_aligned(&[b'x'; LEN], 0);
  let triple_offsets: Vec<usize> = if cfg!(miri) {
    vec![
      0, 6, 7, 8, 14, 15, 16, 30, 31, 32, 62, 63, 64, 126, 127, 128, 254, 255, 259,
    ]
  } else {
    (0..=259).collect()
  };
  for offset in triple_offsets {
    buf[offset] = b'\r';
    buf[offset + 1] = b'\r';
    buf[offset + 2] = b'\n';
    assert_all_entry_points(
      &buf,
      b'\r',
      b'\n',
      &all_tiers,
      &format!("overlapping triple @{offset}"),
    );
    buf[offset] = b'x';
    buf[offset + 1] = b'x';
    buf[offset + 2] = b'x';
  }
}

#[test]
fn repeated_false_positive_first_bytes_and_swar_borrow_trap() {
  let _guard = lock();
  let all_tiers = tiers();

  // Buffer of all `first` bytes: zero matches unless a `second` byte appears.
  const LEN: usize = 262;
  let mut all_first = end_aligned(&[b'\r'; LEN], 0);
  assert_all_entry_points(&all_first, b'\r', b'\n', &all_tiers, "all-first no match");

  let second_positions: Vec<usize> = if cfg!(miri) {
    vec![1, 8, 9, 16, 17, 32, 33, 64, 65, 128, 129, 256, 261]
  } else {
    (1..LEN).collect()
  };
  for pos in second_positions {
    all_first[pos] = b'\n';
    assert_all_entry_points(
      &all_first,
      b'\r',
      b'\n',
      &all_tiers,
      &format!("all-first with second@{pos}"),
    );
    all_first[pos] = b'\r';
  }

  // Buffer of all `second` bytes: lone `first` at `len - 1` must not match.
  let mut all_second = end_aligned(&[b'\n'; LEN], 0);
  assert_all_entry_points(&all_second, b'\r', b'\n', &all_tiers, "all-second no match");
  all_second[LEN - 1] = b'\r';
  assert_all_entry_points(
    &all_second,
    b'\r',
    b'\n',
    &all_tiers,
    "all-second trailing first",
  );
  all_second[LEN - 1] = b'\n';

  // SWAR cross-byte borrow trap: `[first, first ^ 1, second]` triggers a
  // borrow from byte `i` into byte `i + 1` in naive `zero_flags(w0 ^ s0) &
  // zero_flags(w1 ^ s1)`. Verify zero false positives at every offset.
  let traps: &[(u8, u8)] = &[(b'\r', b'\n'), (0x00, 0x00), (0x00, 0x0A), (0xFF, 0x00)];
  const TRAP_LEN: usize = 96;
  let trap_offsets: Vec<usize> = if cfg!(miri) {
    vec![0, 1, 6, 7, 8, 9, 14, 15, 16, 31, 32, 63, 64, 72]
  } else {
    (0..=72).collect()
  };
  for &(first, second) in traps {
    let filler = first ^ 0x55;
    let mut buf = end_aligned(&[filler; TRAP_LEN], 0);
    for &offset in &trap_offsets {
      buf[offset] = first;
      buf[offset + 1] = first ^ 1;
      buf[offset + 2] = second;
      assert_all_entry_points(
        &buf,
        first,
        second,
        &all_tiers,
        &format!("swar-borrow-trap pair=({first:#04x},{second:#04x}) @{offset} no-match"),
      );
      // Plant a real match after the trap and verify the real offset is found.
      buf[TRAP_LEN - 2] = first;
      buf[TRAP_LEN - 1] = second;
      assert_all_entry_points(
        &buf,
        first,
        second,
        &all_tiers,
        &format!("swar-borrow-trap pair=({first:#04x},{second:#04x}) @{offset} real@end"),
      );
      buf[TRAP_LEN - 2] = filler;
      buf[TRAP_LEN - 1] = filler;
      buf[offset] = filler;
      buf[offset + 1] = filler;
      buf[offset + 2] = filler;
    }
  }
}

#[test]
fn alignment_offsets_and_poisoned_prefix() {
  let _guard = lock();
  let all_tiers = tiers();
  let offsets: Vec<usize> = if cfg!(miri) {
    vec![0, 1, 7, 15, 31, 63]
  } else {
    (0..64).collect()
  };
  let lens: &[usize] = if cfg!(miri) {
    &[0, 1, 2, 9, 16, 17, 32, 33, 64, 65, 129, 200]
  } else {
    &[
      0, 1, 2, 8, 9, 10, 15, 16, 17, 18, 31, 32, 33, 34, 48, 63, 64, 65, 66, 80, 96, 128, 129, 130,
      192, 200, 260, 262,
    ]
  };

  for offset in offsets {
    for &len in lens {
      let mut backing = end_aligned(&vec![b'x'; len], offset);
      // Fill prefix before `offset` with matching pairs so any under-read
      // before `input[0]` would falsely match.
      for (i, slot) in backing[..offset].iter_mut().enumerate() {
        *slot = if (i & 1) == 0 { b'\r' } else { b'\n' };
      }
      assert_all_entry_points(
        &backing[offset..],
        b'\r',
        b'\n',
        &all_tiers,
        &format!("align={offset} len={len} no-match"),
      );

      if len < 2 {
        continue;
      }
      let mut spots = Vec::new();
      for p in [0, 7, 8, 15, 16, 31, 32, 63, 64, 128, len - 2] {
        if p + 1 < len && !spots.contains(&p) {
          spots.push(p);
        }
      }
      for pos in spots {
        backing[offset + pos] = b'\r';
        backing[offset + pos + 1] = b'\n';
        assert_all_entry_points(
          &backing[offset..],
          b'\r',
          b'\n',
          &all_tiers,
          &format!("align={offset} len={len} match@{pos}"),
        );
        backing[offset + pos] = b'x';
        backing[offset + pos + 1] = b'x';
      }
    }
  }
}

#[test]
fn randomized_property_sweep_matches_oracle() {
  let _guard = lock();
  let all_tiers = tiers();
  let trials = if cfg!(miri) { 80 } else { 1500 };
  let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
  let mut next_u64 = || {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    state
  };

  for trial in 0..trials {
    let len = (next_u64() as usize) % 301;
    let offset = (next_u64() as usize) % 64;
    let mode = trial % 4;
    let (first, second) = match mode {
      0 => (b'\r', b'\n'),
      1 => {
        let b = (next_u64() >> 8) as u8;
        (b, b)
      }
      _ => ((next_u64() >> 8) as u8, (next_u64() >> 16) as u8),
    };
    let mut raw = vec![0u8; len];
    for slot in &mut raw {
      let r = next_u64();
      *slot = match mode {
        // Dense false-positive first/second bytes plus borrow-trap byte.
        0 | 1 => match r & 7 {
          0 | 1 => first,
          2 => first ^ 1,
          3 => second,
          _ => (r >> 8) as u8,
        },
        // Sparse random binary upload (like multipart body).
        2 => (r >> 8) as u8,
        // Mostly filler with occasional needles.
        _ => {
          if (r & 15) == 0 {
            first
          } else if (r & 15) == 1 {
            second
          } else {
            b'.'
          }
        }
      };
    }
    let backing = end_aligned(&raw, offset);
    assert_all_entry_points(
      &backing[offset..],
      first,
      second,
      &all_tiers,
      &format!("trial={trial} mode={mode} len={len} offset={offset}"),
    );
  }
}

/// Exercises the AVX-512 4×-unrolled `a_quads` loop (`m0..m3`) and `a_rem`
/// remainder loop (which require `len - 1 >= align_off + 64 + 256`, i.e.
/// `len >= 322..=385` for 1 quad and `>= 450` for `a_rem`), including under Miri.
#[test]
fn avx512_quad_loop_and_remainder_match_every_chunk() {
  let _guard = lock();
  let all_tiers = tiers();
  let lens: &[usize] = if cfg!(miri) {
    &[450, 520]
  } else {
    &[385, 450, 520, 640]
  };
  let offsets: &[usize] = if cfg!(miri) {
    &[0, 1, 31, 63]
  } else {
    &[0, 1, 7, 15, 16, 31, 32, 47, 63]
  };

  for &len in lens {
    for &offset in offsets {
      let mut backing = end_aligned(&vec![b'x'; len], offset);
      for (i, slot) in backing[..offset].iter_mut().enumerate() {
        *slot = if (i & 1) == 0 { b'\r' } else { b'\n' };
      }
      assert_all_entry_points(
        &backing[offset..],
        b'\r',
        b'\n',
        &all_tiers,
        &format!("quad no-match len={len} offset={offset}"),
      );

      let base_candidates: &[usize] = if cfg!(miri) {
        &[0, 63, 127, 191, 255, 319, 383, 447]
      } else {
        &[
          0, 63, 64, 127, 128, 191, 192, 255, 256, 319, 320, 383, 384, 447, 448, 511, 512, 576,
        ]
      };
      let mut spots = Vec::new();
      for p in base_candidates.iter().copied().chain([len - 3, len - 2]) {
        if p + 1 < len && !spots.contains(&p) {
          spots.push(p);
        }
      }
      for pos in spots {
        backing[offset + pos] = b'\r';
        backing[offset + pos + 1] = b'\n';
        assert_all_entry_points(
          &backing[offset..],
          b'\r',
          b'\n',
          &all_tiers,
          &format!("quad match@{pos} len={len} offset={offset}"),
        );
        backing[offset + pos] = b'x';
        backing[offset + pos + 1] = b'x';
      }
    }
  }

  // Same-byte pair `(0xAA, 0xAA)` across `a_quads` and `a_rem` at an unaligned start.
  let mut same = end_aligned(&[0x55u8; 520], 1);
  same[0] = 0xAA;
  for pos in [64usize, 130, 195, 260, 325, 390, 455, 518] {
    same[1 + pos] = 0xAA;
    same[1 + pos + 1] = 0xAA;
    assert_all_entry_points(
      &same[1..],
      0xAA,
      0xAA,
      &all_tiers,
      &format!("quad same-byte @{pos}"),
    );
    same[1 + pos] = 0x55;
    same[1 + pos + 1] = 0x55;
  }
}

#[cfg(memspan_tier_probe)]
mod probe {
  use std::hint::black_box;

  use memspan::{
    __tier_probe::{self, TIERS, Tier as Counter},
    Tier, TierKind,
  };

  use super::{DispatchPair, end_aligned, lock, tiers};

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

  #[test]
  fn short_inputs_stay_scalar_and_long_inputs_hit_expected_tier() {
    for len in [0usize, 1, 2, 8, 9, 15, 16] {
      let buf = end_aligned(&vec![b'a'; len], 0);
      let entered = kernels_entered(|| {
        assert_eq!(
          black_box(memspan::skip_until_pair(&buf, b'\r', b'\n')),
          None
        );
      });
      assert_eq!(entered[Counter::Scalar as usize], 1, "len={len}");
      for counter in Counter::ALL {
        if counter != Counter::Scalar {
          assert_eq!(
            entered[counter as usize],
            0,
            "short skip_until_pair len={len} entered {}",
            counter.name()
          );
        }
      }
    }

    let long = end_aligned(&[b'a'; 260], 0);
    for tier in tiers() {
      let expected = counter_of(tier.kind());
      let with_hits = kernels_entered(|| {
        assert_eq!(
          black_box(memspan::skip_until_pair_with(tier, &long, b'\r', b'\n')),
          None
        );
      });
      let dispatch_hits = kernels_entered(|| {
        assert_eq!(
          black_box(tier.dispatch(DispatchPair {
            input: &long,
            first: b'\r',
            second: b'\n',
          })),
          None
        );
      });
      for counter in Counter::ALL {
        let want = usize::from(counter == expected);
        assert_eq!(
          with_hits[counter as usize],
          want,
          "skip_until_pair_with at {tier:?} entered {} {} time(s)",
          counter.name(),
          with_hits[counter as usize]
        );
        assert_eq!(
          dispatch_hits[counter as usize],
          want,
          "Tier::dispatch skip_until_pair at {tier:?} entered {} {} time(s)",
          counter.name(),
          dispatch_hits[counter as usize]
        );
      }
    }
  }

  #[test]
  fn plain_and_dispatch_match_with_tier_probe_at_every_boundary() {
    let current = Tier::current();
    for len in [0usize, 1, 8, 16, 17, 32, 33, 64, 65, 200] {
      let buf = end_aligned(&vec![b'a'; len], 0);
      let plain = kernels_entered(|| {
        assert_eq!(
          black_box(memspan::skip_until_pair(&buf, b'\r', b'\n')),
          None
        );
      });
      let with_cur = kernels_entered(|| {
        assert_eq!(
          black_box(memspan::skip_until_pair_with(current, &buf, b'\r', b'\n')),
          None
        );
      });
      assert_eq!(
        plain, with_cur,
        "skip_until_pair vs skip_until_pair_with({current:?}) len={len}"
      );

      for tier in tiers() {
        let with_hits = kernels_entered(|| {
          assert_eq!(
            black_box(memspan::skip_until_pair_with(tier, &buf, b'\r', b'\n')),
            None
          );
        });
        let dispatch_hits = kernels_entered(|| {
          assert_eq!(
            black_box(tier.dispatch(DispatchPair {
              input: &buf,
              first: b'\r',
              second: b'\n',
            })),
            None
          );
        });
        assert_eq!(
          with_hits, dispatch_hits,
          "skip_until_pair_with vs Tier::dispatch at {tier:?} len={len}"
        );
      }
    }
  }
}
