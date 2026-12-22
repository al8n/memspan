//! Exhaustive byte, length, alignment, and randomized property tests for
//! RFC 9110 §5.5 `skip_field_content` across standalone (`skip_field_content`,
//! `skip_field_content_with`) and enter-once (`Tier::dispatch` / `Scanner`)
//! entry points at every available tier.

mod common;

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

/// RFC 9110 section 5.5 field-content byte predicate:
/// HTAB (`0x09`), SP (`0x20`), VCHAR (`0x21..=0x7E`), and obs-text (`0x80..=0xFF`).
fn is_field_content(byte: u8) -> bool {
  matches!(byte, 0x09 | 0x20..=0x7E | 0x80..=0xFF)
}

fn oracle(input: &[u8]) -> usize {
  input
    .iter()
    .position(|&b| !is_field_content(b))
    .unwrap_or(input.len())
}

#[cfg(feature = "std")]
fn detected() -> Option<Tier> {
  Some(Tier::detect())
}

#[cfg(not(feature = "std"))]
fn detected() -> Option<Tier> {
  None
}

fn tiers() -> Vec<Tier> {
  let roots = [Tier::scalar(), Tier::baseline(), Tier::current()]
    .into_iter()
    .chain(detected());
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

struct DispatchFieldContent<'a>(&'a [u8]);

impl WithTier for DispatchFieldContent<'_> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    scan.skip_field_content(self.0)
  }
}

fn assert_all_entry_points(input: &[u8], all_tiers: &[Tier], ctx: &str) {
  let want = oracle(input);
  assert_eq!(
    memspan::skip_field_content(input),
    want,
    "skip_field_content mismatch ({ctx})"
  );
  assert_eq!(
    memspan::dispatch(DispatchFieldContent(input)),
    want,
    "memspan::dispatch mismatch ({ctx})"
  );
  for &tier in all_tiers {
    assert_eq!(
      memspan::skip_field_content_with(tier, input),
      want,
      "skip_field_content_with mismatch at {tier:?} ({ctx})"
    );
    assert_eq!(
      tier.dispatch(DispatchFieldContent(input)),
      want,
      "Tier::dispatch mismatch at {tier:?} ({ctx})"
    );
  }
}

/// Valid rotating field-content bytes covering HTAB, SP, VCHAR edges, and obs-text edges.
const VALID_CYCLE: [u8; 8] = [b'\t', b' ', b'!', b'A', b'~', 0x80, 0xC3, 0xFF];

/// Representative stopping bytes covering NUL, low controls, LF, CR, 0x1F, and DEL.
const BAD_CYCLE: [u8; 6] = [0x00, 0x08, b'\n', b'\r', 0x1F, 0x7F];

#[test]
fn every_byte_0x00_to_0xff_at_chunk_and_tail_boundaries() {
  let all_tiers = tiers();
  let bytes: Vec<u8> = if cfg!(miri) {
    vec![
      0x00, 0x08, 0x09, 0x0A, 0x0D, 0x1F, 0x20, 0x21, 0x7E, 0x7F, 0x80, 0xFE, 0xFF,
    ]
  } else {
    (0u8..=255).collect()
  };
  let lens: &[usize] = if cfg!(miri) {
    &[1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 79, 80, 81, 128, 160]
  } else {
    &[
      1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 79, 80, 81, 127, 128, 129, 144, 160, 256,
    ]
  };
  const POSITIONS: &[usize] = &[
    0, 1, 15, 16, 17, 31, 32, 47, 48, 63, 64, 79, 80, 95, 96, 111, 112, 127, 128, 143, 144,
  ];

  for &len in lens {
    let base: Vec<u8> = (0..len)
      .map(|i| VALID_CYCLE[i % VALID_CYCLE.len()])
      .collect();
    let mut buf = end_aligned(&base, 0);
    let mut tested_positions: Vec<usize> = POSITIONS.iter().copied().filter(|&p| p < len).collect();
    if !tested_positions.contains(&(len - 1)) {
      tested_positions.push(len - 1);
    }
    for &pos in &tested_positions {
      let saved = buf[pos];
      for &byte in &bytes {
        buf[pos] = byte;
        assert_all_entry_points(
          &buf,
          &all_tiers,
          &format!("len={len} pos={pos} byte={byte:#04x}"),
        );
      }
      buf[pos] = saved;
    }
  }
}

#[test]
fn every_length_0_to_256_and_miss_positions() {
  let all_tiers = tiers();
  let lens: Vec<usize> = if cfg!(miri) {
    vec![
      0, 1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 79, 80, 81, 96, 112, 127, 128, 129,
      143, 144, 160, 200, 256,
    ]
  } else {
    (0..=256).collect()
  };

  for len in lens {
    let base: Vec<u8> = (0..len)
      .map(|i| VALID_CYCLE[i % VALID_CYCLE.len()])
      .collect();
    let mut buf = end_aligned(&base, 0);
    // All-valid case (including len == 0).
    assert_all_entry_points(&buf, &all_tiers, &format!("all-valid len={len}"));

    if cfg!(miri) {
      let mut positions: Vec<usize> = [
        0, 15, 16, 31, 32, 47, 48, 63, 64, 79, 80, 95, 96, 111, 112, 127, 128, 143, 144,
      ]
      .into_iter()
      .filter(|&p| p < len)
      .collect();
      if let Some(last) = len.checked_sub(1)
        && !positions.contains(&last)
      {
        positions.push(last);
      }
      for pos in positions {
        let bad = BAD_CYCLE[(len + pos) % BAD_CYCLE.len()];
        let saved = buf[pos];
        buf[pos] = bad;
        assert_all_entry_points(
          &buf,
          &all_tiers,
          &format!("len={len} miss={pos} bad={bad:#04x}"),
        );
        buf[pos] = saved;
      }
    } else {
      for pos in 0..len {
        let bad = BAD_CYCLE[(len + pos) % BAD_CYCLE.len()];
        let saved = buf[pos];
        buf[pos] = bad;
        assert_all_entry_points(
          &buf,
          &all_tiers,
          &format!("len={len} miss={pos} bad={bad:#04x}"),
        );
        buf[pos] = saved;
      }
    }
  }
}

#[test]
fn alignment_offsets_and_end_of_allocation_tails() {
  let all_tiers = tiers();
  let offsets: &[usize] = if cfg!(miri) {
    &[0, 1, 7, 15]
  } else {
    &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
  };
  let lens: &[usize] = if cfg!(miri) {
    &[
      0, 15, 16, 17, 32, 63, 64, 65, 79, 80, 81, 128, 144, 160, 200,
    ]
  } else {
    &[
      0, 1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 79, 80, 81, 95, 96, 97, 111, 112, 127,
      128, 129, 143, 144, 145, 160, 192, 200, 255, 256,
    ]
  };

  for &offset in offsets {
    for &len in lens {
      let base: Vec<u8> = (0..len)
        .map(|i| VALID_CYCLE[(i + offset) % VALID_CYCLE.len()])
        .collect();
      let mut backing = end_aligned(&base, offset);
      // Poison prefix before `offset` with bad bytes to ensure nothing reads before `input[0]`.
      backing[..offset].fill(0x00);
      assert_all_entry_points(
        &backing[offset..],
        &all_tiers,
        &format!("align={offset} len={len} all-valid"),
      );

      if len == 0 {
        continue;
      }
      let mut spots = Vec::new();
      for p in [
        0,
        15,
        16,
        31,
        32,
        48,
        63,
        64,
        65,
        79,
        80,
        96,
        112,
        128,
        144,
        len.saturating_sub(16),
        len - 1,
      ] {
        if p < len && !spots.contains(&p) {
          spots.push(p);
        }
      }
      for pos in spots {
        let bad = BAD_CYCLE[(offset + pos) % BAD_CYCLE.len()];
        let saved = backing[offset + pos];
        backing[offset + pos] = bad;
        assert_all_entry_points(
          &backing[offset..],
          &all_tiers,
          &format!("align={offset} len={len} pos={pos} bad={bad:#04x}"),
        );
        backing[offset + pos] = saved;
      }
    }
  }
}

#[test]
fn randomized_property_sweep_matches_rfc_9110_oracle() {
  let all_tiers = tiers();
  let trials = if cfg!(miri) { 80 } else { 2000 };
  let mut state: u64 = 0xD1B5_4A32_D192_ED03;
  let mut next_u64 = || {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    state
  };

  for trial in 0..trials {
    let len = (next_u64() as usize) % 301;
    let offset = (next_u64() as usize) % 16;
    let mode = trial % 4;
    let mut raw = vec![0u8; len];
    for slot in &mut raw {
      let r = next_u64();
      *slot = match mode {
        // Uniform across all 256 byte values.
        0 => r as u8,
        // Valid-heavy (~98% valid) to push deep into 64B fast path & 4x aligned tail.
        1 => {
          if (r & 63) == 0 {
            BAD_CYCLE[((r >> 6) as usize) % BAD_CYCLE.len()]
          } else {
            let mut b = (r >> 8) as u8;
            if !is_field_content(b) {
              b = VALID_CYCLE[(b as usize) % VALID_CYCLE.len()];
            }
            b
          }
        }
        // Boundary-focused: HTAB, controls around 0x09/0x20, DEL around 0x7E/0x80.
        2 => {
          const EDGE: [u8; 12] = [
            0x00, 0x08, 0x09, 0x0A, 0x1F, 0x20, 0x21, 0x7E, 0x7F, 0x80, 0x81, 0xFF,
          ];
          if (r & 15) == 0 {
            EDGE[((r >> 4) as usize) % EDGE.len()]
          } else {
            VALID_CYCLE[((r >> 4) as usize) % VALID_CYCLE.len()]
          }
        }
        // All-valid with occasional single bad byte planted anywhere.
        _ => VALID_CYCLE[(r as usize) % VALID_CYCLE.len()],
      };
    }
    if mode == 3 && len > 0 && (next_u64() & 1) == 0 {
      let pos = (next_u64() as usize) % len;
      raw[pos] = BAD_CYCLE[(next_u64() as usize) % BAD_CYCLE.len()];
    }
    let backing = end_aligned(&raw, offset);
    assert_all_entry_points(
      &backing[offset..],
      &all_tiers,
      &format!("trial={trial} mode={mode} len={len} offset={offset}"),
    );
  }
}
