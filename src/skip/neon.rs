use core::arch::aarch64::{uint8x16_t, uint8x16x2_t};

use crate::class::table::{ClassTable, TableForm, UNIVERSAL_BIT_MASK};
use crate::neon_safe::{
  load_chunk, load_table, opaque, vandq_u8, vceqq_u8, vcltq_u8, vcltzq_s8, vdupq_n_u8,
  vget_lane_u64, vgetq_lane_u64, vorrq_u8, vpmaxq_u8, vqtbl1q_u8, vqtbl2q_u8, vreinterpret_u64_u8,
  vreinterpretq_s8_u8, vreinterpretq_u16_u8, vreinterpretq_u64_u8, vshrn_n_u16, vshrq_n_u8,
  vsubq_u8, vtstq_u8,
};

use crate::Needles;
use crate::needles::NeedleSet;
use crate::needles::arch::aarch64::eq_any_mask_neon;

// The kernels below are forced inline only without debug assertions. A debug
// build gives each inlined copy its own stack space, tens of KiB for one call
// in the caller's frame, so there they stay functions of their own.

const NEON_CHUNK_SIZE: usize = 16;

/// Scalar probe width before the needle vector loop for fixed-count sets
/// (`u8`, `[u8; N]`) in `skip_until`.
///
/// Measured by `.github/workflows/exit-test.yml` (`needle_probes=0,8,16,32,64`)
/// on Neoverse-N2 and Apple M1:
///
/// | probe | Neoverse-N2 max_fs (gm_fs) | Apple M1 max_fs (gm_fs) |
/// |-------|----------------------------|-------------------------|
/// | 16    | 2.66x (0.88x)              | 3.87x (1.02x)           |
/// | 8     | 1.98x (0.86x)              | 3.03x (0.93x)           |
/// | **0** | **1.25x (0.92x)**          | **1.50x (0.92x)**       |
const NEEDLE_PROBE: usize = super::needle_probe(0, NEON_CHUNK_SIZE);

/// Scalar probe width for dynamic `&[u8]` slice needles (up to 8 bytes) in
/// `skip_until` and for small-set `skip_while`.
///
/// On runtime slice sets (`graphql_ignored`, `quote_or_escape`) and short-run
/// `skip_while` (`pretty_json`), width 0 runs at 1.66x–4.13x of width
/// `NEON_CHUNK_SIZE`, while width 8 holds 0.82x–1.17x on both Neoverse-N2 and
/// Apple M1. Overridden uniformly when `memspan_needle_probe` is set.
const SHORT_NEEDLE_PROBE: usize = super::needle_probe(8, NEON_CHUNK_SIZE);

/// Scalar probe width for needle sets with more than 8 underlying needle bytes.
///
/// Above 8 needles, the vector loop falls back to a linear per-needle compare
/// chain while the scalar probe uses the word-at-a-time lookup table in
/// `needles.rs`; keeping the full-chunk probe avoids linear-in-needles work on
/// short hits and single-chunk inputs. Overridden uniformly when
/// `memspan_needle_probe` is set.
const LARGE_NEEDLE_PROBE: usize = super::needle_probe(NEON_CHUNK_SIZE, NEON_CHUNK_SIZE);

const _: () = assert!(
  NEON_CHUNK_SIZE.checked_sub(NEEDLE_PROBE).is_some()
    && NEON_CHUNK_SIZE.checked_sub(SHORT_NEEDLE_PROBE).is_some()
    && NEON_CHUNK_SIZE.checked_sub(LARGE_NEEDLE_PROBE).is_some()
);
const _: () = assert!(
  super::NEEDLE_PROBE_OVERRIDE.is_some()
    || (NEEDLE_PROBE == 0 && SHORT_NEEDLE_PROBE == 8 && LARGE_NEEDLE_PROBE == NEON_CHUNK_SIZE),
  "NEON pins NEEDLE_PROBE=0, SHORT_NEEDLE_PROBE=8 and LARGE_NEEDLE_PROBE=NEON_CHUNK_SIZE (see doc comment)."
);

/// Minimum class cost (`bytes + 2 * ranges`) to select the nibble-table path
/// for [`TableForm::Rectangles`].
///
/// The bars are (5, 7), measured on Neoverse-N2 and Apple M1
/// (`.github/workflows/exit-test.yml`): cost-3 classes lose 1.14x–1.28x with
/// tables and `boundary_2r` loses 1.07x on M1, while cost-5 `FieldContent`
/// (0.80x–0.96x), cost-9 `Universal` (0.49x–0.71x) and cost-21 `Tchar`
/// (0.18x–0.34x) win across both ARM64 runners.
const TABLE_MIN: usize = super::table_min(5);
/// Minimum class cost to select the nibble-table path for [`TableForm::Universal`].
const TABLE_MIN_UNIVERSAL: usize = super::table_min(7);
/// Scalar probe width before the nibble-table vector loop.
///
/// Unanimously 0 on Neoverse-N2 and Apple M1 (`.github/workflows/exit-test.yml`):
///
/// | probe | Neoverse-N2 max (gm_fs) | Apple M1 max (gm_fs) |
/// |-------|-------------------------|----------------------|
/// | 16    | 2.39x (0.95x)           | 2.80x (0.97x)        |
/// | 8     | 1.76x (0.85x)           | 2.10x (0.85x)        |
/// | 4     | 1.46x (0.79x)           | 1.63x (0.81x)        |
/// | **0** | **1.15x (0.80x)**       | **1.22x (0.83x)**    |
const TABLE_PROBE: usize = super::table_probe(0, NEON_CHUNK_SIZE);

const _: () = assert!(NEON_CHUNK_SIZE.checked_sub(TABLE_PROBE).is_some());
const _: () = assert!(
  super::TABLE_MIN_OVERRIDE.is_some() || (TABLE_MIN == 5 && TABLE_MIN_UNIVERSAL == 7),
  "NEON table cost bars are pinned at (5, 7) (see doc comment)."
);
const _: () = assert!(
  super::TABLE_PROBE_OVERRIDE.is_some() || TABLE_PROBE == 0,
  "NEON TABLE_PROBE is pinned at 0 (see doc comment)."
);

/// Bytes the ASCII-class kernels classify scalar before entering the vector
/// loop.
///
/// # Why a probe at all
///
/// A lexer hands `skip_*` the rest of the document and asks about a run that is
/// usually three to twenty bytes long, so the dispatcher's length threshold
/// never fires. Answering such a run with the vector loop costs two serialized
/// `vshrn` + `vget_lane` SIMD→GPR transfers to learn something a handful of
/// scalar compares already knew. Deleting the probe outright measures 6-11x
/// slower on the PromQL corpus in `benches/short_run.rs`'s `realistic_sweep`
/// group, so the probe stays. That measurement predates the group rename: it
/// was taken when the same corpus was called `lexer_sweep`, a name that now
/// carries a synthetic schedule instead.
///
/// # Why it is shorter than a chunk
///
/// The probe scans a slice of compile-time-constant length, so LLVM fully
/// unrolls it into one straight-line copy of the predicate per byte. Only the
/// first copy keeps the flat, if-converted `cmp`/`ccmn` form; from the second
/// onward LLVM threads the previous byte's outcome and rebuilds each copy as a
/// short-circuit **branch tree**, up to three conditional branches per byte,
/// each at its own address with its own prediction history. Run lengths vary
/// from token to token in real input, so a lexer enters a different copy every
/// call and mispredicts in all of them. Reshaping the predicate does not help:
/// `||`, a `matches!` range and a non-short-circuiting fold over an array all
/// produce byte-identical machine code.
///
/// Shortening the probe is what does help, because it caps how many of those
/// trees exist. Measured on the PromQL corpus now in `realistic_sweep` (taken
/// under its former name `lexer_sweep`), two interleaved rounds per setting, as
/// a ratio to a plain scalar `position` loop:
///
/// | probe | `skip_ident` | `skip_alpha` | `skip_hex_digits` | long runs |
/// |-------|--------------|--------------|-------------------|-----------|
/// | 16    | 1.87x        | 1.05x        | 1.14x             | baseline  |
/// | **8** | **1.01x**    | 1.09x        | 1.21x             | +0.2-1.3% |
/// | 4     | 1.64x        | 2.12x        | 1.23x             | -         |
///
/// The `skip_hex_digits` column is **not** evidence about probe width and is
/// kept only so the record is not silently trimmed: on that corpus the class
/// never produces a run of eight bytes, so every compared width executes
/// identical code on every one of its calls. `corpus-profile-realistic.json`
/// records the counts. The decision rests on `skip_ident`.
///
/// Eight halves the branch trees while still answering the runs a lexer
/// actually produces; four gives back more to the vector path than it saves,
/// because runs of four to eight bytes then pay the transfer after all. The
/// long-run population — the shape the threshold was tuned for — moves by less
/// than round-to-round noise, so the trade costs it nothing.
///
/// The same unrolling happens in the SSE2, AVX2 and AVX-512 kernels. The two
/// x86 tiers have since been measured by `.github/workflows/probe-sweep.yml`
/// on an EPYC 7763 and now ship 8 as well, for the same reason and on the same
/// kind of evidence; their `CLASS_PROBE` constants carry the numbers. AVX-512
/// still probes a full 64-byte chunk: GitHub's hosted pool does not offer the
/// feature, so that leg of the sweep has never produced a measurement, and an
/// untested tuning constant is worth less than a measured one.
const CLASS_PROBE: usize = super::class_probe(8, NEON_CHUNK_SIZE);

// The safety bound holds in every build, sweep legs included: the kernels slice
// `&input[..CLASS_PROBE]` behind a `len >= NEON_CHUNK_SIZE` guard. The shipped
// width is a separate claim and a sweep leg deliberately changes it; see
// `super::CLASS_PROBE_OVERRIDE`.
const _: () = assert!(CLASS_PROBE > 0 && CLASS_PROBE <= NEON_CHUNK_SIZE);

const _: () = assert!(
  super::CLASS_PROBE_OVERRIDE != 0 || CLASS_PROBE == 8,
  "NEON ships an 8-byte ASCII-class probe. Widening it reverts the 0.1.1 \
   narrowing that no test in this crate can fail on, so it fails here instead. \
   The measurement that chose 8 is in `CLASS_PROBE`'s doc comment above; moving \
   this number means editing that comment in the same commit."
);

/// Pack a 16-byte byte-mask (`0xFF`/`0x00` per lane) into a `u64` where each
/// 4-bit nibble represents one lane. The first matching lane is then at bit
/// position `bits.trailing_zeros() & !3`, i.e. lane index `tz / 4`.
///
/// This is the simdjson-style `shrn`-trick: a single narrow shift replaces the
/// `vand`+`vaddv` reduction.
#[inline(always)]
pub(crate) fn nibble_mask(cmp: uint8x16_t) -> u64 {
  let narrowed = vshrn_n_u16::<4>(vreinterpretq_u16_u8(cmp));
  vget_lane_u64::<0>(vreinterpret_u64_u8(narrowed))
}

/// Test whether each byte in `chunk` lies in `[lo, hi]`.
///
/// Uses the unsigned-subtract trick: `chunk - lo` shifts the in-range bytes to
/// `0..=hi-lo` and underflows out-of-range bytes to large values (≥ 0x80
/// thanks to two's-complement wrap on `u8`), so a single `<` against
/// `hi - lo + 1` does both bounds at once. That's two dataflow ops per chunk
/// (`vsubq` + `vcltq`) instead of the three a `vcgeq` + `vcleq` + `vandq`
/// triplet would need; the constants are loop-hoisted by `inline(always)`.
///
/// The full-range case `lo = 0x00, hi = 0xFF` is special-cased: the normal
/// formula would compute `bound = 0xFF + 1 = 0`, making `vcltq_u8(x, 0)`
/// always false. Instead we return an all-ones mask directly.
#[inline(always)]
pub(crate) fn range_mask(chunk: uint8x16_t, lo: u8, hi: u8) -> uint8x16_t {
  let width = hi.wrapping_sub(lo);
  if width == 0xFF {
    return vdupq_n_u8(0xFF);
  }
  let shifted = vsubq_u8(chunk, vdupq_n_u8(lo));
  let bound = vdupq_n_u8(width.wrapping_add(1));
  vcltq_u8(shifted, bound)
}

#[inline(always)]
fn binary_mask(chunk: uint8x16_t) -> uint8x16_t {
  range_mask(chunk, b'0', b'1')
}

#[inline(always)]
fn octal_digit_mask(chunk: uint8x16_t) -> uint8x16_t {
  range_mask(chunk, b'0', b'7')
}

#[inline(always)]
fn digit_mask(chunk: uint8x16_t) -> uint8x16_t {
  range_mask(chunk, b'0', b'9')
}

#[inline(always)]
fn hex_digit_mask(chunk: uint8x16_t) -> uint8x16_t {
  let digit = digit_mask(chunk);
  let lower = vorrq_u8(chunk, vdupq_n_u8(0x20));
  let alpha = range_mask(lower, b'a', b'f');
  vorrq_u8(digit, alpha)
}

/// Whitespace: `' '`, `'\t'`, `'\n'`, `'\r'`. Four direct equality probes
/// reduced via a balanced OR tree (≈ 4 cycles latency on a 4-wide pipeline).
#[inline(always)]
fn whitespace_mask(chunk: uint8x16_t) -> uint8x16_t {
  let space = vceqq_u8(chunk, vdupq_n_u8(b' '));
  let tab = vceqq_u8(chunk, vdupq_n_u8(b'\t'));
  let nl = vceqq_u8(chunk, vdupq_n_u8(b'\n'));
  let cr = vceqq_u8(chunk, vdupq_n_u8(b'\r'));
  vorrq_u8(vorrq_u8(space, tab), vorrq_u8(nl, cr))
}

/// `[a-zA-Z]` via the OR-with-0x20 case-fold trick: 3 ops/chunk.
#[inline(always)]
fn alpha_mask(chunk: uint8x16_t) -> uint8x16_t {
  let lower = vorrq_u8(chunk, vdupq_n_u8(0x20));
  range_mask(lower, b'a', b'z')
}

/// `[a-zA-Z0-9]` — composes `alpha_mask` and `digit_mask`. The two range
/// chains run independently and merge with a final `vorrq` (≈ 6 ops/chunk).
#[inline(always)]
fn alphanumeric_mask(chunk: uint8x16_t) -> uint8x16_t {
  let alpha = alpha_mask(chunk);
  let digit = digit_mask(chunk);
  vorrq_u8(alpha, digit)
}

/// `[a-zA-Z_]` — alpha plus a single `_` equality.
#[inline(always)]
fn ident_start_mask(chunk: uint8x16_t) -> uint8x16_t {
  let alpha = alpha_mask(chunk);
  let underscore = vceqq_u8(chunk, vdupq_n_u8(b'_'));
  vorrq_u8(alpha, underscore)
}

/// `[a-zA-Z0-9_]` — alphanumeric plus underscore. The heaviest mask in the
/// family (≈ 8 ops/chunk) but still ~4× cheaper than the equivalent
/// 63-needle `skip_while` slice.
#[inline(always)]
fn ident_mask(chunk: uint8x16_t) -> uint8x16_t {
  let alphanum = alphanumeric_mask(chunk);
  let underscore = vceqq_u8(chunk, vdupq_n_u8(b'_'));
  vorrq_u8(alphanum, underscore)
}

#[inline(always)]
fn lower_mask(chunk: uint8x16_t) -> uint8x16_t {
  range_mask(chunk, b'a', b'z')
}

#[inline(always)]
fn upper_mask(chunk: uint8x16_t) -> uint8x16_t {
  range_mask(chunk, b'A', b'Z')
}

#[inline(always)]
fn non_ascii_mask(chunk: uint8x16_t) -> uint8x16_t {
  vcltzq_s8(vreinterpretq_s8_u8(chunk))
}

#[inline(always)]
fn ascii_graphic_mask(chunk: uint8x16_t) -> uint8x16_t {
  range_mask(chunk, 0x21, 0x7E)
}

#[inline(always)]
fn ascii_control_mask(chunk: uint8x16_t) -> uint8x16_t {
  let ctrl = range_mask(chunk, 0x00, 0x1F);
  let del = vceqq_u8(chunk, vdupq_n_u8(0x7F));
  vorrq_u8(ctrl, del)
}

/// Returns `0xFF` in lanes whose byte is NOT RFC 9110 §5.5 field-content
/// (`0x00..=0x08`, `0x0A..=0x1F`, `0x7F`), and `0x00` in valid lanes
/// (`0x09`, `0x20..=0x7E`, `0x80..=0xFF`).
///
/// Computes `(v < 0x20 & v != 0x09) | (v == 0x7F)` in five pure-ALU NEON
/// instructions with depth 3 and zero table loads. Because `0x09 < 0x20`,
/// `eq09` is a lane-wise subset of `lt20`, so `vsubq_u8(lt20, eq09)` clears
/// HTAB identically to a bit-clear (`0xFF - 0xFF = 0x00`, `0xFF - 0x00 = 0xFF`,
/// `0x00 - 0x00 = 0x00`).
#[inline(always)]
fn field_content_bad_mask(chunk: uint8x16_t) -> uint8x16_t {
  let lt20 = vcltq_u8(chunk, vdupq_n_u8(0x20));
  let eq09 = vceqq_u8(chunk, vdupq_n_u8(0x09));
  let eq7f = vceqq_u8(chunk, vdupq_n_u8(0x7F));
  let ctrl_no_tab = vsubq_u8(lt20, eq09);
  vorrq_u8(ctrl_no_tab, eq7f)
}

/// Aligned 4×-unrolled NEON tail for [`skip_field_content`] once the first
/// four 16-byte chunks (`0..64`) have all verified valid (`input.len() >= 80`).
///
/// Marked `#[cold] #[inline]` (not `#[inline(never)]`) so hot HTTP header
/// loops keep the compact 4-chunk inline fast path without register spills
/// while each codegen unit retains an internal copy for link-time `no_panic`
/// proofs.
#[cold]
#[inline]
#[cfg(target_feature = "neon")]
fn skip_field_content_long(input: &[u8]) -> usize {
  let len = input.len();
  let base_addr = input.as_ptr().addr();
  // Caller verified `input[..64]` has no bad bytes and `len >= 80`, so
  // stepping back `base_addr & 15` (0..=15) from 64 lands 16-byte aligned
  // at offset `49..=64` whose overlap with `0..64` is already verified valid.
  let aligned_off = (4 * NEON_CHUNK_SIZE).wrapping_sub(base_addr & (NEON_CHUNK_SIZE - 1));
  let Some(aligned) = input.get(aligned_off..) else {
    return super::cold_prefix_len_with(input, super::prefix_len_field_content);
  };
  let (chunks, tail) = aligned.as_chunks::<NEON_CHUNK_SIZE>();
  let (quads, rem) = chunks.as_chunks::<4>();
  for [b0, b1, b2, b3] in quads {
    let m0 = field_content_bad_mask(load_chunk(b0));
    let m1 = field_content_bad_mask(load_chunk(b1));
    let m2 = field_content_bad_mask(load_chunk(b2));
    let m3 = field_content_bad_mask(load_chunk(b3));
    if any_nonzero(vorrq_u8(vorrq_u8(m0, m1), vorrq_u8(m2, m3))) {
      let k0 = nibble_mask(m0);
      if k0 != 0 {
        return b0.as_ptr().addr().wrapping_sub(base_addr) + (k0.trailing_zeros() >> 2) as usize;
      }
      let k1 = nibble_mask(m1);
      if k1 != 0 {
        return b1.as_ptr().addr().wrapping_sub(base_addr) + (k1.trailing_zeros() >> 2) as usize;
      }
      let k2 = nibble_mask(m2);
      if k2 != 0 {
        return b2.as_ptr().addr().wrapping_sub(base_addr) + (k2.trailing_zeros() >> 2) as usize;
      }
      let k3 = nibble_mask(m3);
      return b3.as_ptr().addr().wrapping_sub(base_addr) + (k3.trailing_zeros() >> 2) as usize;
    }
  }
  for b in rem {
    let bad = nibble_mask(field_content_bad_mask(load_chunk(b)));
    if bad != 0 {
      return b.as_ptr().addr().wrapping_sub(base_addr) + (bad.trailing_zeros() >> 2) as usize;
    }
  }
  if !tail.is_empty() {
    let Some(last) = input.last_chunk::<NEON_CHUNK_SIZE>() else {
      return super::cold_prefix_len_with(input, super::prefix_len_field_content);
    };
    let bad = nibble_mask(field_content_bad_mask(load_chunk(last)));
    if bad != 0 {
      return len.wrapping_sub(NEON_CHUNK_SIZE) + (bad.trailing_zeros() >> 2) as usize;
    }
  }
  len
}

/// Dedicated 5-op NEON arithmetic scanner for RFC 9110 §5.5 field-content
/// (`0x09 | 0x20..=0x7E | 0x80..=0xFF`).
///
/// Scans up to four 16-byte chunks inline (`0..64`) with a safe overlapping
/// 16-byte tail for `16..80` bytes, avoiding speculative 4× quad over-work
/// on typical HTTP header values while handing runs past 64 bytes to the
/// aligned 4×-unrolled [`skip_field_content_long`] tail.
#[cfg_attr(debug_assertions, inline)]
#[cfg_attr(not(debug_assertions), inline(always))]
#[cfg(target_feature = "neon")]
pub(crate) fn skip_field_content(input: &[u8]) -> usize {
  let len = input.len();
  if len < NEON_CHUNK_SIZE {
    return super::prefix_len_field_content(input);
  }
  let base_addr = input.as_ptr().addr();
  let (chunks, tail) = input.as_chunks::<NEON_CHUNK_SIZE>();
  let fast_chunks = chunks.get(..4).unwrap_or(chunks);
  for b in fast_chunks {
    let bad = nibble_mask(field_content_bad_mask(load_chunk(b)));
    if bad != 0 {
      return b.as_ptr().addr().wrapping_sub(base_addr) + (bad.trailing_zeros() >> 2) as usize;
    }
  }
  if chunks.len() > 4 {
    return skip_field_content_long(input);
  }
  if !tail.is_empty() {
    let Some(last) = input.last_chunk::<NEON_CHUNK_SIZE>() else {
      return super::cold_prefix_len_with(input, super::prefix_len_field_content);
    };
    let bad = nibble_mask(field_content_bad_mask(load_chunk(last)));
    if bad != 0 {
      return len.wrapping_sub(NEON_CHUNK_SIZE) + (bad.trailing_zeros() >> 2) as usize;
    }
  }
  len
}

#[inline(always)]
fn first_non_ascii_lane(c: uint8x16_t) -> usize {
  (nibble_mask(non_ascii_mask(c)).trailing_zeros() / 4) as usize
}

/// Returns `true` iff any byte in `v` has bit 7 set (`>= 0x80`).
///
/// Pairwise `umaxp` (`vpmaxq_u8`) halves the 16 lanes in 2 cycles instead of
/// the 6-cycle horizontal `umaxv` (`vmaxvq_u8`) reduction; testing `0x80` on
/// all 8 pairwise maxima in one GPR `tst` is endian-invariant.
#[inline(always)]
fn any_non_ascii(v: uint8x16_t) -> bool {
  let max_pairs = vpmaxq_u8(v, v);
  (vgetq_lane_u64::<0>(vreinterpretq_u64_u8(max_pairs)) & 0x8080_8080_8080_8080) != 0
}

/// Returns `true` iff any lane of `v` is non-zero.
#[inline(always)]
fn any_nonzero(v: uint8x16_t) -> bool {
  let max_pairs = vpmaxq_u8(v, v);
  vgetq_lane_u64::<0>(vreinterpretq_u64_u8(max_pairs)) != 0
}

/// Returns `true` iff any lane of a `0x00`/`0xFF` mask vector is `0x00`.
#[inline(always)]
fn any_zero(v: uint8x16_t) -> bool {
  !nibble_mask(v) != 0
}

/// Aligned 8×-unrolled NEON tail for [`skip_ascii`] on inputs longer than
/// `4 * NEON_CHUNK_SIZE` bytes.
#[inline]
#[cfg(target_feature = "neon")]
fn skip_ascii_long<const CHECK_FIRST: bool>(input: &[u8]) -> usize {
  let len = input.len();
  let base_addr = input.as_ptr().addr();
  if len < 8 * NEON_CHUNK_SIZE {
    let (Some(front), Some(back)) = (
      input.first_chunk::<{ 4 * NEON_CHUNK_SIZE }>(),
      input.last_chunk::<{ 4 * NEON_CHUNK_SIZE }>(),
    ) else {
      return super::cold_prefix_len_with(input, super::prefix_len_ascii);
    };
    let (fc, _) = front.as_chunks::<NEON_CHUNK_SIZE>();
    let (bc, _) = back.as_chunks::<NEON_CHUNK_SIZE>();
    let (Some(q0 @ [a0, a1, a2, a3]), Some(q1 @ [b0, b1, b2, b3])) =
      (fc.first_chunk::<4>(), bc.first_chunk::<4>())
    else {
      return super::cold_prefix_len_with(input, super::prefix_len_ascii);
    };
    if any_non_ascii(vorrq_u8(
      vorrq_u8(load_chunk(a0), load_chunk(a1)),
      vorrq_u8(load_chunk(a2), load_chunk(a3)),
    )) {
      for b in q0 {
        let c = load_chunk(b);
        if any_non_ascii(c) {
          return b.as_ptr().addr().wrapping_sub(base_addr) + first_non_ascii_lane(c);
        }
      }
    }
    if any_non_ascii(vorrq_u8(
      vorrq_u8(load_chunk(b0), load_chunk(b1)),
      vorrq_u8(load_chunk(b2), load_chunk(b3)),
    )) {
      for b in q1 {
        let c = load_chunk(b);
        if any_non_ascii(c) {
          return b.as_ptr().addr().wrapping_sub(base_addr) + first_non_ascii_lane(c);
        }
      }
    }
    return len;
  }

  if CHECK_FIRST {
    let Some(first) = input.first_chunk::<NEON_CHUNK_SIZE>() else {
      return super::cold_prefix_len_with(input, super::prefix_len_ascii);
    };
    let c0 = load_chunk(first);
    if any_non_ascii(c0) {
      return first_non_ascii_lane(c0);
    }
  }

  let align_off = NEON_CHUNK_SIZE - (base_addr & (NEON_CHUNK_SIZE - 1));
  let Some(aligned) = input.get(align_off..) else {
    return super::cold_prefix_len_with(input, super::prefix_len_ascii);
  };
  let (chunks, tail) = aligned.as_chunks::<NEON_CHUNK_SIZE>();
  let (octs, rem) = chunks.as_chunks::<8>();
  for oct @ [b0, b1, b2, b3, b4, b5, b6, b7] in octs {
    let lo = vorrq_u8(
      vorrq_u8(load_chunk(b0), load_chunk(b1)),
      vorrq_u8(load_chunk(b2), load_chunk(b3)),
    );
    let hi = vorrq_u8(
      vorrq_u8(load_chunk(b4), load_chunk(b5)),
      vorrq_u8(load_chunk(b6), load_chunk(b7)),
    );
    if any_non_ascii(vorrq_u8(lo, hi)) {
      for b in oct {
        let c = load_chunk(b);
        if any_non_ascii(c) {
          return b.as_ptr().addr().wrapping_sub(base_addr) + first_non_ascii_lane(c);
        }
      }
    }
  }
  if !rem.is_empty() || !tail.is_empty() {
    let Some(last) = input.last_chunk::<{ 8 * NEON_CHUNK_SIZE }>() else {
      return super::cold_prefix_len_with(input, super::prefix_len_ascii);
    };
    let (lc, _) = last.as_chunks::<NEON_CHUNK_SIZE>();
    let Some(oct @ [b0, b1, b2, b3, b4, b5, b6, b7]) = lc.first_chunk::<8>() else {
      return super::cold_prefix_len_with(input, super::prefix_len_ascii);
    };
    let lo = vorrq_u8(
      vorrq_u8(load_chunk(b0), load_chunk(b1)),
      vorrq_u8(load_chunk(b2), load_chunk(b3)),
    );
    let hi = vorrq_u8(
      vorrq_u8(load_chunk(b4), load_chunk(b5)),
      vorrq_u8(load_chunk(b6), load_chunk(b7)),
    );
    if any_non_ascii(vorrq_u8(lo, hi)) {
      for b in oct {
        let c = load_chunk(b);
        if any_non_ascii(c) {
          return b.as_ptr().addr().wrapping_sub(base_addr) + first_non_ascii_lane(c);
        }
      }
    }
  }
  len
}

macro_rules! skip_ascii_class {
  (skip_ascii, $prefix_len:ident) => {
    #[cfg_attr(debug_assertions, inline)]
    #[cfg_attr(not(debug_assertions), inline(always))]
    #[cfg(target_feature = "neon")]
    pub(crate) fn skip_ascii(input: &[u8]) -> usize {
      const PROBE: usize = if super::CLASS_PROBE_OVERRIDE == 0 {
        0
      } else {
        CLASS_PROBE
      };
      let len = input.len();
      if len < NEON_CHUNK_SIZE {
        return super::$prefix_len(input);
      }
      if PROBE > 0 {
        let Some(head) = input.get(..PROBE) else {
          return super::cold_prefix_len_with(input, super::$prefix_len);
        };
        let probed = super::$prefix_len(head);
        if probed != PROBE {
          return probed;
        }
      }
      if PROBE == NEON_CHUNK_SIZE {
        if len == NEON_CHUNK_SIZE {
          return len;
        }
        if len <= 2 * NEON_CHUNK_SIZE {
          let Some(last) = input.last_chunk::<NEON_CHUNK_SIZE>() else {
            return super::cold_prefix_len_with(input, super::$prefix_len);
          };
          let c = load_chunk(last);
          return if any_non_ascii(c) {
            (len - NEON_CHUNK_SIZE) + first_non_ascii_lane(c)
          } else {
            len
          };
        }
      }
      if len <= 2 * NEON_CHUNK_SIZE {
        let (Some(b0), Some(b1)) = (
          input.first_chunk::<NEON_CHUNK_SIZE>(),
          input.last_chunk::<NEON_CHUNK_SIZE>(),
        ) else {
          return super::cold_prefix_len_with(input, super::$prefix_len);
        };
        if !any_non_ascii(vorrq_u8(load_chunk(b0), load_chunk(b1))) {
          return len;
        }
        let c0 = load_chunk(b0);
        if any_non_ascii(c0) {
          return first_non_ascii_lane(c0);
        }
        return (len - NEON_CHUNK_SIZE) + first_non_ascii_lane(load_chunk(b1));
      }
      if len <= 4 * NEON_CHUNK_SIZE {
        let (Some(front), Some(back)) = (
          input.first_chunk::<{ 2 * NEON_CHUNK_SIZE }>(),
          input.last_chunk::<{ 2 * NEON_CHUNK_SIZE }>(),
        ) else {
          return super::cold_prefix_len_with(input, super::$prefix_len);
        };
        let (Some(b0), Some(b1), Some(b2), Some(b3)) = (
          front.first_chunk::<NEON_CHUNK_SIZE>(),
          front.last_chunk::<NEON_CHUNK_SIZE>(),
          back.first_chunk::<NEON_CHUNK_SIZE>(),
          back.last_chunk::<NEON_CHUNK_SIZE>(),
        ) else {
          return super::cold_prefix_len_with(input, super::$prefix_len);
        };
        let combined = vorrq_u8(
          vorrq_u8(load_chunk(b0), load_chunk(b1)),
          vorrq_u8(load_chunk(b2), load_chunk(b3)),
        );
        if !any_non_ascii(combined) {
          return len;
        }
        let c0 = load_chunk(b0);
        if any_non_ascii(c0) {
          return first_non_ascii_lane(c0);
        }
        let c1 = load_chunk(b1);
        if any_non_ascii(c1) {
          return NEON_CHUNK_SIZE + first_non_ascii_lane(c1);
        }
        let c2 = load_chunk(b2);
        if any_non_ascii(c2) {
          return (len - 2 * NEON_CHUNK_SIZE) + first_non_ascii_lane(c2);
        }
        return (len - NEON_CHUNK_SIZE) + first_non_ascii_lane(load_chunk(b3));
      }
      if PROBE == NEON_CHUNK_SIZE {
        skip_ascii_long::<false>(input)
      } else {
        skip_ascii_long::<true>(input)
      }
    }
  };
  ($name:ident, $prefix_len:ident, $mask:ident) => {
    #[cfg_attr(debug_assertions, inline)]
    #[cfg_attr(not(debug_assertions), inline(always))]
    #[cfg(target_feature = "neon")]
    pub(crate) fn $name(input: &[u8]) -> usize {
      skip_ascii_class!(@while input, super::$prefix_len, $mask; true)
    }
  };
  (generic_while $name:ident) => {
    #[cfg_attr(debug_assertions, inline)]
    #[cfg_attr(not(debug_assertions), inline(always))]
    #[cfg(target_feature = "neon")]
    pub(crate) fn $name<C: crate::ClassSpec>(input: &[u8]) -> usize {
      if C::TABLE.use_table(C::COST, TABLE_MIN, TABLE_MIN_UNIVERSAL) {
        let len = input.len();
        if len < NEON_CHUNK_SIZE {
          return super::prefix_len_class::<C>(input);
        }
        if TABLE_PROBE != 0 {
          let Some(head) = input.get(..TABLE_PROBE) else {
            return super::cold_prefix_len_with(input, super::prefix_len_class::<C>);
          };
          let probed = super::prefix_len_class::<C>(head);
          if probed != TABLE_PROBE {
            return probed;
          }
        }
        if TABLE_PROBE != NEON_CHUNK_SIZE {
          let Some(first) = input.first_chunk::<NEON_CHUNK_SIZE>() else {
            return super::cold_prefix_len_with(input, super::prefix_len_class::<C>);
          };
          let miss = !nibble_mask(table_mask::<C>(load_chunk(first)));
          if miss != 0 {
            return (miss.trailing_zeros() / 4) as usize;
          }
        }
        if len == NEON_CHUNK_SIZE {
          return len;
        }
        if len <= 2 * NEON_CHUNK_SIZE {
          let Some(last) = input.last_chunk::<NEON_CHUNK_SIZE>() else {
            return super::cold_prefix_len_with(input, super::prefix_len_class::<C>);
          };
          let miss = !nibble_mask(table_mask::<C>(load_chunk(last)));
          return if miss != 0 {
            (len - NEON_CHUNK_SIZE) + (miss.trailing_zeros() / 4) as usize
          } else {
            len
          };
        }

        let base_addr = input.as_ptr().addr();
        let align_off = NEON_CHUNK_SIZE - (base_addr & (NEON_CHUNK_SIZE - 1));
        let Some(aligned) = input.get(align_off..) else {
          return super::cold_prefix_len_with(input, super::prefix_len_class::<C>);
        };
        let (chunks, tail) = aligned.as_chunks::<NEON_CHUNK_SIZE>();
        if let Some((second, after_second)) = chunks.split_first() {
          let miss = !nibble_mask(table_mask::<C>(load_chunk(second)));
          if miss != 0 {
            return second.as_ptr().addr().wrapping_sub(base_addr)
              + (miss.trailing_zeros() / 4) as usize;
          }

          let (quads, rest) = after_second.as_chunks::<4>();
          for quad @ [b0, b1, b2, b3] in quads {
            let combined = vandq_u8(
              vandq_u8(
                table_mask::<C>(load_chunk(b0)),
                table_mask::<C>(load_chunk(b1)),
              ),
              vandq_u8(
                table_mask::<C>(load_chunk(b2)),
                table_mask::<C>(load_chunk(b3)),
              ),
            );
            if any_zero(combined) {
              for b in quad {
                let miss = !nibble_mask(table_mask::<C>(load_chunk(b)));
                if miss != 0 {
                  return b.as_ptr().addr().wrapping_sub(base_addr)
                    + (miss.trailing_zeros() / 4) as usize;
                }
              }
            }
          }

          for b in rest {
            let miss = !nibble_mask(table_mask::<C>(load_chunk(b)));
            if miss != 0 {
              return b.as_ptr().addr().wrapping_sub(base_addr)
                + (miss.trailing_zeros() / 4) as usize;
            }
          }
        }

        if !tail.is_empty() {
          let Some(last) = input.last_chunk::<NEON_CHUNK_SIZE>() else {
            return super::cold_prefix_len_with(input, super::prefix_len_class::<C>);
          };
          let miss = !nibble_mask(table_mask::<C>(load_chunk(last)));
          if miss != 0 {
            return (len - NEON_CHUNK_SIZE) + (miss.trailing_zeros() / 4) as usize;
          }
        }
        len
      } else {
        skip_ascii_class!(@while input, super::prefix_len_class::<C>, class_mask::<C>; C::COST <= 8)
      }
    }
  };
  (generic_until $name:ident) => {
    #[cfg_attr(debug_assertions, inline)]
    #[cfg_attr(not(debug_assertions), inline(always))]
    #[cfg(target_feature = "neon")]
    pub(crate) fn $name<C: crate::ClassSpec>(input: &[u8]) -> Option<usize> {
      if C::TABLE.use_table(C::COST, TABLE_MIN, TABLE_MIN_UNIVERSAL) {
        let len = input.len();
        if len < NEON_CHUNK_SIZE {
          return super::find_class::<C>(input);
        }
        if TABLE_PROBE != 0 {
          let Some(head) = input.get(..TABLE_PROBE) else {
            return super::cold_find_with(input, super::find_class::<C>);
          };
          if let Some(hit) = super::find_class::<C>(head) {
            return Some(hit);
          }
        }
        if TABLE_PROBE != NEON_CHUNK_SIZE {
          let Some(first) = input.first_chunk::<NEON_CHUNK_SIZE>() else {
            return super::cold_find_with(input, super::find_class::<C>);
          };
          let hit = nibble_mask(table_mask::<C>(load_chunk(first)));
          if hit != 0 {
            return Some((hit.trailing_zeros() / 4) as usize);
          }
        }
        if len == NEON_CHUNK_SIZE {
          return None;
        }
        if len <= 2 * NEON_CHUNK_SIZE {
          let Some(last) = input.last_chunk::<NEON_CHUNK_SIZE>() else {
            return super::cold_find_with(input, super::find_class::<C>);
          };
          let hit = nibble_mask(table_mask::<C>(load_chunk(last)));
          return (hit != 0).then(|| (len - NEON_CHUNK_SIZE) + (hit.trailing_zeros() / 4) as usize);
        }

        let base_addr = input.as_ptr().addr();
        let align_off = NEON_CHUNK_SIZE - (base_addr & (NEON_CHUNK_SIZE - 1));
        let Some(aligned) = input.get(align_off..) else {
          return super::cold_find_with(input, super::find_class::<C>);
        };
        let (chunks, tail) = aligned.as_chunks::<NEON_CHUNK_SIZE>();
        if let Some((second, after_second)) = chunks.split_first() {
          let hit = nibble_mask(table_mask::<C>(load_chunk(second)));
          if hit != 0 {
            return Some(
              second.as_ptr().addr().wrapping_sub(base_addr) + (hit.trailing_zeros() / 4) as usize,
            );
          }

          let (quads, rest) = after_second.as_chunks::<4>();
          for quad @ [b0, b1, b2, b3] in quads {
            let combined = vorrq_u8(
              vorrq_u8(
                table_mask::<C>(load_chunk(b0)),
                table_mask::<C>(load_chunk(b1)),
              ),
              vorrq_u8(
                table_mask::<C>(load_chunk(b2)),
                table_mask::<C>(load_chunk(b3)),
              ),
            );
            if any_nonzero(combined) {
              for b in quad {
                let hit = nibble_mask(table_mask::<C>(load_chunk(b)));
                if hit != 0 {
                  return Some(
                    b.as_ptr().addr().wrapping_sub(base_addr) + (hit.trailing_zeros() / 4) as usize,
                  );
                }
              }
            }
          }

          for b in rest {
            let hit = nibble_mask(table_mask::<C>(load_chunk(b)));
            if hit != 0 {
              return Some(
                b.as_ptr().addr().wrapping_sub(base_addr) + (hit.trailing_zeros() / 4) as usize,
              );
            }
          }
        }

        if !tail.is_empty() {
          let Some(last) = input.last_chunk::<NEON_CHUNK_SIZE>() else {
            return super::cold_find_with(input, super::find_class::<C>);
          };
          let hit = nibble_mask(table_mask::<C>(load_chunk(last)));
          if hit != 0 {
            return Some((len - NEON_CHUNK_SIZE) + (hit.trailing_zeros() / 4) as usize);
          }
        }
        None
      } else {
        skip_ascii_class!(@until input, super::find_class::<C>, class_mask::<C>; C::COST <= 8)
      }
    }
  };
  (@while $input:ident, $prefix_len:expr, $mask:expr; $unroll:expr) => {{
    let input = $input;
    let len = input.len();

    // Precondition normally enforced by the dispatcher; kept defensive so
    // the NEON helper is safe to call directly from tests or future code.
    if len < NEON_CHUNK_SIZE {
      return $prefix_len(input);
    }
    // Most lexer tokens are short. Probe scalar first so a run that ends
    // inside the probe pays only a cheap early-exit loop, not a SIMD load
    // plus mask extraction. See `CLASS_PROBE` for the length.
    if CLASS_PROBE > 0 {
      let Some(head) = input.get(..CLASS_PROBE) else {
        return super::cold_prefix_len_with(input, $prefix_len);
      };
      let probed = $prefix_len(head);
      if probed != CLASS_PROBE {
        return probed;
      }
    }

    // A probe narrower than a chunk cannot be credited against the vector
    // loop's grid, so the loop restarts at zero and re-reads the probed bytes;
    // a full-chunk probe advances `cur` by one chunk.
    let (mut cur, rem) = if CLASS_PROBE == NEON_CHUNK_SIZE {
      let Some(r) = input.get(NEON_CHUNK_SIZE..) else {
        return super::cold_prefix_len_with(input, $prefix_len);
      };
      (NEON_CHUNK_SIZE, r)
    } else {
      (0usize, input)
    };

    let unroll: bool = $unroll;
    let (chunks, _) = rem.as_chunks::<NEON_CHUNK_SIZE>();
    if !unroll {
      for b in chunks {
        let miss = !nibble_mask($mask(load_chunk(b)));
        if miss != 0 {
          return cur + (miss.trailing_zeros() / 4) as usize;
        }
        cur += NEON_CHUNK_SIZE;
      }
    } else if let Some((first_chunk, tail_chunks)) = chunks.split_first() {
      let miss = !nibble_mask($mask(load_chunk(first_chunk)));
      if miss != 0 {
        return cur + (miss.trailing_zeros() / 4) as usize;
      }
      cur += NEON_CHUNK_SIZE;

      let (quads, rest) = tail_chunks.as_chunks::<4>();
      for [b0, b1, b2, b3] in quads {
        let m0 = $mask(load_chunk(b0));
        let m1 = $mask(load_chunk(b1));
        let m2 = $mask(load_chunk(b2));
        let m3 = $mask(load_chunk(b3));
        let combined = vandq_u8(vandq_u8(m0, m1), vandq_u8(m2, m3));
        if !nibble_mask(combined) != 0 {
          let mb0 = !nibble_mask(m0);
          if mb0 != 0 {
            return cur + (mb0.trailing_zeros() / 4) as usize;
          }
          let mb1 = !nibble_mask(m1);
          if mb1 != 0 {
            return cur + NEON_CHUNK_SIZE + (mb1.trailing_zeros() / 4) as usize;
          }
          let mb2 = !nibble_mask(m2);
          if mb2 != 0 {
            return cur + 2 * NEON_CHUNK_SIZE + (mb2.trailing_zeros() / 4) as usize;
          }
          let mb3 = !nibble_mask(m3);
          return cur + 3 * NEON_CHUNK_SIZE + (mb3.trailing_zeros() / 4) as usize;
        }
        cur += 4 * NEON_CHUNK_SIZE;
      }

      for b in rest {
        let miss = !nibble_mask($mask(load_chunk(b)));
        if miss != 0 {
          return cur + (miss.trailing_zeros() / 4) as usize;
        }
        cur += NEON_CHUNK_SIZE;
      }
    }

    if cur == len {
      return len;
    }

    let overlap_start = len - NEON_CHUNK_SIZE;
    let Some(last) = input.last_chunk::<NEON_CHUNK_SIZE>() else {
      return super::cold_prefix_len_with(input, $prefix_len);
    };
    let cmp = $mask(load_chunk(last));

    let already_scanned_lanes = cur - overlap_start;
    let lane_mask = (!0u64) << (already_scanned_lanes * 4);
    let miss_bits = !nibble_mask(cmp) & lane_mask;

    if miss_bits != 0 {
      overlap_start + (miss_bits.trailing_zeros() / 4) as usize
    } else {
      len
    }
  }};
  (@until $input:ident, $find:expr, $mask:expr; $unroll:expr) => {{
    let input = $input;
    let len = input.len();
    if len < NEON_CHUNK_SIZE {
      return $find(input);
    }
    if CLASS_PROBE > 0 {
      let Some(head) = input.get(..CLASS_PROBE) else {
        return super::cold_find_with(input, $find);
      };
      if let Some(hit) = $find(head) {
        return Some(hit);
      }
    }

    let (mut cur, rem) = if CLASS_PROBE == NEON_CHUNK_SIZE {
      let Some(r) = input.get(NEON_CHUNK_SIZE..) else {
        return super::cold_find_with(input, $find);
      };
      (NEON_CHUNK_SIZE, r)
    } else {
      (0usize, input)
    };

    let unroll: bool = $unroll;
    let (chunks, _) = rem.as_chunks::<NEON_CHUNK_SIZE>();
    if !unroll {
      for b in chunks {
        let hit = nibble_mask($mask(load_chunk(b)));
        if hit != 0 {
          return Some(cur + (hit.trailing_zeros() / 4) as usize);
        }
        cur += NEON_CHUNK_SIZE;
      }
    } else if let Some((first_chunk, tail_chunks)) = chunks.split_first() {
      let hit = nibble_mask($mask(load_chunk(first_chunk)));
      if hit != 0 {
        return Some(cur + (hit.trailing_zeros() / 4) as usize);
      }
      cur += NEON_CHUNK_SIZE;

      let (quads, rest) = tail_chunks.as_chunks::<4>();
      for [b0, b1, b2, b3] in quads {
        let m0 = $mask(load_chunk(b0));
        let m1 = $mask(load_chunk(b1));
        let m2 = $mask(load_chunk(b2));
        let m3 = $mask(load_chunk(b3));
        let combined = vorrq_u8(vorrq_u8(m0, m1), vorrq_u8(m2, m3));
        if nibble_mask(combined) != 0 {
          let h0 = nibble_mask(m0);
          if h0 != 0 {
            return Some(cur + (h0.trailing_zeros() / 4) as usize);
          }
          let h1 = nibble_mask(m1);
          if h1 != 0 {
            return Some(cur + NEON_CHUNK_SIZE + (h1.trailing_zeros() / 4) as usize);
          }
          let h2 = nibble_mask(m2);
          if h2 != 0 {
            return Some(cur + 2 * NEON_CHUNK_SIZE + (h2.trailing_zeros() / 4) as usize);
          }
          let h3 = nibble_mask(m3);
          return Some(cur + 3 * NEON_CHUNK_SIZE + (h3.trailing_zeros() / 4) as usize);
        }
        cur += 4 * NEON_CHUNK_SIZE;
      }

      for b in rest {
        let hit = nibble_mask($mask(load_chunk(b)));
        if hit != 0 {
          return Some(cur + (hit.trailing_zeros() / 4) as usize);
        }
        cur += NEON_CHUNK_SIZE;
      }
    }

    if cur == len {
      return None;
    }

    let overlap_start = len - NEON_CHUNK_SIZE;
    let Some(last) = input.last_chunk::<NEON_CHUNK_SIZE>() else {
      return super::cold_find_with(input, $find);
    };
    let already = cur - overlap_start;
    let hit = nibble_mask($mask(load_chunk(last))) & ((!0u64) << (already * 4));
    if hit != 0 {
      Some(overlap_start + (hit.trailing_zeros() / 4) as usize)
    } else {
      None
    }
  }};
}

/// Lanes whose byte is in `C`'s class are `0xFF`, via `vqtbl1q_u8` /
/// `vqtbl2q_u8` and single-op `vtstq_u8`.
#[inline(always)]
#[cfg(target_feature = "neon")]
fn table_mask<C: crate::ClassSpec>(chunk: uint8x16_t) -> uint8x16_t {
  let lo_idx = vandq_u8(chunk, vdupq_n_u8(0x0F));
  let hi_idx = vshrq_n_u8::<4>(chunk);
  match C::TABLE.form {
    TableForm::Rectangles => {
      let lo_tbl = load_table(&C::TABLE.lo);
      let hi_tbl = load_table(&C::TABLE.hi);
      let lo_bits = vqtbl1q_u8(lo_tbl, lo_idx);
      let hi_bits = vqtbl1q_u8(hi_tbl, hi_idx);
      vtstq_u8(lo_bits, hi_bits)
    }
    TableForm::Universal => {
      let tbl2 = uint8x16x2_t(load_table(&C::TABLE.lo), load_table(&C::TABLE.hi));
      let bit_tbl = load_table(&UNIVERSAL_BIT_MASK);
      let idx = vorrq_u8(lo_idx, vandq_u8(vshrq_n_u8::<3>(chunk), vdupq_n_u8(0x10)));
      let col_bits = vqtbl2q_u8(tbl2, idx);
      let bit_mask = vqtbl1q_u8(bit_tbl, hi_idx);
      vtstq_u8(col_bits, bit_mask)
    }
  }
}

/// Lanes whose byte is in `C`'s class are all-ones: one compare per single
/// byte and one range test per range. `C::CLASS` is a constant here, so both
/// loops unroll and every splat folds.
#[inline(always)]
#[cfg(target_feature = "neon")]
fn class_mask<C: crate::ClassSpec>(chunk: uint8x16_t) -> uint8x16_t {
  let class = C::CLASS;
  let mut acc = vdupq_n_u8(0);
  for &byte in class.bytes() {
    acc = vorrq_u8(acc, vceqq_u8(chunk, vdupq_n_u8(byte)));
  }
  for &(lo, hi) in class.ranges() {
    acc = vorrq_u8(acc, range_mask(chunk, lo, hi));
  }
  acc
}

/// Lanes whose byte is in `C`'s class are `0xFF`, by the nibble tables or by
/// compares, as the bars above say. For [`crate::mask`], which gives every lane
/// a weight.
#[inline(always)]
pub(crate) fn members<C: crate::ClassSpec>(chunk: uint8x16_t) -> uint8x16_t {
  if C::TABLE.use_table(C::COST, TABLE_MIN, TABLE_MIN_UNIVERSAL) {
    // LLVM would merge the table's bit test with the weights and make three
    // instructions of two.
    opaque(table_mask::<C>(chunk))
  } else {
    class_mask::<C>(chunk)
  }
}

// The generic class kernels: `skip_while_class` and `skip_until_class`.
skip_ascii_class!(generic_while skip_while_class);
skip_ascii_class!(generic_until skip_until_class);

skip_ascii_class!(skip_binary, prefix_len_binary, binary_mask);
skip_ascii_class!(skip_digits, prefix_len_digits, digit_mask);
skip_ascii_class!(skip_hex_digits, prefix_len_hex_digits, hex_digit_mask);
skip_ascii_class!(skip_octal_digits, prefix_len_octal_digits, octal_digit_mask);
skip_ascii_class!(skip_whitespace, prefix_len_whitespace, whitespace_mask);
skip_ascii_class!(skip_alpha, prefix_len_alpha, alpha_mask);
skip_ascii_class!(
  skip_alphanumeric,
  prefix_len_alphanumeric,
  alphanumeric_mask
);
skip_ascii_class!(skip_ident_start, prefix_len_ident_start, ident_start_mask);
skip_ascii_class!(skip_ident, prefix_len_ident, ident_mask);
skip_ascii_class!(skip_lower, prefix_len_lower, lower_mask);
skip_ascii_class!(skip_upper, prefix_len_upper, upper_mask);
skip_ascii_class!(skip_ascii, prefix_len_ascii);
skip_ascii_class!(skip_non_ascii, prefix_len_non_ascii, non_ascii_mask);
skip_ascii_class!(
  skip_ascii_graphic,
  prefix_len_ascii_graphic,
  ascii_graphic_mask
);
skip_ascii_class!(
  skip_ascii_control,
  prefix_len_ascii_control,
  ascii_control_mask
);

#[cfg_attr(debug_assertions, inline)]
#[cfg_attr(not(debug_assertions), inline(always))]
#[cfg(target_feature = "neon")]
pub(crate) fn count_matches<Nd>(input: &[u8], needles: Nd) -> usize
where
  Nd: Needles,
{
  let len = input.len();
  if len < NEON_CHUNK_SIZE {
    return input
      .iter()
      .filter(|&&b| needles.tail_find(core::slice::from_ref(&b)).is_some())
      .count();
  }
  let mut count = 0usize;
  let mut cur = 0usize;

  // The needle set, read once for every chunk this call scans.
  let set = NeedleSet::of(&needles);
  let (chunks, _) = input.as_chunks::<NEON_CHUNK_SIZE>();
  let (quads, rest) = chunks.as_chunks::<4>();
  for [b0, b1, b2, b3] in quads {
    let c0 = nibble_mask(eq_any_mask_neon(set, load_chunk(b0))).count_ones();
    let c1 = nibble_mask(eq_any_mask_neon(set, load_chunk(b1))).count_ones();
    let c2 = nibble_mask(eq_any_mask_neon(set, load_chunk(b2))).count_ones();
    let c3 = nibble_mask(eq_any_mask_neon(set, load_chunk(b3))).count_ones();
    count += ((c0 + c1 + c2 + c3) / 4) as usize;
    cur += 4 * NEON_CHUNK_SIZE;
  }

  for b in rest {
    let cmp = eq_any_mask_neon(set, load_chunk(b));
    count += (nibble_mask(cmp).count_ones() / 4) as usize;
    cur += NEON_CHUNK_SIZE;
  }

  if cur < len {
    let overlap_start = len - NEON_CHUNK_SIZE;
    let Some(last) = input.last_chunk::<NEON_CHUNK_SIZE>() else {
      return super::cold_count_matches(input, &needles);
    };
    let cmp = eq_any_mask_neon(set, load_chunk(last));
    let already = cur - overlap_start;
    let lane_mask = (!0u64) << (already * 4);
    count += (nibble_mask(cmp) & lane_mask).count_ones() as usize / 4;
  }

  count
}

#[cfg_attr(debug_assertions, inline)]
#[cfg_attr(not(debug_assertions), inline(always))]
#[cfg(target_feature = "neon")]
pub(crate) fn find_last<Nd>(input: &[u8], needles: Nd) -> Option<usize>
where
  Nd: Needles,
{
  let len = input.len();
  if len < NEON_CHUNK_SIZE {
    let mut last = None;
    for (i, &b) in input.iter().enumerate() {
      if needles.tail_find(core::slice::from_ref(&b)).is_some() {
        last = Some(i);
      }
    }
    return last;
  }
  let mut last: Option<usize> = None;
  let mut cur = 0usize;

  // The needle set, read once for every chunk this call scans.
  let set = NeedleSet::of(&needles);
  let (chunks, _) = input.as_chunks::<NEON_CHUNK_SIZE>();
  let (quads, rest) = chunks.as_chunks::<4>();
  for [b0, b1, b2, b3] in quads {
    let m0 = eq_any_mask_neon(set, load_chunk(b0));
    let m1 = eq_any_mask_neon(set, load_chunk(b1));
    let m2 = eq_any_mask_neon(set, load_chunk(b2));
    let m3 = eq_any_mask_neon(set, load_chunk(b3));
    if any_nonzero(vorrq_u8(vorrq_u8(m0, m1), vorrq_u8(m2, m3))) {
      let k3 = nibble_mask(m3);
      if k3 != 0 {
        last = Some(cur + 3 * NEON_CHUNK_SIZE + (15 - k3.leading_zeros() / 4) as usize);
      } else {
        let k2 = nibble_mask(m2);
        if k2 != 0 {
          last = Some(cur + 2 * NEON_CHUNK_SIZE + (15 - k2.leading_zeros() / 4) as usize);
        } else {
          let k1 = nibble_mask(m1);
          if k1 != 0 {
            last = Some(cur + NEON_CHUNK_SIZE + (15 - k1.leading_zeros() / 4) as usize);
          } else {
            let k0 = nibble_mask(m0);
            if k0 != 0 {
              last = Some(cur + (15 - k0.leading_zeros() / 4) as usize);
            }
          }
        }
      }
    }
    cur += 4 * NEON_CHUNK_SIZE;
  }

  for b in rest {
    let bits = nibble_mask(eq_any_mask_neon(set, load_chunk(b)));
    if bits != 0 {
      last = Some(cur + (15 - bits.leading_zeros() / 4) as usize);
    }
    cur += NEON_CHUNK_SIZE;
  }

  if cur < len {
    let overlap_start = len - NEON_CHUNK_SIZE;
    let Some(last_chunk) = input.last_chunk::<NEON_CHUNK_SIZE>() else {
      return super::cold_find_last(input, &needles);
    };
    let already = cur - overlap_start;
    let lane_mask = (!0u64) << (already * 4);
    let bits = nibble_mask(eq_any_mask_neon(set, load_chunk(last_chunk))) & lane_mask;
    if bits != 0 {
      last = Some(overlap_start + (15 - bits.leading_zeros() / 4) as usize);
    }
  }

  last
}

#[cfg_attr(debug_assertions, inline)]
#[cfg_attr(not(debug_assertions), inline(always))]
#[cfg(target_feature = "neon")]
pub(crate) fn skip_until<Nd>(input: &[u8], needles: Nd) -> Option<usize>
where
  Nd: Needles,
{
  let len = input.len();

  // Precondition normally enforced by the dispatcher; kept as a defensive
  // fallback so this function is also safe to call directly.
  if len < NEON_CHUNK_SIZE {
    return needles.tail_find(input);
  }
  let set = NeedleSet::of(&needles);
  let probe = if set.bytes().len() > 8 {
    LARGE_NEEDLE_PROBE
  } else if crate::needles::fixed_count(&needles) {
    NEEDLE_PROBE
  } else {
    SHORT_NEEDLE_PROBE
  };
  if probe != 0 {
    let Some(head) = input.get(..probe) else {
      return super::cold_tail_find(input, &needles);
    };
    if let Some(hit) = crate::needles::probe_find(&needles, head) {
      return Some(hit);
    }
  }

  if probe != NEON_CHUNK_SIZE {
    let Some(first) = input.first_chunk::<NEON_CHUNK_SIZE>() else {
      return super::cold_tail_find(input, &needles);
    };
    let bits = nibble_mask(eq_any_mask_neon(set, load_chunk(first)));
    if bits != 0 {
      return Some((bits.trailing_zeros() / 4) as usize);
    }
  }
  if len == NEON_CHUNK_SIZE {
    return None;
  }
  if len <= 2 * NEON_CHUNK_SIZE {
    let Some(last) = input.last_chunk::<NEON_CHUNK_SIZE>() else {
      return super::cold_tail_find(input, &needles);
    };
    let bits = nibble_mask(eq_any_mask_neon(set, load_chunk(last)));
    return (bits != 0).then(|| (len - NEON_CHUNK_SIZE) + (bits.trailing_zeros() / 4) as usize);
  }

  let base_addr = input.as_ptr().addr();
  // Above 8 underlying needles, each chunk runs a linear compare chain; scan
  // one chunk at a time so early hits do not pay extra full reductions.
  if set.bytes().len() > 8 {
    let Some(rem) = input.get(NEON_CHUNK_SIZE..) else {
      return super::cold_tail_find(input, &needles);
    };
    let (chunks, tail) = rem.as_chunks::<NEON_CHUNK_SIZE>();
    for b in chunks {
      let bits = nibble_mask(eq_any_mask_neon(set, load_chunk(b)));
      if bits != 0 {
        return Some(
          b.as_ptr().addr().wrapping_sub(base_addr) + (bits.trailing_zeros() / 4) as usize,
        );
      }
    }
    if !tail.is_empty() {
      let Some(last) = input.last_chunk::<NEON_CHUNK_SIZE>() else {
        return super::cold_tail_find(input, &needles);
      };
      let bits = nibble_mask(eq_any_mask_neon(set, load_chunk(last)));
      if bits != 0 {
        return Some((len - NEON_CHUNK_SIZE) + (bits.trailing_zeros() / 4) as usize);
      }
    }
    return None;
  }

  let align_off = NEON_CHUNK_SIZE - (base_addr & (NEON_CHUNK_SIZE - 1));
  let Some(aligned) = input.get(align_off..) else {
    return super::cold_tail_find(input, &needles);
  };
  let (chunks, tail) = aligned.as_chunks::<NEON_CHUNK_SIZE>();
  if let Some((second, after_second)) = chunks.split_first() {
    let bits = nibble_mask(eq_any_mask_neon(set, load_chunk(second)));
    if bits != 0 {
      return Some(
        second.as_ptr().addr().wrapping_sub(base_addr) + (bits.trailing_zeros() / 4) as usize,
      );
    }

    let (quads, rest) = after_second.as_chunks::<4>();
    for quad @ [b0, b1, b2, b3] in quads {
      let combined = vorrq_u8(
        vorrq_u8(
          eq_any_mask_neon(set, load_chunk(b0)),
          eq_any_mask_neon(set, load_chunk(b1)),
        ),
        vorrq_u8(
          eq_any_mask_neon(set, load_chunk(b2)),
          eq_any_mask_neon(set, load_chunk(b3)),
        ),
      );
      if any_nonzero(combined) {
        for b in quad {
          let bits = nibble_mask(eq_any_mask_neon(set, load_chunk(b)));
          if bits != 0 {
            return Some(
              b.as_ptr().addr().wrapping_sub(base_addr) + (bits.trailing_zeros() / 4) as usize,
            );
          }
        }
      }
    }

    for b in rest {
      let bits = nibble_mask(eq_any_mask_neon(set, load_chunk(b)));
      if bits != 0 {
        return Some(
          b.as_ptr().addr().wrapping_sub(base_addr) + (bits.trailing_zeros() / 4) as usize,
        );
      }
    }
  }

  if !tail.is_empty() {
    let Some(last) = input.last_chunk::<NEON_CHUNK_SIZE>() else {
      return super::cold_tail_find(input, &needles);
    };
    let bits = nibble_mask(eq_any_mask_neon(set, load_chunk(last)));
    if bits != 0 {
      return Some((len - NEON_CHUNK_SIZE) + (bits.trailing_zeros() / 4) as usize);
    }
  }
  None
}

#[cfg_attr(debug_assertions, inline)]
#[cfg_attr(not(debug_assertions), inline(always))]
#[cfg(target_feature = "neon")]
pub(crate) fn skip_while<const HEAD_PROBED: bool, Nd>(input: &[u8], needles: Nd) -> usize
where
  Nd: Needles,
{
  let len = input.len();

  // Precondition normally enforced by the dispatcher; kept as a defensive
  // fallback so this function is also safe to call directly.
  if len < NEON_CHUNK_SIZE {
    return needles.prefix_len(input);
  }
  let set = NeedleSet::of(&needles);
  let probe = if set.bytes().len() > 8 {
    LARGE_NEEDLE_PROBE
  } else {
    SHORT_NEEDLE_PROBE
  };
  let pre_probed = if HEAD_PROBED && super::NEEDLE_PROBE_OVERRIDE.is_none() {
    8usize
  } else {
    0usize
  };
  if probe > pre_probed {
    let Some(head) = input.get(pre_probed..probe) else {
      return super::cold_prefix_len(input, &needles);
    };
    let first_chunk_len = needles.prefix_len(head);
    if first_chunk_len != probe - pre_probed {
      return pre_probed + first_chunk_len;
    }
  }

  let (base_off, scan) = if probe == NEON_CHUNK_SIZE {
    if len == NEON_CHUNK_SIZE {
      return len;
    }
    if len <= 2 * NEON_CHUNK_SIZE {
      let Some(last) = input.last_chunk::<NEON_CHUNK_SIZE>() else {
        return super::cold_prefix_len(input, &needles);
      };
      let miss = !nibble_mask(eq_any_mask_neon(set, load_chunk(last)));
      return if miss != 0 {
        (len - NEON_CHUNK_SIZE) + (miss.trailing_zeros() / 4) as usize
      } else {
        len
      };
    }
    (0usize, input)
  } else if probe > 0 {
    if len < NEON_CHUNK_SIZE + probe {
      let Some(last) = input.last_chunk::<NEON_CHUNK_SIZE>() else {
        return super::cold_prefix_len(input, &needles);
      };
      let miss = !nibble_mask(eq_any_mask_neon(set, load_chunk(last)));
      return if miss != 0 {
        (len - NEON_CHUNK_SIZE) + (miss.trailing_zeros() / 4) as usize
      } else {
        len
      };
    }
    let Some(body) = input.get(probe..) else {
      return super::cold_prefix_len(input, &needles);
    };
    (probe, body)
  } else {
    (0usize, input)
  };
  let scan_len = scan.len();
  if probe != NEON_CHUNK_SIZE {
    let Some(first) = scan.first_chunk::<NEON_CHUNK_SIZE>() else {
      return super::cold_prefix_len(input, &needles);
    };
    let miss = !nibble_mask(eq_any_mask_neon(set, load_chunk(first)));
    if miss != 0 {
      return base_off + (miss.trailing_zeros() / 4) as usize;
    }
    if scan_len == NEON_CHUNK_SIZE {
      return len;
    }
    if scan_len <= 2 * NEON_CHUNK_SIZE {
      let Some(last) = scan.last_chunk::<NEON_CHUNK_SIZE>() else {
        return super::cold_prefix_len(input, &needles);
      };
      let miss = !nibble_mask(eq_any_mask_neon(set, load_chunk(last)));
      return if miss != 0 {
        (len - NEON_CHUNK_SIZE) + (miss.trailing_zeros() / 4) as usize
      } else {
        len
      };
    }
  }

  let base_addr = input.as_ptr().addr();
  let scan_addr = scan.as_ptr().addr();
  // Above 8 underlying needles, each chunk runs a linear compare chain; scan
  // one chunk at a time so early exits do not pay extra full reductions.
  if set.bytes().len() > 8 {
    let Some(rem) = scan.get(NEON_CHUNK_SIZE..) else {
      return super::cold_prefix_len(input, &needles);
    };
    let (chunks, tail) = rem.as_chunks::<NEON_CHUNK_SIZE>();
    for b in chunks {
      let miss = !nibble_mask(eq_any_mask_neon(set, load_chunk(b)));
      if miss != 0 {
        return b.as_ptr().addr().wrapping_sub(base_addr) + (miss.trailing_zeros() / 4) as usize;
      }
    }
    if !tail.is_empty() {
      let Some(last) = input.last_chunk::<NEON_CHUNK_SIZE>() else {
        return super::cold_prefix_len(input, &needles);
      };
      let miss = !nibble_mask(eq_any_mask_neon(set, load_chunk(last)));
      if miss != 0 {
        return (len - NEON_CHUNK_SIZE) + (miss.trailing_zeros() / 4) as usize;
      }
    }
    return len;
  }

  let align_off = NEON_CHUNK_SIZE - (scan_addr & (NEON_CHUNK_SIZE - 1));
  let Some(aligned) = scan.get(align_off..) else {
    return super::cold_prefix_len(input, &needles);
  };
  let (chunks, tail) = aligned.as_chunks::<NEON_CHUNK_SIZE>();
  if let Some((second, after_second)) = chunks.split_first() {
    let miss = !nibble_mask(eq_any_mask_neon(set, load_chunk(second)));
    if miss != 0 {
      return second.as_ptr().addr().wrapping_sub(base_addr) + (miss.trailing_zeros() / 4) as usize;
    }

    let (quads, rest) = after_second.as_chunks::<4>();
    for quad @ [b0, b1, b2, b3] in quads {
      let combined = vandq_u8(
        vandq_u8(
          eq_any_mask_neon(set, load_chunk(b0)),
          eq_any_mask_neon(set, load_chunk(b1)),
        ),
        vandq_u8(
          eq_any_mask_neon(set, load_chunk(b2)),
          eq_any_mask_neon(set, load_chunk(b3)),
        ),
      );
      if any_zero(combined) {
        for b in quad {
          let miss = !nibble_mask(eq_any_mask_neon(set, load_chunk(b)));
          if miss != 0 {
            return b.as_ptr().addr().wrapping_sub(base_addr)
              + (miss.trailing_zeros() / 4) as usize;
          }
        }
      }
    }

    for b in rest {
      let miss = !nibble_mask(eq_any_mask_neon(set, load_chunk(b)));
      if miss != 0 {
        return b.as_ptr().addr().wrapping_sub(base_addr) + (miss.trailing_zeros() / 4) as usize;
      }
    }
  }

  if !tail.is_empty() {
    let Some(last) = input.last_chunk::<NEON_CHUNK_SIZE>() else {
      return super::cold_prefix_len(input, &needles);
    };
    let miss = !nibble_mask(eq_any_mask_neon(set, load_chunk(last)));
    if miss != 0 {
      return (len - NEON_CHUNK_SIZE) + (miss.trailing_zeros() / 4) as usize;
    }
  }
  len
}

/// Finds the lowest index `i` with `i + 1 < input.len()` such that
/// `input[i] == first && input[i + 1] == second`.
#[cfg_attr(debug_assertions, inline)]
#[cfg_attr(not(debug_assertions), inline(always))]
#[cfg(target_feature = "neon")]
pub(crate) fn skip_until_pair(input: &[u8], first: u8, second: u8) -> Option<usize> {
  let len = input.len();
  if len <= NEON_CHUNK_SIZE {
    return super::scalar_skip_until_pair(input, first, second);
  }
  let n = len - 1;
  let (Some(a), Some(b)) = (input.get(..n), input.get(1..)) else {
    return super::cold_find_pair(input, first, second);
  };
  let s0 = vdupq_n_u8(first);
  let s1 = vdupq_n_u8(second);

  let (Some(a_first), Some(b_first)) = (
    a.first_chunk::<NEON_CHUNK_SIZE>(),
    b.first_chunk::<NEON_CHUNK_SIZE>(),
  ) else {
    return super::cold_find_pair(input, first, second);
  };
  let bits = nibble_mask(vandq_u8(
    vceqq_u8(load_chunk(a_first), s0),
    vceqq_u8(load_chunk(b_first), s1),
  ));
  if bits != 0 {
    return Some((bits.trailing_zeros() >> 2) as usize);
  }
  if n == NEON_CHUNK_SIZE {
    return None;
  }
  if n <= 2 * NEON_CHUNK_SIZE {
    let (Some(a_last), Some(b_last)) = (
      a.last_chunk::<NEON_CHUNK_SIZE>(),
      b.last_chunk::<NEON_CHUNK_SIZE>(),
    ) else {
      return super::cold_find_pair(input, first, second);
    };
    let bits = nibble_mask(vandq_u8(
      vceqq_u8(load_chunk(a_last), s0),
      vceqq_u8(load_chunk(b_last), s1),
    ));
    return if bits != 0 {
      Some((n - NEON_CHUNK_SIZE) + (bits.trailing_zeros() >> 2) as usize)
    } else {
      None
    };
  }

  let base_addr = input.as_ptr().addr();
  let align_off = NEON_CHUNK_SIZE - (base_addr & (NEON_CHUNK_SIZE - 1));
  let (Some(a_aligned), Some(b_aligned)) = (a.get(align_off..), b.get(align_off..)) else {
    return super::cold_find_pair(input, first, second);
  };
  let (a_chunks, a_tail) = a_aligned.as_chunks::<NEON_CHUNK_SIZE>();
  let (b_chunks, _) = b_aligned.as_chunks::<NEON_CHUNK_SIZE>();
  let (a_quads, a_rem) = a_chunks.as_chunks::<4>();
  let (b_quads, b_rem) = b_chunks.as_chunks::<4>();
  for ([a0, a1, a2, a3], [b0, b1, b2, b3]) in a_quads.iter().zip(b_quads.iter()) {
    let m0 = vandq_u8(vceqq_u8(load_chunk(a0), s0), vceqq_u8(load_chunk(b0), s1));
    let m1 = vandq_u8(vceqq_u8(load_chunk(a1), s0), vceqq_u8(load_chunk(b1), s1));
    let m2 = vandq_u8(vceqq_u8(load_chunk(a2), s0), vceqq_u8(load_chunk(b2), s1));
    let m3 = vandq_u8(vceqq_u8(load_chunk(a3), s0), vceqq_u8(load_chunk(b3), s1));
    if any_nonzero(vorrq_u8(vorrq_u8(m0, m1), vorrq_u8(m2, m3))) {
      let k0 = nibble_mask(m0);
      if k0 != 0 {
        return Some(
          a0.as_ptr().addr().wrapping_sub(base_addr) + (k0.trailing_zeros() >> 2) as usize,
        );
      }
      let k1 = nibble_mask(m1);
      if k1 != 0 {
        return Some(
          a1.as_ptr().addr().wrapping_sub(base_addr) + (k1.trailing_zeros() >> 2) as usize,
        );
      }
      let k2 = nibble_mask(m2);
      if k2 != 0 {
        return Some(
          a2.as_ptr().addr().wrapping_sub(base_addr) + (k2.trailing_zeros() >> 2) as usize,
        );
      }
      let k3 = nibble_mask(m3);
      return Some(
        a3.as_ptr().addr().wrapping_sub(base_addr) + (k3.trailing_zeros() >> 2) as usize,
      );
    }
  }

  for (ac, bc) in a_rem.iter().zip(b_rem.iter()) {
    let bits = nibble_mask(vandq_u8(
      vceqq_u8(load_chunk(ac), s0),
      vceqq_u8(load_chunk(bc), s1),
    ));
    if bits != 0 {
      return Some(
        ac.as_ptr().addr().wrapping_sub(base_addr) + (bits.trailing_zeros() >> 2) as usize,
      );
    }
  }

  if !a_tail.is_empty() {
    let (Some(a_last), Some(b_last)) = (
      a.last_chunk::<NEON_CHUNK_SIZE>(),
      b.last_chunk::<NEON_CHUNK_SIZE>(),
    ) else {
      return super::cold_find_pair(input, first, second);
    };
    let bits = nibble_mask(vandq_u8(
      vceqq_u8(load_chunk(a_last), s0),
      vceqq_u8(load_chunk(b_last), s1),
    ));
    if bits != 0 {
      return Some((n - NEON_CHUNK_SIZE) + (bits.trailing_zeros() >> 2) as usize);
    }
  }
  None
}

#[cfg(test)]
#[cfg(target_feature = "neon")]
mod tests {
  use super::*;

  // These tests call the NEON helpers directly with inputs shorter than
  // NEON_CHUNK_SIZE (16 bytes) to exercise the defensive short-input guards
  // that the public dispatcher never triggers.

  #[test]
  fn skip_binary_short_input_defensive() {
    assert_eq!(skip_binary(b""), 0);
    assert_eq!(skip_binary(b"010"), 3);
    assert_eq!(skip_binary(b"012"), 2);
  }

  #[test]
  fn skip_until_short_input_defensive() {
    let hit = skip_until(b"aaa", *b"ab");
    assert_eq!(hit, Some(0));
    let miss = skip_until(b"zzz", *b"ab");
    assert_eq!(miss, None);
  }

  #[test]
  fn skip_while_short_input_defensive() {
    let r = skip_while(b"aabz", *b"ab");
    assert_eq!(r, 3);
    let r = skip_while(b"zzz", *b"ab");
    assert_eq!(r, 0);
  }

  #[test]
  fn skip_field_content_short_input_defensive() {
    assert_eq!(skip_field_content(b""), 0);
    assert_eq!(skip_field_content(b"a\t ~\x80\xff"), 6);
    assert_eq!(skip_field_content(b"ok\r\n"), 2);
    assert_eq!(skip_field_content(b"ok\x7f!"), 2);
    assert_eq!(skip_field_content(b"\x00ok"), 0);
  }

  #[test]
  fn skip_until_pair_short_input_defensive() {
    assert_eq!(skip_until_pair(b"", b'\r', b'\n'), None);
    assert_eq!(skip_until_pair(b"\r", b'\r', b'\n'), None);
    assert_eq!(skip_until_pair(b"\r\n", b'\r', b'\n'), Some(0));
    assert_eq!(skip_until_pair(b"0123456789\r\n", b'\r', b'\n'), Some(10));
    assert_eq!(skip_until_pair(b"0123456789abcdef", b'\r', b'\n'), None);
  }

  #[test]
  fn field_content_bad_mask_all_256_bytes() {
    let is_valid = |b: u8| matches!(b, b'\t' | 0x20..=0x7E | 0x80..=0xFF);
    for block in 0..16usize {
      let chunk: [u8; 16] = core::array::from_fn(|lane| (block * 16 + lane) as u8);
      let mask = nibble_mask(field_content_bad_mask(load_chunk(&chunk)));
      for (lane, &b) in chunk.iter().enumerate() {
        let nibble = (mask >> (lane * 4)) & 0xF;
        let expected = if is_valid(b) { 0x0 } else { 0xF };
        assert_eq!(nibble, expected, "byte 0x{b:02x} in lane {lane}");
      }
    }
  }
}
