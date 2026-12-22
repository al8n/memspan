//! Contenders and SIMD opponent kernels (`memspan`, `memchr`, `fulmar`, `fearless_simd`).

use std::hint::black_box;

use fearless_simd::{Level, Simd, SimdBase, SimdFrom, SimdMask, u8x16};
use memspan::{
  Class, ClassSpec, Scanner, Tier, TierKind, WithTier, skip_ascii_with, skip_field_content_with,
  skip_tchar_with, skip_until_or_non_ascii_with, skip_until_with, skip_while_class_with,
  skip_while_with,
};

use crate::{
  fulmar_loops,
  workloads::{
    COMMENT_NEWLINE_NEEDLES, DELIMS, GRAPHQL_NEEDLES, HeaderBlockData, HeaderField, InputData,
    PRETTY_JSON_NEEDLES, QUOTE_OR_ESCAPE_NEEDLES, SPACES_NEEDLES, Shape, WorkloadId,
  },
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AskedTier {
  Scalar,
  Sse2,
  Avx2,
  Native,
  Neon,
}

impl AskedTier {
  pub const fn name(self) -> &'static str {
    match self {
      AskedTier::Scalar => "scalar",
      AskedTier::Sse2 => "sse2",
      AskedTier::Avx2 => "avx2",
      AskedTier::Native => "native",
      AskedTier::Neon => "neon",
    }
  }

  pub fn parse(s: &str) -> Result<Self, String> {
    match s {
      "scalar" => Ok(AskedTier::Scalar),
      "sse2" => Ok(AskedTier::Sse2),
      "avx2" => Ok(AskedTier::Avx2),
      "native" => Ok(AskedTier::Native),
      "neon" => Ok(AskedTier::Neon),
      _ => Err(format!("unknown tier `{s}`")),
    }
  }

  pub fn resolve_memspan(self) -> Tier {
    match self {
      AskedTier::Scalar => Tier::scalar(),
      AskedTier::Sse2 => Tier::current().at_most(TierKind::Sse2),
      AskedTier::Avx2 => Tier::current().at_most(TierKind::Avx2),
      AskedTier::Native | AskedTier::Neon => Tier::current(),
    }
  }
}

pub fn tier_kind_name(kind: TierKind) -> &'static str {
  match kind {
    TierKind::Scalar => "scalar",
    TierKind::Sse2 => "sse2",
    TierKind::Avx2 => "avx2",
    TierKind::Avx512 => "avx512",
    TierKind::Neon => "neon",
    TierKind::Simd128 => "simd128",
    _ => "unknown",
  }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContenderKind {
  Pinned,
  Dispatched,
}

impl ContenderKind {
  pub const fn name(self) -> &'static str {
    match self {
      ContenderKind::Pinned => "pinned",
      ContenderKind::Dispatched => "dispatched",
    }
  }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContenderId {
  Memspan,
  Memspan2,
  MemchrArch,
  MemchrDispatched,
  Fulmar,
  FearlessSimd,
  FromUtf8,
  IsAscii,
}

impl ContenderId {
  pub const fn name(self) -> &'static str {
    match self {
      ContenderId::Memspan => "memspan",
      ContenderId::Memspan2 => "memspan#2",
      ContenderId::MemchrArch => "memchr_arch",
      ContenderId::MemchrDispatched => "memchr",
      ContenderId::Fulmar => "fulmar",
      ContenderId::FearlessSimd => "fearless_simd",
      ContenderId::FromUtf8 => "from_utf8",
      ContenderId::IsAscii => "is_ascii",
    }
  }

  pub const fn kind(self) -> ContenderKind {
    match self {
      ContenderId::MemchrDispatched => ContenderKind::Dispatched,
      _ => ContenderKind::Pinned,
    }
  }
}

pub fn contenders_for(workload: WorkloadId) -> &'static [ContenderId] {
  match workload {
    WorkloadId::Delim(1..=3) => &[
      ContenderId::Memspan,
      ContenderId::Memspan2,
      ContenderId::MemchrArch,
      ContenderId::MemchrDispatched,
    ],
    WorkloadId::Delim(4..=8)
    | WorkloadId::Tchar
    | WorkloadId::FieldContent
    | WorkloadId::DispatchDelim(4..=8)
    | WorkloadId::DispatchTchar
    | WorkloadId::DispatchFieldContent => &[
      ContenderId::Memspan,
      ContenderId::Memspan2,
      ContenderId::Fulmar,
      ContenderId::FearlessSimd,
    ],
    WorkloadId::Ascii
    | WorkloadId::UntilOrNonAscii
    | WorkloadId::DispatchAscii
    | WorkloadId::DispatchUntilOrNonAscii => &[
      ContenderId::Memspan,
      ContenderId::Memspan2,
      ContenderId::FromUtf8,
      ContenderId::IsAscii,
    ],
    WorkloadId::GraphqlIgnored
    | WorkloadId::QuoteOrEscape
    | WorkloadId::CommentNewline
    | WorkloadId::Spaces
    | WorkloadId::PrettyJson
    | WorkloadId::Boundary3Bytes
    | WorkloadId::Boundary4Bytes
    | WorkloadId::Boundary2Ranges
    | WorkloadId::Boundary1Byte1Range
    | WorkloadId::BoundaryUniversal9 => &[ContenderId::Memspan, ContenderId::Memspan2],
    WorkloadId::Delim(_) | WorkloadId::DispatchDelim(_) => unreachable!(),
  }
}

// ── fearless_simd nibble tables for RFC 9110 tchar & field-content ───────────

const fn build_tchar_tables() -> ([u8; 16], [u8; 16]) {
  let mut lo = [0u8; 16];
  let mut hi = [0u8; 16];
  // Rows 2..=7 represent high nibbles 2..=7; bit (r - 2) marks row r.
  let mut b = 0u16;
  while b < 256 {
    let byte = b as u8;
    if fulmar_loops::is_token_byte(byte) {
      let row = (byte >> 4) as usize;
      let col = (byte & 0x0F) as usize;
      let bit = 1u8 << (row - 2);
      lo[col] |= bit;
      hi[row] |= bit;
    }
    b += 1;
  }
  (lo, hi)
}

const fn build_field_content_tables() -> ([u8; 16], [u8; 16]) {
  let mut lo = [0u8; 16];
  let mut hi = [0u8; 16];
  // 3 distinct non-empty row shapes:
  //   bit 0: row 0 (only col 9 = HTAB)
  //   bit 1: rows 2..=6 and 8..=15 (all cols 0..=15)
  //   bit 2: row 7 (cols 0..=14)
  let mut col = 0usize;
  while col < 16 {
    let mut mask = 0u8;
    if col == 9 {
      mask |= 1 << 0;
    }
    mask |= 1 << 1;
    if col != 15 {
      mask |= 1 << 2;
    }
    lo[col] = mask;
    col += 1;
  }
  hi[0] = 1 << 0;
  hi[2] = 1 << 1;
  hi[3] = 1 << 1;
  hi[4] = 1 << 1;
  hi[5] = 1 << 1;
  hi[6] = 1 << 1;
  hi[7] = 1 << 2;
  hi[8] = 1 << 1;
  hi[9] = 1 << 1;
  hi[10] = 1 << 1;
  hi[11] = 1 << 1;
  hi[12] = 1 << 1;
  hi[13] = 1 << 1;
  hi[14] = 1 << 1;
  hi[15] = 1 << 1;
  (lo, hi)
}

const TCHAR_TABLES: ([u8; 16], [u8; 16]) = build_tchar_tables();
const FIELD_CONTENT_TABLES: ([u8; 16], [u8; 16]) = build_field_content_tables();

#[inline(always)]
fn fs_find_any_chunked<S: Simd, const N: usize>(
  simd: S,
  input: &[u8],
  needles: [u8; N],
) -> Option<usize> {
  let splats: [S::u8s; N] = core::array::from_fn(|i| S::u8s::splat(simd, needles[i]));
  let len = input.len();
  let width = S::u8s::LEN;
  let mut pos = 0;
  while pos + width <= len {
    let v = S::u8s::from_slice(simd, &input[pos..pos + width]);
    let mut m = v.simd_eq(splats[0]);
    let mut i = 1;
    while i < N {
      m |= v.simd_eq(splats[i]);
      i += 1;
    }
    if m.any_true() {
      return Some(pos + m.to_bitmask().trailing_zeros() as usize);
    }
    pos += width;
  }
  for (i, &b) in input[pos..].iter().enumerate() {
    let mut k = 0;
    while k < N {
      if b == needles[k] {
        return Some(pos + i);
      }
      k += 1;
    }
  }
  None
}

#[inline(always)]
fn fs_skip_nibble_chunked<S: Simd>(
  simd: S,
  input: &[u8],
  tables: ([u8; 16], [u8; 16]),
  scalar_pred: fn(u8) -> bool,
) -> usize {
  let lo_tbl = S::u8s::block_splat(u8x16::simd_from(simd, tables.0));
  let hi_tbl = S::u8s::block_splat(u8x16::simd_from(simd, tables.1));
  let zero = S::u8s::splat(simd, 0);
  let len = input.len();
  let width = S::u8s::LEN;
  let mut pos = 0;
  while pos + width <= len {
    let v = S::u8s::from_slice(simd, &input[pos..pos + width]);
    let lo_idx = v & 0x0F_u8;
    let hi_idx = v >> 4_u32;
    let prod = lo_tbl.swizzle_dyn_within_blocks(lo_idx) & hi_tbl.swizzle_dyn_within_blocks(hi_idx);
    let non_match = prod.simd_eq(zero);
    if non_match.any_true() {
      return pos + non_match.to_bitmask().trailing_zeros() as usize;
    }
    pos += width;
  }
  for (i, &b) in input[pos..].iter().enumerate() {
    if !scalar_pred(b) {
      return pos + i;
    }
  }
  len
}

#[inline(always)]
fn is_field_content_byte(b: u8) -> bool {
  fulmar_loops::is_field_vchar(b) || b == b' ' || b == b'\t'
}

// ── Generic loop shapes ──────────────────────────────────────────────────────

#[inline(always)]
fn scan_all_until(input: &[u8], mut f: impl FnMut(&[u8]) -> Option<usize>) -> usize {
  let mut pos = 0;
  let mut checksum = 0usize;
  while pos < input.len() {
    let Some(hit) = f(&input[pos..]) else {
      break;
    };
    pos += hit;
    checksum = checksum.wrapping_add(pos);
    pos += 1;
  }
  checksum
}

#[inline(always)]
fn scan_all_while(input: &[u8], mut f: impl FnMut(&[u8]) -> usize) -> usize {
  let mut pos = 0;
  let mut checksum = 0usize;
  while pos < input.len() {
    let adv = f(&input[pos..]);
    pos += adv;
    checksum = checksum.wrapping_add(pos);
    pos += 1;
  }
  checksum
}

#[inline(always)]
fn header_blocks_iter<'a>(
  hb: &'a HeaderBlockData,
) -> impl Iterator<Item = (&'a [u8], &'a [HeaderField])> + 'a {
  hb.buffer
    .chunks_exact(hb.block_len)
    .map(move |block| (block, hb.fields.as_slice()))
}

// ── Execution closure builder per (workload, shape, tier, contender) ─────────

pub enum Runner {
  Available(Box<dyn FnMut() -> usize>),
  Unavailable,
}

#[derive(Clone, Copy)]
enum FsToken {
  #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
  Sse2(fearless_simd::x86::Sse2),
  #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
  Avx2(fearless_simd::x86::Avx2),
  #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
  Avx512(fearless_simd::x86::Avx512),
  #[cfg(target_arch = "aarch64")]
  Neon(fearless_simd::aarch64::Neon),
}

fn resolve_fs_token(kind: TierKind) -> Option<FsToken> {
  let level = Level::new();
  match kind {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    TierKind::Sse2 => level.as_sse2().map(FsToken::Sse2),
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    TierKind::Avx2 => level.as_avx2().map(FsToken::Avx2),
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    TierKind::Avx512 => level.as_avx512().map(FsToken::Avx512),
    #[cfg(target_arch = "aarch64")]
    TierKind::Neon => level.as_neon().map(FsToken::Neon),
    _ => None,
  }
}

#[derive(Clone, Copy)]
enum MemchrArch {
  #[cfg(target_arch = "x86_64")]
  Sse2One(memchr::arch::x86_64::sse2::memchr::One),
  #[cfg(target_arch = "x86_64")]
  Sse2Two(memchr::arch::x86_64::sse2::memchr::Two),
  #[cfg(target_arch = "x86_64")]
  Sse2Three(memchr::arch::x86_64::sse2::memchr::Three),
  #[cfg(target_arch = "x86_64")]
  Avx2One(memchr::arch::x86_64::avx2::memchr::One),
  #[cfg(target_arch = "x86_64")]
  Avx2Two(memchr::arch::x86_64::avx2::memchr::Two),
  #[cfg(target_arch = "x86_64")]
  Avx2Three(memchr::arch::x86_64::avx2::memchr::Three),
  #[cfg(target_arch = "aarch64")]
  One(memchr::arch::aarch64::neon::memchr::One),
  #[cfg(target_arch = "aarch64")]
  Two(memchr::arch::aarch64::neon::memchr::Two),
  #[cfg(target_arch = "aarch64")]
  Three(memchr::arch::aarch64::neon::memchr::Three),
}

impl MemchrArch {
  #[inline(always)]
  fn find(self, haystack: &[u8]) -> Option<usize> {
    match self {
      #[cfg(target_arch = "x86_64")]
      MemchrArch::Sse2One(s) => s.find(haystack),
      #[cfg(target_arch = "x86_64")]
      MemchrArch::Sse2Two(s) => s.find(haystack),
      #[cfg(target_arch = "x86_64")]
      MemchrArch::Sse2Three(s) => s.find(haystack),
      #[cfg(target_arch = "x86_64")]
      MemchrArch::Avx2One(s) => s.find(haystack),
      #[cfg(target_arch = "x86_64")]
      MemchrArch::Avx2Two(s) => s.find(haystack),
      #[cfg(target_arch = "x86_64")]
      MemchrArch::Avx2Three(s) => s.find(haystack),
      #[cfg(target_arch = "aarch64")]
      MemchrArch::One(s) => s.find(haystack),
      #[cfg(target_arch = "aarch64")]
      MemchrArch::Two(s) => s.find(haystack),
      #[cfg(target_arch = "aarch64")]
      MemchrArch::Three(s) => s.find(haystack),
    }
  }
}

fn resolve_memchr_arch(kind: TierKind, n: usize) -> Option<MemchrArch> {
  match (kind, n) {
    #[cfg(target_arch = "x86_64")]
    (TierKind::Sse2, 1) => {
      memchr::arch::x86_64::sse2::memchr::One::new(DELIMS[0]).map(MemchrArch::Sse2One)
    }
    #[cfg(target_arch = "x86_64")]
    (TierKind::Sse2, 2) => {
      memchr::arch::x86_64::sse2::memchr::Two::new(DELIMS[0], DELIMS[1]).map(MemchrArch::Sse2Two)
    }
    #[cfg(target_arch = "x86_64")]
    (TierKind::Sse2, 3) => {
      memchr::arch::x86_64::sse2::memchr::Three::new(DELIMS[0], DELIMS[1], DELIMS[2])
        .map(MemchrArch::Sse2Three)
    }
    #[cfg(target_arch = "x86_64")]
    (TierKind::Avx2 | TierKind::Avx512, 1) => {
      memchr::arch::x86_64::avx2::memchr::One::new(DELIMS[0]).map(MemchrArch::Avx2One)
    }
    #[cfg(target_arch = "x86_64")]
    (TierKind::Avx2 | TierKind::Avx512, 2) => {
      memchr::arch::x86_64::avx2::memchr::Two::new(DELIMS[0], DELIMS[1]).map(MemchrArch::Avx2Two)
    }
    #[cfg(target_arch = "x86_64")]
    (TierKind::Avx2 | TierKind::Avx512, 3) => {
      memchr::arch::x86_64::avx2::memchr::Three::new(DELIMS[0], DELIMS[1], DELIMS[2])
        .map(MemchrArch::Avx2Three)
    }
    #[cfg(target_arch = "aarch64")]
    (TierKind::Neon, 1) => {
      memchr::arch::aarch64::neon::memchr::One::new(DELIMS[0]).map(MemchrArch::One)
    }
    #[cfg(target_arch = "aarch64")]
    (TierKind::Neon, 2) => {
      memchr::arch::aarch64::neon::memchr::Two::new(DELIMS[0], DELIMS[1]).map(MemchrArch::Two)
    }
    #[cfg(target_arch = "aarch64")]
    (TierKind::Neon, 3) => {
      memchr::arch::aarch64::neon::memchr::Three::new(DELIMS[0], DELIMS[1], DELIMS[2])
        .map(MemchrArch::Three)
    }
    _ => None,
  }
}

macro_rules! dispatch_fs_token {
  ($tok:expr, $simd:ident => $body:expr) => {
    match $tok {
      #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
      FsToken::Sse2(t) => t.vectorize(
        #[inline(always)]
        || {
          let $simd = t;
          $body
        },
      ),
      #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
      FsToken::Avx2(t) => t.vectorize(
        #[inline(always)]
        || {
          let $simd = t;
          $body
        },
      ),
      #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
      FsToken::Avx512(t) => t.vectorize(
        #[inline(always)]
        || {
          let $simd = t;
          $body
        },
      ),
      #[cfg(target_arch = "aarch64")]
      FsToken::Neon(t) => t.vectorize(
        #[inline(always)]
        || {
          let $simd = t;
          $body
        },
      ),
    }
  };
}

// ── #[inline(never)] runner functions per contender & family ─────────────────

#[inline(never)]
fn run_memspan_delim(tier: Tier, n: usize, shape: Shape, input: &InputData) -> usize {
  match input {
    InputData::Bytes(buf) => {
      let buf = black_box(buf.as_slice());
      match shape {
        Shape::Single => match n {
          1 => skip_until_with(tier, buf, DELIMS[0]).unwrap_or(buf.len()),
          2 => skip_until_with(tier, buf, [DELIMS[0], DELIMS[1]]).unwrap_or(buf.len()),
          3 => skip_until_with(tier, buf, [DELIMS[0], DELIMS[1], DELIMS[2]]).unwrap_or(buf.len()),
          4 => skip_until_with(tier, buf, [DELIMS[0], DELIMS[1], DELIMS[2], DELIMS[3]])
            .unwrap_or(buf.len()),
          5 => skip_until_with(
            tier,
            buf,
            [DELIMS[0], DELIMS[1], DELIMS[2], DELIMS[3], DELIMS[4]],
          )
          .unwrap_or(buf.len()),
          6 => skip_until_with(
            tier,
            buf,
            [
              DELIMS[0], DELIMS[1], DELIMS[2], DELIMS[3], DELIMS[4], DELIMS[5],
            ],
          )
          .unwrap_or(buf.len()),
          7 => skip_until_with(
            tier,
            buf,
            [
              DELIMS[0], DELIMS[1], DELIMS[2], DELIMS[3], DELIMS[4], DELIMS[5], DELIMS[6],
            ],
          )
          .unwrap_or(buf.len()),
          8 => skip_until_with(tier, buf, DELIMS).unwrap_or(buf.len()),
          _ => unreachable!(),
        },
        Shape::ScanAll => match n {
          1 => scan_all_until(buf, |s| skip_until_with(tier, s, DELIMS[0])),
          2 => scan_all_until(buf, |s| skip_until_with(tier, s, [DELIMS[0], DELIMS[1]])),
          3 => scan_all_until(buf, |s| {
            skip_until_with(tier, s, [DELIMS[0], DELIMS[1], DELIMS[2]])
          }),
          4 => scan_all_until(buf, |s| {
            skip_until_with(tier, s, [DELIMS[0], DELIMS[1], DELIMS[2], DELIMS[3]])
          }),
          5 => scan_all_until(buf, |s| {
            skip_until_with(
              tier,
              s,
              [DELIMS[0], DELIMS[1], DELIMS[2], DELIMS[3], DELIMS[4]],
            )
          }),
          6 => scan_all_until(buf, |s| {
            skip_until_with(
              tier,
              s,
              [
                DELIMS[0], DELIMS[1], DELIMS[2], DELIMS[3], DELIMS[4], DELIMS[5],
              ],
            )
          }),
          7 => scan_all_until(buf, |s| {
            skip_until_with(
              tier,
              s,
              [
                DELIMS[0], DELIMS[1], DELIMS[2], DELIMS[3], DELIMS[4], DELIMS[5], DELIMS[6],
              ],
            )
          }),
          8 => scan_all_until(buf, |s| skip_until_with(tier, s, DELIMS)),
          _ => unreachable!(),
        },
        Shape::HeaderBlock => unreachable!(),
      }
    }
    InputData::Header(hb) => {
      let mut sum = 0usize;
      for (block, fields) in header_blocks_iter(black_box(hb)) {
        for f in fields {
          let s = &block[f.line_start..];
          let hit = match n {
            1 => skip_until_with(tier, s, DELIMS[0]),
            2 => skip_until_with(tier, s, [DELIMS[0], DELIMS[1]]),
            3 => skip_until_with(tier, s, [DELIMS[0], DELIMS[1], DELIMS[2]]),
            4 => skip_until_with(tier, s, [DELIMS[0], DELIMS[1], DELIMS[2], DELIMS[3]]),
            5 => skip_until_with(
              tier,
              s,
              [DELIMS[0], DELIMS[1], DELIMS[2], DELIMS[3], DELIMS[4]],
            ),
            6 => skip_until_with(
              tier,
              s,
              [
                DELIMS[0], DELIMS[1], DELIMS[2], DELIMS[3], DELIMS[4], DELIMS[5],
              ],
            ),
            7 => skip_until_with(
              tier,
              s,
              [
                DELIMS[0], DELIMS[1], DELIMS[2], DELIMS[3], DELIMS[4], DELIMS[5], DELIMS[6],
              ],
            ),
            8 => skip_until_with(tier, s, DELIMS),
            _ => unreachable!(),
          };
          sum = sum.wrapping_add(hit.unwrap_or(s.len()));
        }
      }
      sum
    }
  }
}

#[inline(never)]
fn run_memchr_arch(searcher: MemchrArch, shape: Shape, input: &InputData) -> usize {
  match input {
    InputData::Bytes(buf) => {
      let buf = black_box(buf.as_slice());
      match shape {
        Shape::Single => searcher.find(buf).unwrap_or(buf.len()),
        Shape::ScanAll => scan_all_until(buf, |s| searcher.find(s)),
        Shape::HeaderBlock => unreachable!(),
      }
    }
    InputData::Header(hb) => {
      let mut sum = 0usize;
      for (block, fields) in header_blocks_iter(black_box(hb)) {
        for f in fields {
          let s = &block[f.line_start..];
          sum = sum.wrapping_add(searcher.find(s).unwrap_or(s.len()));
        }
      }
      sum
    }
  }
}

#[inline(never)]
fn run_memchr_dispatched(n: usize, shape: Shape, input: &InputData) -> usize {
  let find = |s: &[u8]| -> Option<usize> {
    match n {
      1 => memchr::memchr(DELIMS[0], s),
      2 => memchr::memchr2(DELIMS[0], DELIMS[1], s),
      3 => memchr::memchr3(DELIMS[0], DELIMS[1], DELIMS[2], s),
      _ => unreachable!(),
    }
  };
  match input {
    InputData::Bytes(buf) => {
      let buf = black_box(buf.as_slice());
      match shape {
        Shape::Single => find(buf).unwrap_or(buf.len()),
        Shape::ScanAll => scan_all_until(buf, find),
        Shape::HeaderBlock => unreachable!(),
      }
    }
    InputData::Header(hb) => {
      let mut sum = 0usize;
      for (block, fields) in header_blocks_iter(black_box(hb)) {
        for f in fields {
          let s = &block[f.line_start..];
          sum = sum.wrapping_add(find(s).unwrap_or(s.len()));
        }
      }
      sum
    }
  }
}

#[inline(never)]
fn run_fulmar_delim(n: usize, shape: Shape, input: &InputData) -> usize {
  let find = |s: &[u8]| -> Option<usize> {
    match n {
      4 => fulmar_loops::find_any_4(s, [DELIMS[0], DELIMS[1], DELIMS[2], DELIMS[3]]),
      5 => fulmar_loops::find_any_5(s, [DELIMS[0], DELIMS[1], DELIMS[2], DELIMS[3], DELIMS[4]]),
      6 => fulmar_loops::find_any_6(
        s,
        [
          DELIMS[0], DELIMS[1], DELIMS[2], DELIMS[3], DELIMS[4], DELIMS[5],
        ],
      ),
      7 => fulmar_loops::find_any_7(
        s,
        [
          DELIMS[0], DELIMS[1], DELIMS[2], DELIMS[3], DELIMS[4], DELIMS[5], DELIMS[6],
        ],
      ),
      8 => fulmar_loops::find_any_8(s, DELIMS),
      _ => unreachable!(),
    }
  };
  match input {
    InputData::Bytes(buf) => {
      let buf = black_box(buf.as_slice());
      match shape {
        Shape::Single => find(buf).unwrap_or(buf.len()),
        Shape::ScanAll => scan_all_until(buf, find),
        Shape::HeaderBlock => unreachable!(),
      }
    }
    InputData::Header(hb) => {
      let mut sum = 0usize;
      for (block, fields) in header_blocks_iter(black_box(hb)) {
        for f in fields {
          let s = &block[f.line_start..];
          sum = sum.wrapping_add(find(s).unwrap_or(s.len()));
        }
      }
      sum
    }
  }
}

#[inline(never)]
fn run_fs_delim(tok: FsToken, n: usize, shape: Shape, input: &InputData) -> usize {
  macro_rules! with_n {
    ($simd:expr, $s:expr) => {
      match n {
        4 => fs_find_any_chunked($simd, $s, [DELIMS[0], DELIMS[1], DELIMS[2], DELIMS[3]]),
        5 => fs_find_any_chunked(
          $simd,
          $s,
          [DELIMS[0], DELIMS[1], DELIMS[2], DELIMS[3], DELIMS[4]],
        ),
        6 => fs_find_any_chunked(
          $simd,
          $s,
          [
            DELIMS[0], DELIMS[1], DELIMS[2], DELIMS[3], DELIMS[4], DELIMS[5],
          ],
        ),
        7 => fs_find_any_chunked(
          $simd,
          $s,
          [
            DELIMS[0], DELIMS[1], DELIMS[2], DELIMS[3], DELIMS[4], DELIMS[5], DELIMS[6],
          ],
        ),
        8 => fs_find_any_chunked($simd, $s, DELIMS),
        _ => unreachable!(),
      }
    };
  }
  match input {
    InputData::Bytes(buf) => {
      let buf = black_box(buf.as_slice());
      match shape {
        Shape::Single => dispatch_fs_token!(tok, simd => with_n!(simd, buf)).unwrap_or(buf.len()),
        Shape::ScanAll => {
          scan_all_until(buf, |s| dispatch_fs_token!(tok, simd => with_n!(simd, s)))
        }
        Shape::HeaderBlock => unreachable!(),
      }
    }
    InputData::Header(hb) => {
      let mut sum = 0usize;
      for (block, fields) in header_blocks_iter(black_box(hb)) {
        let block_sum: usize = dispatch_fs_token!(tok, simd => {
          let mut acc = 0usize;
          for f in fields {
            let s = &block[f.line_start..];
            acc = acc.wrapping_add(with_n!(simd, s).unwrap_or(s.len()));
          }
          acc
        });
        sum = sum.wrapping_add(block_sum);
      }
      sum
    }
  }
}

#[inline(never)]
fn run_memspan_tchar(tier: Tier, shape: Shape, input: &InputData) -> usize {
  match input {
    InputData::Bytes(buf) => {
      let buf = black_box(buf.as_slice());
      match shape {
        Shape::Single => skip_tchar_with(tier, buf),
        Shape::ScanAll => scan_all_while(buf, |s| skip_tchar_with(tier, s)),
        Shape::HeaderBlock => unreachable!(),
      }
    }
    InputData::Header(hb) => {
      let mut sum = 0usize;
      for (block, fields) in header_blocks_iter(black_box(hb)) {
        for f in fields {
          sum = sum.wrapping_add(skip_tchar_with(tier, &block[f.name_start..]));
        }
      }
      sum
    }
  }
}

#[inline(never)]
fn run_fulmar_tchar(shape: Shape, input: &InputData) -> usize {
  match input {
    InputData::Bytes(buf) => {
      let buf = black_box(buf.as_slice());
      match shape {
        Shape::Single => fulmar_loops::token_end(buf, 0).unwrap_or(0),
        Shape::ScanAll => scan_all_while(buf, |s| fulmar_loops::token_end(s, 0).unwrap_or(0)),
        Shape::HeaderBlock => unreachable!(),
      }
    }
    InputData::Header(hb) => {
      let mut sum = 0usize;
      for (block, fields) in header_blocks_iter(black_box(hb)) {
        for f in fields {
          let adv = fulmar_loops::token_end(&block[f.name_start..], 0).unwrap_or(0);
          sum = sum.wrapping_add(adv);
        }
      }
      sum
    }
  }
}

#[inline(never)]
fn run_fs_tchar(tok: FsToken, shape: Shape, input: &InputData) -> usize {
  match input {
    InputData::Bytes(buf) => {
      let buf = black_box(buf.as_slice());
      match shape {
        Shape::Single => {
          dispatch_fs_token!(tok, simd => fs_skip_nibble_chunked(simd, buf, TCHAR_TABLES, fulmar_loops::is_token_byte))
        }
        Shape::ScanAll => scan_all_while(
          buf,
          |s| dispatch_fs_token!(tok, simd => fs_skip_nibble_chunked(simd, s, TCHAR_TABLES, fulmar_loops::is_token_byte)),
        ),
        Shape::HeaderBlock => unreachable!(),
      }
    }
    InputData::Header(hb) => {
      let mut sum = 0usize;
      for (block, fields) in header_blocks_iter(black_box(hb)) {
        let block_sum: usize = dispatch_fs_token!(tok, simd => {
          let mut acc = 0usize;
          for f in fields {
            acc = acc.wrapping_add(fs_skip_nibble_chunked(
              simd,
              &block[f.name_start..],
              TCHAR_TABLES,
              fulmar_loops::is_token_byte,
            ));
          }
          acc
        });
        sum = sum.wrapping_add(block_sum);
      }
      sum
    }
  }
}

#[inline(never)]
fn run_memspan_field_content(tier: Tier, shape: Shape, input: &InputData) -> usize {
  match input {
    InputData::Bytes(buf) => {
      let buf = black_box(buf.as_slice());
      match shape {
        Shape::Single => skip_field_content_with(tier, buf),
        Shape::ScanAll => scan_all_while(buf, |s| skip_field_content_with(tier, s)),
        Shape::HeaderBlock => unreachable!(),
      }
    }
    InputData::Header(hb) => {
      let mut sum = 0usize;
      for (block, fields) in header_blocks_iter(black_box(hb)) {
        for f in fields {
          sum = sum.wrapping_add(skip_field_content_with(tier, &block[f.value_start..]));
        }
      }
      sum
    }
  }
}

#[inline(never)]
fn run_fulmar_field_content(shape: Shape, input: &InputData) -> usize {
  let scan = |s: &[u8]| match fulmar_loops::validate_field_value(s) {
    Ok(()) => s.len(),
    Err(i) => i,
  };
  match input {
    InputData::Bytes(buf) => {
      let buf = black_box(buf.as_slice());
      match shape {
        Shape::Single => scan(buf),
        Shape::ScanAll => scan_all_while(buf, scan),
        Shape::HeaderBlock => unreachable!(),
      }
    }
    InputData::Header(hb) => {
      let mut sum = 0usize;
      for (block, fields) in header_blocks_iter(black_box(hb)) {
        for f in fields {
          sum = sum.wrapping_add(scan(&block[f.value_start..]));
        }
      }
      sum
    }
  }
}

#[inline(never)]
fn run_fs_field_content(tok: FsToken, shape: Shape, input: &InputData) -> usize {
  match input {
    InputData::Bytes(buf) => {
      let buf = black_box(buf.as_slice());
      match shape {
        Shape::Single => {
          dispatch_fs_token!(tok, simd => fs_skip_nibble_chunked(simd, buf, FIELD_CONTENT_TABLES, is_field_content_byte))
        }
        Shape::ScanAll => scan_all_while(
          buf,
          |s| dispatch_fs_token!(tok, simd => fs_skip_nibble_chunked(simd, s, FIELD_CONTENT_TABLES, is_field_content_byte)),
        ),
        Shape::HeaderBlock => unreachable!(),
      }
    }
    InputData::Header(hb) => {
      let mut sum = 0usize;
      for (block, fields) in header_blocks_iter(black_box(hb)) {
        let block_sum: usize = dispatch_fs_token!(tok, simd => {
          let mut acc = 0usize;
          for f in fields {
            acc = acc.wrapping_add(fs_skip_nibble_chunked(
              simd,
              &block[f.value_start..],
              FIELD_CONTENT_TABLES,
              is_field_content_byte,
            ));
          }
          acc
        });
        sum = sum.wrapping_add(block_sum);
      }
      sum
    }
  }
}

#[inline(never)]
fn run_memspan_ascii(tier: Tier, or_non_ascii: bool, input: &InputData) -> usize {
  match input {
    InputData::Bytes(buf) => {
      let buf = black_box(buf.as_slice());
      if or_non_ascii {
        skip_until_or_non_ascii_with(tier, buf, []).unwrap_or(buf.len())
      } else {
        skip_ascii_with(tier, buf)
      }
    }
    InputData::Header(hb) => {
      let mut sum = 0usize;
      for (block, fields) in header_blocks_iter(black_box(hb)) {
        for f in fields {
          let s = &block[f.name_start..f.value_end];
          let n = if or_non_ascii {
            skip_until_or_non_ascii_with(tier, s, []).unwrap_or(s.len())
          } else {
            skip_ascii_with(tier, s)
          };
          sum = sum.wrapping_add(n);
        }
      }
      sum
    }
  }
}

#[inline(never)]
fn run_from_utf8(input: &InputData) -> usize {
  match input {
    InputData::Bytes(buf) => {
      let buf = black_box(buf.as_slice());
      if core::str::from_utf8(buf).is_ok() {
        buf.len()
      } else {
        0
      }
    }
    InputData::Header(hb) => {
      let mut sum = 0usize;
      for (block, fields) in header_blocks_iter(black_box(hb)) {
        for f in fields {
          let s = &block[f.name_start..f.value_end];
          if core::str::from_utf8(s).is_ok() {
            sum = sum.wrapping_add(s.len());
          }
        }
      }
      sum
    }
  }
}

#[inline(never)]
fn run_is_ascii(input: &InputData) -> usize {
  match input {
    InputData::Bytes(buf) => {
      let buf = black_box(buf.as_slice());
      if fulmar_loops::slice_is_ascii(buf) {
        buf.len()
      } else {
        0
      }
    }
    InputData::Header(hb) => {
      let mut sum = 0usize;
      for (block, fields) in header_blocks_iter(black_box(hb)) {
        for f in fields {
          let s = &block[f.name_start..f.value_end];
          if fulmar_loops::slice_is_ascii(s) {
            sum = sum.wrapping_add(s.len());
          }
        }
      }
      sum
    }
  }
}

#[inline(never)]
fn run_f3_slice(tier: Tier, workload: WorkloadId, input: &InputData) -> usize {
  let InputData::Bytes(buf) = input else {
    unreachable!();
  };
  let buf = black_box(buf.as_slice());
  match workload {
    WorkloadId::GraphqlIgnored => {
      let needles: &[u8] = black_box(&GRAPHQL_NEEDLES);
      scan_all_until(buf, |s| skip_until_with(tier, s, needles))
    }
    WorkloadId::QuoteOrEscape => {
      let needles: &[u8] = black_box(&QUOTE_OR_ESCAPE_NEEDLES);
      scan_all_until(buf, |s| skip_until_with(tier, s, needles))
    }
    WorkloadId::CommentNewline => {
      let needles: &[u8] = black_box(&COMMENT_NEWLINE_NEEDLES);
      scan_all_until(buf, |s| skip_until_with(tier, s, needles))
    }
    WorkloadId::Spaces => {
      let needles: &[u8] = black_box(&SPACES_NEEDLES);
      scan_all_while(buf, |s| skip_while_with(tier, s, needles))
    }
    WorkloadId::PrettyJson => {
      let needles: &[u8] = black_box(&PRETTY_JSON_NEEDLES);
      scan_all_while(buf, |s| skip_while_with(tier, s, needles))
    }
    _ => unreachable!(),
  }
}

struct Boundary3Bytes;
impl ClassSpec for Boundary3Bytes {
  const CLASS: Class = match Class::new(b" \t\r", &[]) {
    Some(c) => c,
    None => unreachable!(),
  };
}

struct Boundary4Bytes;
impl ClassSpec for Boundary4Bytes {
  const CLASS: Class = match Class::new(b" \t\r\n", &[]) {
    Some(c) => c,
    None => unreachable!(),
  };
}

struct Boundary2Ranges;
impl ClassSpec for Boundary2Ranges {
  const CLASS: Class = match Class::new(b"", &[(b'a', b'z'), (b'0', b'9')]) {
    Some(c) => c,
    None => unreachable!(),
  };
}

struct Boundary1Byte1Range;
impl ClassSpec for Boundary1Byte1Range {
  const CLASS: Class = match Class::new(b"_", &[(b'a', b'z')]) {
    Some(c) => c,
    None => unreachable!(),
  };
}

struct BoundaryUniversal9;
impl ClassSpec for BoundaryUniversal9 {
  const CLASS: Class = match Class::new(b"\x00\x11\x22\x33\x44\x55\x66\x77\x88", &[]) {
    Some(c) => c,
    None => unreachable!(),
  };
}

#[inline(never)]
fn run_boundary_class(tier: Tier, workload: WorkloadId, input: &InputData) -> usize {
  let InputData::Bytes(buf) = input else {
    unreachable!();
  };
  let buf = black_box(buf.as_slice());
  match workload {
    WorkloadId::Boundary3Bytes => skip_while_class_with::<Boundary3Bytes>(tier, buf),
    WorkloadId::Boundary4Bytes => skip_while_class_with::<Boundary4Bytes>(tier, buf),
    WorkloadId::Boundary2Ranges => skip_while_class_with::<Boundary2Ranges>(tier, buf),
    WorkloadId::Boundary1Byte1Range => skip_while_class_with::<Boundary1Byte1Range>(tier, buf),
    WorkloadId::BoundaryUniversal9 => skip_while_class_with::<BoundaryUniversal9>(tier, buf),
    _ => unreachable!(),
  }
}

struct DispatchDelimBlock<'a, const N: usize> {
  block: &'a [u8],
  fields: &'a [HeaderField],
  needles: [u8; N],
}

impl<const N: usize> WithTier for DispatchDelimBlock<'_, N> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    let mut acc = 0usize;
    for f in self.fields {
      let s = &self.block[f.line_start..];
      let hit = scan.skip_until(s, self.needles);
      acc = acc.wrapping_add(hit.unwrap_or(s.len()));
    }
    acc
  }
}

#[inline(never)]
fn run_memspan_dispatch_delim(tier: Tier, n: usize, input: &InputData) -> usize {
  let InputData::Header(hb) = input else {
    unreachable!();
  };
  let mut sum = 0usize;
  for (block, fields) in header_blocks_iter(black_box(hb)) {
    let block_sum = match n {
      4 => tier.dispatch(DispatchDelimBlock {
        block,
        fields,
        needles: [DELIMS[0], DELIMS[1], DELIMS[2], DELIMS[3]],
      }),
      5 => tier.dispatch(DispatchDelimBlock {
        block,
        fields,
        needles: [DELIMS[0], DELIMS[1], DELIMS[2], DELIMS[3], DELIMS[4]],
      }),
      6 => tier.dispatch(DispatchDelimBlock {
        block,
        fields,
        needles: [
          DELIMS[0], DELIMS[1], DELIMS[2], DELIMS[3], DELIMS[4], DELIMS[5],
        ],
      }),
      7 => tier.dispatch(DispatchDelimBlock {
        block,
        fields,
        needles: [
          DELIMS[0], DELIMS[1], DELIMS[2], DELIMS[3], DELIMS[4], DELIMS[5], DELIMS[6],
        ],
      }),
      8 => tier.dispatch(DispatchDelimBlock {
        block,
        fields,
        needles: DELIMS,
      }),
      _ => unreachable!(),
    };
    sum = sum.wrapping_add(block_sum);
  }
  sum
}

struct DispatchTcharBlock<'a> {
  block: &'a [u8],
  fields: &'a [HeaderField],
}

impl WithTier for DispatchTcharBlock<'_> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    let mut acc = 0usize;
    for f in self.fields {
      acc = acc.wrapping_add(scan.skip_tchar(&self.block[f.name_start..]));
    }
    acc
  }
}

#[inline(never)]
fn run_memspan_dispatch_tchar(tier: Tier, input: &InputData) -> usize {
  let InputData::Header(hb) = input else {
    unreachable!();
  };
  let mut sum = 0usize;
  for (block, fields) in header_blocks_iter(black_box(hb)) {
    sum = sum.wrapping_add(tier.dispatch(DispatchTcharBlock { block, fields }));
  }
  sum
}

struct DispatchFieldContentBlock<'a> {
  block: &'a [u8],
  fields: &'a [HeaderField],
}

impl WithTier for DispatchFieldContentBlock<'_> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    let mut acc = 0usize;
    for f in self.fields {
      acc = acc.wrapping_add(scan.skip_field_content(&self.block[f.value_start..]));
    }
    acc
  }
}

#[inline(never)]
fn run_memspan_dispatch_field_content(tier: Tier, input: &InputData) -> usize {
  let InputData::Header(hb) = input else {
    unreachable!();
  };
  let mut sum = 0usize;
  for (block, fields) in header_blocks_iter(black_box(hb)) {
    sum = sum.wrapping_add(tier.dispatch(DispatchFieldContentBlock { block, fields }));
  }
  sum
}

struct DispatchAsciiBlock<'a, const OR_NON_ASCII: bool> {
  block: &'a [u8],
  fields: &'a [HeaderField],
}

impl<const OR_NON_ASCII: bool> WithTier for DispatchAsciiBlock<'_, OR_NON_ASCII> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    let mut acc = 0usize;
    for f in self.fields {
      let s = &self.block[f.name_start..f.value_end];
      let n = if OR_NON_ASCII {
        scan.skip_until_or_non_ascii(s, []).unwrap_or(s.len())
      } else {
        scan.skip_ascii(s)
      };
      acc = acc.wrapping_add(n);
    }
    acc
  }
}

#[inline(never)]
fn run_memspan_dispatch_ascii(tier: Tier, or_non_ascii: bool, input: &InputData) -> usize {
  let InputData::Header(hb) = input else {
    unreachable!();
  };
  let mut sum = 0usize;
  for (block, fields) in header_blocks_iter(black_box(hb)) {
    let block_sum = if or_non_ascii {
      tier.dispatch(DispatchAsciiBlock::<true> { block, fields })
    } else {
      tier.dispatch(DispatchAsciiBlock::<false> { block, fields })
    };
    sum = sum.wrapping_add(block_sum);
  }
  sum
}

pub fn make_runner(
  workload: WorkloadId,
  shape: Shape,
  asked: AskedTier,
  contender: ContenderId,
  input: &'static InputData,
) -> Runner {
  let tier = asked.resolve_memspan();
  let actual_kind = tier.kind();

  match (workload, contender) {
    (_, ContenderId::Memspan | ContenderId::Memspan2) => match workload {
      WorkloadId::Delim(n) => {
        Runner::Available(Box::new(move || run_memspan_delim(tier, n, shape, input)))
      }
      WorkloadId::Tchar => {
        Runner::Available(Box::new(move || run_memspan_tchar(tier, shape, input)))
      }
      WorkloadId::FieldContent => Runner::Available(Box::new(move || {
        run_memspan_field_content(tier, shape, input)
      })),
      WorkloadId::Ascii => {
        Runner::Available(Box::new(move || run_memspan_ascii(tier, false, input)))
      }
      WorkloadId::UntilOrNonAscii => {
        Runner::Available(Box::new(move || run_memspan_ascii(tier, true, input)))
      }
      WorkloadId::GraphqlIgnored
      | WorkloadId::QuoteOrEscape
      | WorkloadId::CommentNewline
      | WorkloadId::Spaces
      | WorkloadId::PrettyJson => {
        Runner::Available(Box::new(move || run_f3_slice(tier, workload, input)))
      }
      WorkloadId::Boundary3Bytes
      | WorkloadId::Boundary4Bytes
      | WorkloadId::Boundary2Ranges
      | WorkloadId::Boundary1Byte1Range
      | WorkloadId::BoundaryUniversal9 => {
        Runner::Available(Box::new(move || run_boundary_class(tier, workload, input)))
      }
      WorkloadId::DispatchDelim(n) => {
        Runner::Available(Box::new(move || run_memspan_dispatch_delim(tier, n, input)))
      }
      WorkloadId::DispatchTchar => {
        Runner::Available(Box::new(move || run_memspan_dispatch_tchar(tier, input)))
      }
      WorkloadId::DispatchFieldContent => Runner::Available(Box::new(move || {
        run_memspan_dispatch_field_content(tier, input)
      })),
      WorkloadId::DispatchAscii => Runner::Available(Box::new(move || {
        run_memspan_dispatch_ascii(tier, false, input)
      })),
      WorkloadId::DispatchUntilOrNonAscii => Runner::Available(Box::new(move || {
        run_memspan_dispatch_ascii(tier, true, input)
      })),
    },
    (WorkloadId::Delim(n), ContenderId::MemchrArch) if n <= 3 => {
      let Some(searcher) = resolve_memchr_arch(actual_kind, n) else {
        return Runner::Unavailable;
      };
      Runner::Available(Box::new(move || run_memchr_arch(searcher, shape, input)))
    }
    (WorkloadId::Delim(n), ContenderId::MemchrDispatched) if n <= 3 => {
      Runner::Available(Box::new(move || run_memchr_dispatched(n, shape, input)))
    }
    (WorkloadId::Delim(n) | WorkloadId::DispatchDelim(n), ContenderId::Fulmar)
      if (4..=8).contains(&n) =>
    {
      Runner::Available(Box::new(move || run_fulmar_delim(n, shape, input)))
    }
    (WorkloadId::Delim(n) | WorkloadId::DispatchDelim(n), ContenderId::FearlessSimd)
      if (4..=8).contains(&n) =>
    {
      let Some(tok) = resolve_fs_token(actual_kind) else {
        return Runner::Unavailable;
      };
      Runner::Available(Box::new(move || run_fs_delim(tok, n, shape, input)))
    }
    (WorkloadId::Tchar | WorkloadId::DispatchTchar, ContenderId::Fulmar) => {
      Runner::Available(Box::new(move || run_fulmar_tchar(shape, input)))
    }
    (WorkloadId::Tchar | WorkloadId::DispatchTchar, ContenderId::FearlessSimd) => {
      let Some(tok) = resolve_fs_token(actual_kind) else {
        return Runner::Unavailable;
      };
      Runner::Available(Box::new(move || run_fs_tchar(tok, shape, input)))
    }
    (WorkloadId::FieldContent | WorkloadId::DispatchFieldContent, ContenderId::Fulmar) => {
      Runner::Available(Box::new(move || run_fulmar_field_content(shape, input)))
    }
    (WorkloadId::FieldContent | WorkloadId::DispatchFieldContent, ContenderId::FearlessSimd) => {
      let Some(tok) = resolve_fs_token(actual_kind) else {
        return Runner::Unavailable;
      };
      Runner::Available(Box::new(move || run_fs_field_content(tok, shape, input)))
    }
    (
      WorkloadId::Ascii
      | WorkloadId::UntilOrNonAscii
      | WorkloadId::DispatchAscii
      | WorkloadId::DispatchUntilOrNonAscii,
      ContenderId::FromUtf8,
    ) => Runner::Available(Box::new(move || run_from_utf8(input))),
    (
      WorkloadId::Ascii
      | WorkloadId::UntilOrNonAscii
      | WorkloadId::DispatchAscii
      | WorkloadId::DispatchUntilOrNonAscii,
      ContenderId::IsAscii,
    ) => Runner::Available(Box::new(move || run_is_ascii(input))),
    _ => unreachable!("invalid workload/contender pair"),
  }
}

/// Checks `fearless_simd` nibble tables against `fulmar_loops` on every byte `0..=255`,
/// including at index 0 and at lane 63 of a 64-byte SIMD chunk.
pub fn check_all_256_nibble_bytes(kind: TierKind) -> Result<(), String> {
  let Some(tok) = resolve_fs_token(kind) else {
    return Ok(());
  };
  for b in 0..=255u8 {
    for &pos in &[0usize, 63usize] {
      let mut tc_buf = [b'a'; 64];
      tc_buf[pos] = b;
      let fs_tc = dispatch_fs_token!(tok, simd => {
        fs_skip_nibble_chunked(simd, &tc_buf, TCHAR_TABLES, fulmar_loops::is_token_byte)
      });
      let sc_tc = fulmar_loops::token_end(&tc_buf, 0).unwrap_or(0);
      if fs_tc != sc_tc {
        return Err(format!(
          "fearless_simd tchar nibble table mismatch at byte {b:#04x} pos {pos}: fs={fs_tc}, scalar={sc_tc}"
        ));
      }

      let mut fc_buf = [b'x'; 64];
      fc_buf[pos] = b;
      let fs_fc = dispatch_fs_token!(tok, simd => {
        fs_skip_nibble_chunked(simd, &fc_buf, FIELD_CONTENT_TABLES, is_field_content_byte)
      });
      let sc_fc = match fulmar_loops::validate_field_value(&fc_buf) {
        Ok(()) => fc_buf.len(),
        Err(i) => i,
      };
      if fs_fc != sc_fc {
        return Err(format!(
          "fearless_simd field_content nibble table mismatch at byte {b:#04x} pos {pos}: fs={fs_fc}, scalar={sc_fc}"
        ));
      }
    }
  }
  Ok(())
}
