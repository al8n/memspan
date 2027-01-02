#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
use crate::class::FieldContent;
use crate::{
  ClassSpec, Needles, Tier,
  class::Tchar,
  needles::{NeedleSet, OrNonAscii},
  tier::Proven,
};

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) mod neon;

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
pub(crate) mod sse2;

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) mod avx2;

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) mod avx512;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) mod simd128;

mod swar;

// ── scalar predicates ────────────────────────────────────────────────────────

#[inline(always)]
fn is_binary_digit(byte: u8) -> bool {
  byte == b'0' || byte == b'1'
}

#[inline(always)]
fn is_octal_digit(byte: u8) -> bool {
  matches!(byte, b'0'..=b'7')
}

#[inline(always)]
fn is_digit(byte: u8) -> bool {
  byte.is_ascii_digit()
}

#[inline(always)]
fn is_hex_digit(byte: u8) -> bool {
  let lower = byte | 0x20;
  is_digit(byte) || matches!(lower, b'a'..=b'f')
}

#[inline(always)]
fn is_alpha(byte: u8) -> bool {
  (byte | 0x20).is_ascii_lowercase()
}

#[inline(always)]
fn is_alphanumeric(byte: u8) -> bool {
  is_alpha(byte) || is_digit(byte)
}

#[inline(always)]
fn is_ident_start(byte: u8) -> bool {
  is_alpha(byte) || byte == b'_'
}

#[inline(always)]
fn is_ident(byte: u8) -> bool {
  is_alphanumeric(byte) || byte == b'_'
}

#[inline(always)]
fn is_whitespace(byte: u8) -> bool {
  matches!(byte, b' ' | b'\t' | b'\n' | b'\r')
}

#[inline(always)]
fn prefix_len_by(input: &[u8], is_match: impl Fn(u8) -> bool) -> usize {
  input
    .iter()
    .position(|&byte| !is_match(byte))
    .unwrap_or(input.len())
}

/// The length of the leading run of `input` in `C`'s class: the scalar loop of
/// [`skip_while_class`].
#[inline(always)]
pub(crate) fn prefix_len_class<C: ClassSpec>(input: &[u8]) -> usize {
  prefix_len_by(input, crate::class::table::class_contains::<C>)
}

/// The index of the first byte of `input` in `C`'s class: the scalar loop of
/// [`skip_until_class`].
#[inline(always)]
pub(crate) fn find_class<C: ClassSpec>(input: &[u8]) -> Option<usize> {
  input
    .iter()
    .position(|&byte| crate::class::table::class_contains::<C>(byte))
}

#[inline(always)]
pub(crate) fn prefix_len_binary(input: &[u8]) -> usize {
  prefix_len_by(input, is_binary_digit)
}

#[inline(always)]
pub(crate) fn prefix_len_octal_digits(input: &[u8]) -> usize {
  prefix_len_by(input, is_octal_digit)
}

#[inline(always)]
pub(crate) fn prefix_len_digits(input: &[u8]) -> usize {
  prefix_len_by(input, is_digit)
}

#[inline(always)]
pub(crate) fn prefix_len_hex_digits(input: &[u8]) -> usize {
  prefix_len_by(input, is_hex_digit)
}

#[inline(always)]
pub(crate) fn prefix_len_alpha(input: &[u8]) -> usize {
  prefix_len_by(input, is_alpha)
}

#[inline(always)]
pub(crate) fn prefix_len_alphanumeric(input: &[u8]) -> usize {
  prefix_len_by(input, is_alphanumeric)
}

#[inline(always)]
pub(crate) fn prefix_len_ident_start(input: &[u8]) -> usize {
  prefix_len_by(input, is_ident_start)
}

#[inline(always)]
pub(crate) fn prefix_len_ident(input: &[u8]) -> usize {
  prefix_len_by(input, is_ident)
}

#[inline(always)]
pub(crate) fn prefix_len_whitespace(input: &[u8]) -> usize {
  prefix_len_by(input, is_whitespace)
}

#[inline(always)]
fn is_lower(byte: u8) -> bool {
  byte.is_ascii_lowercase()
}

#[inline(always)]
fn is_upper(byte: u8) -> bool {
  byte.is_ascii_uppercase()
}

#[inline(always)]
fn is_non_ascii(byte: u8) -> bool {
  !byte.is_ascii()
}

#[inline(always)]
fn is_ascii_graphic(byte: u8) -> bool {
  matches!(byte, 0x21..=0x7E)
}

#[inline(always)]
fn is_ascii_control(byte: u8) -> bool {
  matches!(byte, 0x00..=0x1F | 0x7F)
}

#[inline(always)]
pub(crate) fn prefix_len_lower(input: &[u8]) -> usize {
  prefix_len_by(input, is_lower)
}

#[inline(always)]
pub(crate) fn prefix_len_upper(input: &[u8]) -> usize {
  prefix_len_by(input, is_upper)
}

#[inline(always)]
pub(crate) fn prefix_len_ascii(input: &[u8]) -> usize {
  const HIGH_BITS: u64 = 0x8080_8080_8080_8080;
  let (words, rest) = input.as_chunks::<8>();
  let mut offset = 0usize;
  for word in words {
    let hi = u64::from_le_bytes(*word) & HIGH_BITS;
    if hi != 0 {
      return offset + (hi.trailing_zeros() / 8) as usize;
    }
    offset += 8;
  }
  for (i, &byte) in rest.iter().enumerate() {
    if !byte.is_ascii() {
      return offset + i;
    }
  }
  input.len()
}

#[inline(always)]
pub(crate) fn prefix_len_non_ascii(input: &[u8]) -> usize {
  prefix_len_by(input, is_non_ascii)
}

#[inline(always)]
pub(crate) fn prefix_len_ascii_graphic(input: &[u8]) -> usize {
  prefix_len_by(input, is_ascii_graphic)
}

#[inline(always)]
pub(crate) fn prefix_len_ascii_control(input: &[u8]) -> usize {
  prefix_len_by(input, is_ascii_control)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
fn is_field_content(byte: u8) -> bool {
  (byte >= 0x20 && byte != 0x7F) || byte == b'\t'
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
pub(crate) fn prefix_len_field_content(input: &[u8]) -> usize {
  prefix_len_by(input, is_field_content)
}

// ── probe width ──────────────────────────────────────────────────────────────

/// The width `--cfg memspan_class_probe="N"` asks every backend to probe, or
/// `0` when the cfg is unset — which is every build except a sweep leg.
///
/// # Why this is a constant rather than five `cfg` arms per backend
///
/// It has two readers. [`class_probe`] uses it to select the width, and each
/// backend uses it to gate the compile-time assertion that pins the width it
/// ships:
///
/// ```ignore
/// const _: () = assert!(super::CLASS_PROBE_OVERRIDE != 0 || CLASS_PROBE == 8);
/// ```
///
/// That assertion is the whole check on the shipped width. `CLASS_PROBE` is the
/// output of a `const fn` over a `cfg`-selected constant, a chunk width and a
/// default, so what a backend *ships* is a property of that whole computation
/// rather than of the literal in its declaration — and rustc is the only reader
/// that evaluates all of it. A script that reads the source instead has to
/// re-implement the clamp below and assume the cfg is unset, so a change to
/// either one diverges from its model in silence.
///
/// The gate has to be *the value the override actually takes*, not
/// `#[cfg(not(memspan_class_probe))]`: a bare name predicate matches only a
/// valueless cfg, so it stays false under `--cfg memspan_class_probe="8"` and
/// the assertion would fire on every sweep build. Enumerating the five valued
/// arms per backend would work, but it restates the set below twenty-five times
/// and each copy can drift from it. Reading the selected value is exact by
/// construction: the assertion is skipped in precisely the builds where the
/// override moved the width, because it is the same constant that moved it.
///
/// # What it does not cover
///
/// An ambient `RUSTFLAGS` that sets this cfg skips the assertions *and* changes
/// the width, so the assertions cannot see it. `ci/check_probe_override.py`
/// covers that by observing the flags of a real build; see its header for the
/// residual.
#[cfg(any(
  all(target_arch = "aarch64", target_feature = "neon"),
  all(target_arch = "x86", target_feature = "sse2"),
  all(target_arch = "x86_64", target_feature = "sse2"),
  all(target_arch = "wasm32", target_feature = "simd128"),
))]
pub(crate) const CLASS_PROBE_OVERRIDE: usize = cfg_select! {
  memspan_class_probe = "4" => 4usize,
  memspan_class_probe = "8" => 8usize,
  memspan_class_probe = "16" => 16usize,
  memspan_class_probe = "32" => 32usize,
  memspan_class_probe = "64" => 64usize,
  _ => 0usize,
};

/// Selects the scalar-probe width for a SIMD backend's ASCII-class kernels.
///
/// `default` is the width the backend ships with. `chunk` is its vector width,
/// and also a hard upper bound: the kernels return early on `len < chunk`
/// before slicing `&input[..probe]`, so a probe wider than a chunk could index
/// past the end.
///
/// [`CLASS_PROBE_OVERRIDE`] overrides the default. It exists so the probe-sweep
/// workflow can produce a comparison table for the backends this host cannot
/// time, and it is a **measurement hook, not a tuning API**: with the cfg unset
/// every backend keeps the width it ships with, and the generated code is
/// unchanged.
///
/// # Why this is arch-gated
///
/// Every call site lives in a SIMD backend module, and each of those modules is
/// itself `cfg`-gated. On a target where none of them compiles — powerpc64,
/// riscv64gc, s390x, wasm32 without `simd128`, all of which this crate's `cross`
/// job builds — an ungated helper here is dead code, and that job sets
/// `RUSTFLAGS=-Dwarnings`, so `dead_code` is a hard build failure rather than a
/// warning. The gate below is the union of the module gates and has to be kept
/// in step with them; `#[allow(dead_code)]` would silence the symptom and throw
/// away which targets it was protecting.
#[cfg(any(
  all(target_arch = "aarch64", target_feature = "neon"),
  all(target_arch = "x86", target_feature = "sse2"),
  all(target_arch = "x86_64", target_feature = "sse2"),
  all(target_arch = "wasm32", target_feature = "simd128"),
))]
#[inline(always)]
pub(crate) const fn class_probe(default: usize, chunk: usize) -> usize {
  // `0` has to keep meaning "no override", because that is what tells this
  // function to use `default` *and* what tells every backend its shipped-width
  // assertion applies. Editing the `_` arm above to `_ => 32usize` gets both
  // wrong at once and nothing else catches it: every backend silently probes
  // 32, and every backend's assertion sees a non-zero override and stands down.
  //
  // This is the crate's only `cfg` predicate on the override's *values*, and it
  // is directly under the arms it mirrors. Adding an arm there without adding
  // it here fails a sweep build at that value rather than passing quietly, so
  // the drift that this restatement admits is the loud direction. Living inside
  // the function body also means it inherits the arch gate above instead of
  // carrying a third copy of it.
  #[cfg(not(any(
    memspan_class_probe = "4",
    memspan_class_probe = "8",
    memspan_class_probe = "16",
    memspan_class_probe = "32",
    memspan_class_probe = "64",
  )))]
  const _: () = assert!(
    CLASS_PROBE_OVERRIDE == 0,
    "with `memspan_class_probe` unset the override must be 0, or every \
     backend's shipped-width assertion silently disables itself"
  );

  let probe = if CLASS_PROBE_OVERRIDE == 0 {
    default
  } else {
    CLASS_PROBE_OVERRIDE
  };

  // Clamp rather than reject, so one sweep value can be handed to every
  // backend at once: `64` means "a whole chunk" on AVX-512 and stays 16 on
  // SSE2 instead of failing the build.
  if probe > chunk { chunk } else { probe }
}

/// Measurement hook override for needle kernels (`skip_until`, `skip_while`),
/// or `None` when `--cfg memspan_needle_probe` is unset. `Some(0)` disables
/// the scalar probe entirely.
#[cfg(any(
  all(target_arch = "aarch64", target_feature = "neon"),
  all(target_arch = "x86", target_feature = "sse2"),
  all(target_arch = "x86_64", target_feature = "sse2"),
  all(target_arch = "wasm32", target_feature = "simd128"),
))]
pub(crate) const NEEDLE_PROBE_OVERRIDE: Option<usize> = cfg_select! {
  memspan_needle_probe = "0" => Some(0usize),
  memspan_needle_probe = "4" => Some(4usize),
  memspan_needle_probe = "8" => Some(8usize),
  memspan_needle_probe = "16" => Some(16usize),
  memspan_needle_probe = "32" => Some(32usize),
  memspan_needle_probe = "64" => Some(64usize),
  _ => None,
};

/// Selects the scalar-probe width for a SIMD backend's needle kernels, clamped
/// to `chunk`.
#[cfg(any(
  all(target_arch = "aarch64", target_feature = "neon"),
  all(target_arch = "x86", target_feature = "sse2"),
  all(target_arch = "x86_64", target_feature = "sse2"),
  all(target_arch = "wasm32", target_feature = "simd128"),
))]
#[inline(always)]
pub(crate) const fn needle_probe(default: usize, chunk: usize) -> usize {
  #[cfg(not(any(
    memspan_needle_probe = "0",
    memspan_needle_probe = "4",
    memspan_needle_probe = "8",
    memspan_needle_probe = "16",
    memspan_needle_probe = "32",
    memspan_needle_probe = "64",
  )))]
  const _: () = assert!(
    NEEDLE_PROBE_OVERRIDE.is_none(),
    "with `memspan_needle_probe` unset the override must be None"
  );

  let probe = match NEEDLE_PROBE_OVERRIDE {
    Some(w) => w,
    None => default,
  };
  if probe > chunk { chunk } else { probe }
}

/// Measurement hook override for nibble-table class kernels, or `None` when
/// `--cfg memspan_table_probe` is unset. `Some(0)` disables the scalar probe.
#[cfg(any(
  all(target_arch = "aarch64", target_feature = "neon"),
  all(target_arch = "x86_64", target_feature = "sse2"),
  all(target_arch = "wasm32", target_feature = "simd128"),
))]
pub(crate) const TABLE_PROBE_OVERRIDE: Option<usize> = cfg_select! {
  memspan_table_probe = "0" => Some(0usize),
  memspan_table_probe = "4" => Some(4usize),
  memspan_table_probe = "8" => Some(8usize),
  memspan_table_probe = "16" => Some(16usize),
  memspan_table_probe = "32" => Some(32usize),
  memspan_table_probe = "64" => Some(64usize),
  _ => None,
};

/// Selects the scalar-probe width for a table backend's nibble-table class
/// kernels, clamped to `chunk`.
#[cfg(any(
  all(target_arch = "aarch64", target_feature = "neon"),
  all(target_arch = "x86_64", target_feature = "sse2"),
  all(target_arch = "wasm32", target_feature = "simd128"),
))]
#[inline(always)]
pub(crate) const fn table_probe(default: usize, chunk: usize) -> usize {
  #[cfg(not(any(
    memspan_table_probe = "0",
    memspan_table_probe = "4",
    memspan_table_probe = "8",
    memspan_table_probe = "16",
    memspan_table_probe = "32",
    memspan_table_probe = "64",
  )))]
  const _: () = assert!(
    TABLE_PROBE_OVERRIDE.is_none(),
    "with `memspan_table_probe` unset the override must be None"
  );

  let probe = match TABLE_PROBE_OVERRIDE {
    Some(w) => w,
    None => default,
  };
  if probe > chunk { chunk } else { probe }
}

/// Measurement hook override for table-vs-compare cost bars (`TABLE_MIN`,
/// `TABLE_MIN_UNIVERSAL`, `SCALAR_TABLE_MIN`), or `None` when
/// `--cfg memspan_table_min` is unset. `"0"` maps to `Some(0)` (tables
/// everywhere); `"255"` maps to `Some(usize::MAX)` (explicitly disables tables
/// for every class regardless of cost).
pub(crate) const TABLE_MIN_OVERRIDE: Option<usize> = cfg_select! {
  memspan_table_min = "0" => Some(0usize),
  memspan_table_min = "3" => Some(3usize),
  memspan_table_min = "4" => Some(4usize),
  memspan_table_min = "5" => Some(5usize),
  memspan_table_min = "6" => Some(6usize),
  memspan_table_min = "7" => Some(7usize),
  memspan_table_min = "8" => Some(8usize),
  memspan_table_min = "255" => Some(usize::MAX),
  _ => None,
};

/// Selects a table cost bar (`TABLE_MIN`, `TABLE_MIN_UNIVERSAL`, or
/// `SCALAR_TABLE_MIN`).
#[inline(always)]
pub(crate) const fn table_min(default: usize) -> usize {
  #[cfg(not(any(
    memspan_table_min = "0",
    memspan_table_min = "3",
    memspan_table_min = "4",
    memspan_table_min = "5",
    memspan_table_min = "6",
    memspan_table_min = "7",
    memspan_table_min = "8",
    memspan_table_min = "255",
  )))]
  const _: () = assert!(
    TABLE_MIN_OVERRIDE.is_none(),
    "with `memspan_table_min` unset the override must be None"
  );

  match TABLE_MIN_OVERRIDE {
    Some(v) => v,
    None => default,
  }
}

// ── the scalar tier's skip_until ─────────────────────────────────────────────

/// `skip_until`'s answer at the scalar tier, and on a target without a SIMD
/// tier: the word search where it fits the needle set and the input is long
/// enough, else the set's own byte loop.
#[inline(always)]
pub(crate) fn scalar_skip_until<Nd: Needles>(input: &[u8], needles: Nd) -> Option<usize> {
  // The length first: a short input never reads the set's metadata (14bebe5).
  if input.len() >= swar::MIN_LEN {
    let set = NeedleSet::of(&needles);
    if swar::fits(set) {
      return swar::tail_find(input, set);
    }
  }
  needles.tail_find(input)
}

/// Scalar byte-pair loop: returns the lowest `i` with `i + 1 < input.len()`
/// where `input[i] == first && input[i + 1] == second`, or `None`.
#[inline(always)]
pub(crate) fn find_pair_scalar(input: &[u8], first: u8, second: u8) -> Option<usize> {
  let next = input.get(1..)?;
  for (i, (&a, &b)) in input.iter().zip(next.iter()).enumerate() {
    if a == first && b == second {
      return Some(i);
    }
  }
  None
}

/// `skip_until_pair`'s answer at the scalar tier, and on a target without a
/// SIMD tier: 64-bit SWAR on inputs of at least 9 bytes, else a byte loop.
#[inline(always)]
pub(crate) fn scalar_skip_until_pair(input: &[u8], first: u8, second: u8) -> Option<usize> {
  if input.len() >= swar::PAIR_MIN_LEN {
    return swar::find_pair(input, first, second);
  }
  find_pair_scalar(input, first, second)
}

// ── x86/x86_64 dispatch helpers ──────────────────────────────────────────────

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
fn dispatch_skip_until_pair_x86(p: Proven, input: &[u8], first: u8, second: u8) -> Option<usize> {
  #[cfg(target_arch = "x86_64")]
  {
    if p.avx512() && input.len() >= 65 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx512);
      // SAFETY: `p.avx512()` holds only for an AVX-512 tier's proof (`Proven`),
      // and that tier proves the Ice Lake set, the features this kernel is
      // compiled with (`Tier`'s invariant).
      return unsafe { avx512::skip_until_pair(input, first, second) };
    }
    if p.avx2() && input.len() >= 33 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
      // SAFETY: `p.avx2()` holds only for an AVX2 or an AVX-512 tier's proof,
      // and both prove the x86-64-v3 set, the features this kernel is compiled
      // with (`Tier`'s invariant).
      return unsafe { avx2::skip_until_pair(input, first, second) };
    }
  }
  // `memspan_disable_sse2` keeps every input off the SSE2 kernels, whatever
  // the tier, so inputs that would reach one run the scalar path instead.
  if !p.sse2() || cfg!(memspan_disable_sse2) {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
    return cold_run(|| scalar_skip_until_pair(input, first, second));
  }
  #[cfg(memspan_tier_probe)]
  crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
  // SAFETY: `p.sse2()` holds here, since the scalar arm returned otherwise, and
  // every tier with SSE2's bit proves SSE2, the feature this kernel is
  // compiled with (`Tier`'s invariant).
  unsafe { sse2::skip_until_pair(input, first, second) }
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
fn dispatch_skip_until_x86<Nd: Needles>(p: Proven, input: &[u8], needles: Nd) -> Option<usize> {
  #[cfg(target_arch = "x86_64")]
  {
    if p.avx512() && input.len() >= 64 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx512);
      // SAFETY: `p.avx512()` holds only for an AVX-512 tier's proof (`Proven`),
      // and that tier proves the Ice Lake set, the features this kernel is
      // compiled with (`Tier`'s invariant).
      return unsafe { avx512::skip_until(input, needles) };
    }
    if p.avx2() && input.len() >= 32 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
      // SAFETY: `p.avx2()` holds only for an AVX2 or an AVX-512 tier's proof,
      // and both prove the x86-64-v3 set, the features this kernel is compiled
      // with (`Tier`'s invariant).
      return unsafe { avx2::skip_until(input, needles) };
    }
  }
  // `memspan_disable_sse2` keeps every input off the SSE2 kernels, whatever
  // the tier, as 0.1.3's dispatcher did: inputs that would reach one run the
  // scalar path instead.
  if !p.sse2() || cfg!(memspan_disable_sse2) {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
    return cold_run(|| scalar_skip_until(input, needles));
  }
  #[cfg(memspan_tier_probe)]
  crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
  // A slice's SSE2 kernel holds a mask for every set size. Inlined at a call
  // site it takes registers from the hot AVX2 path. On `ColdNeedles` its
  // instance has no other caller, so it stays inside `cold_run`, one call. A
  // fixed set's call below stays inline.
  #[cfg(target_arch = "x86_64")]
  if !crate::needles::fixed_count(&needles) {
    return cold_run(|| {
      // SAFETY: `p.sse2()` holds here, since the scalar arm returned
      // otherwise, and every tier with SSE2's bit proves SSE2, the feature
      // this kernel is compiled with (`Tier`'s invariant). `cold_run` runs this
      // closure once, at once, on this thread, so that still holds when it
      // runs. `ColdNeedles` only forwards: the kernel reads the same set.
      unsafe { sse2::skip_until(input, crate::needles::ColdNeedles(needles)) }
    });
  }
  // SAFETY: `p.sse2()` holds here, since the scalar arm returned otherwise, and
  // every tier with SSE2's bit proves SSE2, the feature this kernel is
  // compiled with (`Tier`'s invariant).
  unsafe { sse2::skip_until(input, needles) }
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
fn dispatch_skip_while_x86<Nd: Needles>(p: Proven, input: &[u8], needles: Nd) -> usize {
  #[cfg(target_arch = "x86_64")]
  {
    if p.avx512() && input.len() >= 64 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx512);
      // SAFETY: `p.avx512()` holds only for an AVX-512 tier's proof (`Proven`),
      // and that tier proves the Ice Lake set, the features this kernel is
      // compiled with (`Tier`'s invariant).
      return unsafe { avx512::skip_while(input, needles) };
    }
    if p.avx2() && input.len() >= 32 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
      // SAFETY: `p.avx2()` holds only for an AVX2 or an AVX-512 tier's proof,
      // and both prove the x86-64-v3 set, the features this kernel is compiled
      // with (`Tier`'s invariant).
      return unsafe { avx2::skip_while(input, needles) };
    }
  }
  // `memspan_disable_sse2` keeps every input off the SSE2 kernels, whatever
  // the tier, as 0.1.3's dispatcher did: inputs that would reach one run the
  // scalar path instead.
  if !p.sse2() || cfg!(memspan_disable_sse2) {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
    return cold_prefix_len(input, &needles);
  }
  #[cfg(memspan_tier_probe)]
  crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
  // A slice's SSE2 kernel holds a mask for every set size. Inlined at a call
  // site it takes registers from the hot AVX2 path. On `ColdNeedles` its
  // instance has no other caller, so it stays inside `cold_run`, one call. A
  // fixed set's call below stays inline.
  #[cfg(target_arch = "x86_64")]
  if !crate::needles::fixed_count(&needles) {
    return cold_run(|| {
      // SAFETY: `p.sse2()` holds here, since the scalar arm returned
      // otherwise, and every tier with SSE2's bit proves SSE2, the feature
      // this kernel is compiled with (`Tier`'s invariant). `cold_run` runs this
      // closure once, at once, on this thread, so that still holds when it
      // runs. `ColdNeedles` only forwards: the kernel reads the same set.
      unsafe { sse2::skip_while(input, crate::needles::ColdNeedles(needles)) }
    });
  }
  // SAFETY: `p.sse2()` holds here, since the scalar arm returned otherwise, and
  // every tier with SSE2's bit proves SSE2, the feature this kernel is
  // compiled with (`Tier`'s invariant).
  unsafe { sse2::skip_while(input, needles) }
}

#[inline]
pub(crate) fn count_matches_scalar<Nd: Needles>(input: &[u8], needles: Nd) -> usize {
  input
    .iter()
    .filter(|&&b| needles.tail_find(core::slice::from_ref(&b)).is_some())
    .count()
}

#[inline]
pub(crate) fn find_last_scalar<Nd: Needles>(input: &[u8], needles: Nd) -> Option<usize> {
  let mut last = None;
  for (i, &b) in input.iter().enumerate() {
    if needles.tail_find(core::slice::from_ref(&b)).is_some() {
      last = Some(i);
    }
  }
  last
}

// ── The SIMD kernels' unreachable `else` arms ───────────────────────────────
//
// Every vector load in a kernel goes through a bounds-checked helper whose
// `None` the kernel's loop condition already rules out. The `else` arm still
// returns the scalar answer, so it would be correct if it were reached. These
// are `#[cold]`: LLVM does not inline a cold call site unless the callee is
// tiny, so each arm stays one call and the kernels keep their size and their
// short-input overhead. They are `#[inline]`, not `inline(never)`: that gives
// every caller's codegen unit its own copy with internal linkage, where LLVM
// infers that it cannot unwind, so the link-time no-panic proofs hold without
// fat LTO. A shared `inline(never)` copy lives in another unit and keeps an
// unwind edge. They are gated on the union of the SIMD backend modules'
// gates.

/// The `else` arm of a class kernel: `prefix_len(input)`.
///
/// Generic over the scan, not a `fn` pointer, so the optimiser sees the scan it
/// calls; with `#[inline]`, each caller's unit holds its own copy (see above).
#[cfg(any(
  all(target_arch = "aarch64", target_feature = "neon"),
  all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
  ),
  all(target_arch = "wasm32", target_feature = "simd128"),
))]
#[cold]
#[inline]
pub(crate) fn cold_prefix_len_with<F: Fn(&[u8]) -> usize>(input: &[u8], prefix_len: F) -> usize {
  prefix_len(input)
}

/// The `else` arm of a `skip_until_class` kernel: `find(input)`. Generic for
/// the same reason as [`cold_prefix_len_with`].
#[cfg(any(
  all(target_arch = "aarch64", target_feature = "neon"),
  all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
  ),
  all(target_arch = "wasm32", target_feature = "simd128"),
))]
#[cold]
#[inline]
pub(crate) fn cold_find_with<F: Fn(&[u8]) -> Option<usize>>(
  input: &[u8],
  find: F,
) -> Option<usize> {
  find(input)
}

/// The `else` arm of a `skip_until` kernel.
#[cfg(any(
  all(target_arch = "aarch64", target_feature = "neon"),
  all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
  ),
  all(target_arch = "wasm32", target_feature = "simd128"),
))]
#[cold]
#[inline]
pub(crate) fn cold_tail_find<Nd: Needles>(input: &[u8], needles: &Nd) -> Option<usize> {
  needles.tail_find(input)
}

/// The `else` arm of a `skip_until_pair` kernel.
#[cfg(any(
  all(target_arch = "aarch64", target_feature = "neon"),
  all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
  ),
  all(target_arch = "wasm32", target_feature = "simd128"),
))]
#[cold]
#[inline]
pub(crate) fn cold_find_pair(input: &[u8], first: u8, second: u8) -> Option<usize> {
  find_pair_scalar(input, first, second)
}

/// The `else` arm of a `skip_while` kernel.
#[cfg(any(
  all(target_arch = "aarch64", target_feature = "neon"),
  all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
  ),
  all(target_arch = "wasm32", target_feature = "simd128"),
))]
#[cold]
#[inline]
pub(crate) fn cold_prefix_len<Nd: Needles>(input: &[u8], needles: &Nd) -> usize {
  needles.prefix_len(input)
}

/// The `else` arm of a `count_matches` kernel.
#[cfg(any(
  all(target_arch = "aarch64", target_feature = "neon"),
  all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
  ),
  all(target_arch = "wasm32", target_feature = "simd128"),
))]
#[cold]
#[inline]
pub(crate) fn cold_count_matches<Nd: Needles>(input: &[u8], needles: &Nd) -> usize {
  count_matches_scalar(input, needles)
}

/// The `else` arm of a `find_last` kernel.
#[cfg(any(
  all(target_arch = "aarch64", target_feature = "neon"),
  all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
  ),
  all(target_arch = "wasm32", target_feature = "simd128"),
))]
#[cold]
#[inline]
pub(crate) fn cold_find_last<Nd: Needles>(input: &[u8], needles: &Nd) -> Option<usize> {
  find_last_scalar(input, needles)
}

/// Runs `f` out of every call site: a dispatcher's cold arms. On x86 these are
/// the scalar arm, which runs only at the scalar tier (an explicit
/// `Tier::scalar()`, or `Tier::current` under `memspan_force_scalar`) or under
/// `memspan_disable_sse2`, and on x86_64 a slice set's SSE2 arm. `#[cold]`
/// keeps the call, and what `f` calls, out of the caller; `#[inline]` gives
/// each codegen unit its own copy, so the no-panic proof holds without fat LTO
/// (see above).
#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[cold]
#[inline]
pub(crate) fn cold_run<R>(f: impl FnOnce() -> R) -> R {
  f()
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
fn dispatch_count_matches_x86<Nd: Needles>(p: Proven, input: &[u8], needles: Nd) -> usize {
  #[cfg(target_arch = "x86_64")]
  {
    if p.avx512() {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx512);
      // SAFETY: `p.avx512()` holds only for an AVX-512 tier's proof (`Proven`),
      // and that tier proves the Ice Lake set, the features this kernel is
      // compiled with (`Tier`'s invariant).
      return unsafe { avx512::count_matches(input, needles) };
    }
    if p.avx2() {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
      // SAFETY: `p.avx2()` holds only for an AVX2 or an AVX-512 tier's proof,
      // and both prove the x86-64-v3 set, the features this kernel is compiled
      // with (`Tier`'s invariant).
      return unsafe { avx2::count_matches(input, needles) };
    }
  }
  // `memspan_disable_sse2` keeps every input off the SSE2 kernels, whatever
  // the tier, as 0.1.3's dispatcher did: inputs that would reach one run the
  // scalar path instead.
  if !p.sse2() || cfg!(memspan_disable_sse2) {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
    return cold_count_matches(input, &needles);
  }
  #[cfg(memspan_tier_probe)]
  crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
  // SAFETY: `p.sse2()` holds here, since the scalar arm returned otherwise, and
  // every tier with SSE2's bit proves SSE2, the feature this kernel is
  // compiled with (`Tier`'s invariant).
  unsafe { sse2::count_matches(input, needles) }
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
fn dispatch_find_last_x86<Nd: Needles>(p: Proven, input: &[u8], needles: Nd) -> Option<usize> {
  #[cfg(target_arch = "x86_64")]
  {
    if p.avx512() {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx512);
      // SAFETY: `p.avx512()` holds only for an AVX-512 tier's proof (`Proven`),
      // and that tier proves the Ice Lake set, the features this kernel is
      // compiled with (`Tier`'s invariant).
      return unsafe { avx512::find_last(input, needles) };
    }
    if p.avx2() {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
      // SAFETY: `p.avx2()` holds only for an AVX2 or an AVX-512 tier's proof,
      // and both prove the x86-64-v3 set, the features this kernel is compiled
      // with (`Tier`'s invariant).
      return unsafe { avx2::find_last(input, needles) };
    }
  }
  // `memspan_disable_sse2` keeps every input off the SSE2 kernels, whatever
  // the tier, as 0.1.3's dispatcher did: inputs that would reach one run the
  // scalar path instead.
  if !p.sse2() || cfg!(memspan_disable_sse2) {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
    return cold_find_last(input, &needles);
  }
  #[cfg(memspan_tier_probe)]
  crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
  // SAFETY: `p.sse2()` holds here, since the scalar arm returned otherwise, and
  // every tier with SSE2's bit proves SSE2, the feature this kernel is
  // compiled with (`Tier`'s invariant).
  unsafe { sse2::find_last(input, needles) }
}

/// Selects the right SIMD tier for a specialized ASCII-class function on x86/x86_64.
///
/// `$tier` is a tier source, called only past the short-input exit: below one
/// SSE2 chunk no kernel runs, so a plain scan never consults [`Tier::current`]
/// for such an input.
#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
macro_rules! x86_class_dispatch {
  (
    $plain:expr,
    $tier:expr,
    $input:expr,
    $scalar:expr,
    $probe8_fail:expr,
    $sse2_mod:ident :: $sse2_fn:ident,
    $avx2_mod:ident :: $avx2_fn:ident,
    $avx512_mod:ident :: $avx512_fn:ident
  ) => {{
    if $input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return $scalar($input);
    }
    const INLINE_PROBE: usize = if CLASS_PROBE_OVERRIDE == 0 { 8 } else { 0 };
    if INLINE_PROBE > 0
      && let Some(head) = $input.first_chunk::<8>()
    {
      let fail: u64 = $probe8_fail(head);
      if fail != 0 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return (fail.trailing_zeros() / 8) as usize;
      }
    }
    #[cfg(target_arch = "x86_64")]
    if $plain && $input.len() < 32 && !cfg!(memspan_force_scalar) && !cfg!(memspan_disable_sse2) {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
      // SAFETY: `target_feature = "sse2"` is compile-time enabled on this
      // target (`x86_64` baseline), and `Tier::current()` is always at least
      // SSE2 when neither `memspan_force_scalar` nor `memspan_disable_sse2` is set.
      return unsafe { $sse2_mod::$sse2_fn::<INLINE_PROBE>($input) };
    }
    let p = $tier();
    #[cfg(target_arch = "x86_64")]
    {
      if p.avx512() && $input.len() >= 64 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx512);
        // SAFETY: `p.avx512()` holds only for an AVX-512 tier's proof
        // (`Proven`), and that tier proves the Ice Lake set, the features this
        // kernel is compiled with (`Tier`'s invariant).
        return unsafe { $avx512_mod::$avx512_fn::<INLINE_PROBE>($input) };
      }
      if p.avx2() && $input.len() >= 32 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
        // SAFETY: `p.avx2()` holds only for an AVX2 or an AVX-512 tier's
        // proof, and both prove the x86-64-v3 set, the features this kernel is
        // compiled with (`Tier`'s invariant).
        return unsafe { $avx2_mod::$avx2_fn::<INLINE_PROBE>($input) };
      }
    }
    // `memspan_disable_sse2` keeps every input off the SSE2 kernels, whatever
    // the tier, as 0.1.3's dispatcher did: inputs that would reach one run the
    // scalar path instead.
    if !p.sse2() || cfg!(memspan_disable_sse2) {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return cold_run(|| $scalar($input));
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
    // SAFETY: `p.sse2()` holds here, since the scalar arm returned otherwise,
    // and every tier with SSE2's bit proves SSE2, the feature this kernel is
    // compiled with (`Tier`'s invariant).
    unsafe { $sse2_mod::$sse2_fn::<INLINE_PROBE>($input) }
  }};
}

/// Returns the index of the first byte in `input` that matches any of `needles`.
///
/// Dispatches to AVX-512BW / AVX2 / SSE2 (x86_64), NEON (aarch64), or
/// WASM SIMD128 (wasm32) depending on what the CPU supports at runtime.
/// Falls back to a scalar loop on unsupported targets or when SIMD is
/// disabled via `memspan_force_scalar`.
///
/// Runs at [`Tier::current`]; [`skip_until_with`] takes the tier.
#[inline(always)]
pub fn skip_until<Nd>(input: &[u8], needles: Nd) -> Option<usize>
where
  Nd: Needles,
{
  skip_until_from::<true, _, _>(Proven::current, input, needles)
}

/// [`skip_until`] at an explicit [`Tier`]: the same answer, from only the kernels
/// `tier` proves. Take the tier once, with [`Tier::current`], to keep the CPU
/// detection out of a hot loop.
#[inline(always)]
pub fn skip_until_with<Nd>(tier: Tier, input: &[u8], needles: Nd) -> Option<usize>
where
  Nd: Needles,
{
  skip_until_from::<false, _, _>(move || tier.proven(), input, needles)
}

/// [`skip_until_with`]'s body. It asks for the tier only where a kernel needs it,
/// after the early exits, so the original `skip_until` never consults
/// [`Tier::current`] for an input those exits answer.
#[inline(always)]
fn skip_until_from<const PLAIN: bool, Nd, T>(tier: T, input: &[u8], needles: Nd) -> Option<usize>
where
  Nd: Needles,
  T: FnOnce() -> Proven,
{
  // The canary: under `--cfg memspan_canary_overread`, which no shipped build
  // sets, every call reads the byte one past the end of `input` before any
  // tier is chosen. CI builds it in to prove that miri, ASan, memcheck and the
  // fuzz build each report an over-read; see `.github/workflows/ci.yml`.
  #[cfg(memspan_canary_overread)]
  if !input.is_empty() {
    // SAFETY: none. This is the deliberate defect: `input` ends at
    // `input.len()`, and this reads the byte at that offset.
    let past = unsafe { core::ptr::read_volatile(input.as_ptr().add(input.len())) };
    // Used, or an aarch64 build loads it into the zero register, and Valgrind
    // drops such a load before memcheck has seen it.
    core::hint::black_box(past);
  }

  cfg_select! {
    all(target_arch = "aarch64", target_feature = "neon") => {
      if needles.needle_count() == 0 { return None; }
      if input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return needles.tail_find(input);
      }
      if NEEDLE_PROBE_OVERRIDE.is_none()
        && input.len() > 64
        && crate::needles::fixed_count(&needles)
        && (2..=8).contains(&needles.needle_count())
      {
        let set = NeedleSet::of(&needles);
        if !set.non_ascii()
          && let Some(head) = input.first_chunk::<8>()
          && let Some(hit) = swar::probe8_until(head, set.bytes())
        {
          #[cfg(memspan_tier_probe)]
          crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
          return Some(hit);
        }
      }
      if tier().neon() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
        return neon::skip_until(input, needles);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      scalar_skip_until(input, needles)
    }
    all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2") => {
      if needles.needle_count() == 0 { return None; }
      if input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return needles.tail_find(input);
      }
      if NEEDLE_PROBE_OVERRIDE.is_none() {
        if !crate::needles::fixed_count(&needles) {
          let set = NeedleSet::of(&needles);
          if set.bytes().len() <= 8
            && let Some(head) = input.first_chunk::<8>()
            && let Some(hit) = needles.tail_find(head)
          {
            #[cfg(memspan_tier_probe)]
            crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
            return Some(hit);
          }
        } else if input.len() > 64 && (2..=8).contains(&needles.needle_count()) {
          let set = NeedleSet::of(&needles);
          if !set.non_ascii()
            && let Some(head) = input.first_chunk::<8>()
            && let Some(hit) = swar::probe8_until(head, set.bytes())
          {
            #[cfg(memspan_tier_probe)]
            crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
            return Some(hit);
          }
        }
      }
      #[cfg(target_arch = "x86_64")]
      if PLAIN
        && input.len() < 32
        && !cfg!(memspan_force_scalar)
        && !cfg!(memspan_disable_sse2)
      {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
        if !crate::needles::fixed_count(&needles) {
          return cold_run(|| {
            // SAFETY: `target_feature = "sse2"` is compile-time enabled on this
            // target (`x86_64` baseline), and `cold_run` runs this closure once
            // on this thread.
            unsafe { sse2::skip_until(input, crate::needles::ColdNeedles(needles)) }
          });
        }
        // SAFETY: `target_feature = "sse2"` is compile-time enabled on this
        // target (`x86_64` baseline).
        return unsafe { sse2::skip_until(input, needles) };
      }
      dispatch_skip_until_x86(tier(), input, needles)
    }
    target_arch = "wasm32" => {
      #[cfg(not(target_feature = "simd128"))]
      let _ = tier;
      if needles.needle_count() == 0 { return None; }
      if input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return needles.tail_find(input);
      }
      #[cfg(target_feature = "simd128")]
      if tier().simd128() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
        return simd128::skip_until(input, needles);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      scalar_skip_until(input, needles)
    }
    _ => {
      let _ = tier;
      if needles.needle_count() == 0 { return None; }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      scalar_skip_until(input, needles)
    }
  }
}

/// Returns the lowest index `i` with `i + 1 < input.len()` such that
/// `input[i] == first && input[i + 1] == second`, or `None`.
///
/// Dispatches to AVX-512BW / AVX2 / SSE2 (x86_64), NEON (aarch64), or
/// WASM SIMD128 (wasm32) depending on what the CPU supports at runtime,
/// falling back to a 64-bit SWAR loop on inputs of at least 9 bytes and a
/// byte loop below that.
///
/// # Examples
///
/// ```
/// use memspan::skip_until_pair;
///
/// assert_eq!(skip_until_pair(b"Host: example.com\r\n", b'\r', b'\n'), Some(17));
/// assert_eq!(skip_until_pair(b"\r\r\n", b'\r', b'\n'), Some(1));
/// assert_eq!(skip_until_pair(b"aaa", b'a', b'a'), Some(0));
/// assert_eq!(skip_until_pair(b"no crlf here\r", b'\r', b'\n'), None);
/// assert_eq!(skip_until_pair(b"", b'\r', b'\n'), None);
/// ```
///
/// Runs at [`Tier::current`]; [`skip_until_pair_with`] takes the tier.
#[inline(always)]
pub fn skip_until_pair(input: &[u8], first: u8, second: u8) -> Option<usize> {
  skip_until_pair_from::<true, _>(Proven::current, input, first, second)
}

/// [`skip_until_pair`] at an explicit [`Tier`]: the same answer, from only the
/// kernels `tier` proves. Take the tier once, with [`Tier::current`], to keep
/// the CPU detection out of a hot loop.
#[inline(always)]
pub fn skip_until_pair_with(tier: Tier, input: &[u8], first: u8, second: u8) -> Option<usize> {
  skip_until_pair_from::<false, _>(move || tier.proven(), input, first, second)
}

/// [`skip_until_pair_with`]'s body. It asks for the tier only where a kernel
/// needs it, past the short-input exit, so [`skip_until_pair`] never consults
/// [`Tier::current`] for an input that exit answers.
#[inline(always)]
fn skip_until_pair_from<const PLAIN: bool, T>(
  tier: T,
  input: &[u8],
  first: u8,
  second: u8,
) -> Option<usize>
where
  T: FnOnce() -> Proven,
{
  cfg_select! {
    all(target_arch = "aarch64", target_feature = "neon") => {
      if input.len() < 17 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return scalar_skip_until_pair(input, first, second);
      }
      if tier().neon() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
        return neon::skip_until_pair(input, first, second);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      scalar_skip_until_pair(input, first, second)
    }
    all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2") => {
      if input.len() < 17 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return scalar_skip_until_pair(input, first, second);
      }
      #[cfg(target_arch = "x86_64")]
      if PLAIN
        && input.len() < 33
        && !cfg!(memspan_force_scalar)
        && !cfg!(memspan_disable_sse2)
      {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
        // SAFETY: `target_feature = "sse2"` is compile-time enabled on this
        // target (`x86_64` baseline), and `Tier::current()` is always at least
        // SSE2 when neither `memspan_force_scalar` nor `memspan_disable_sse2` is set.
        return unsafe { sse2::skip_until_pair(input, first, second) };
      }
      dispatch_skip_until_pair_x86(tier(), input, first, second)
    }
    target_arch = "wasm32" => {
      #[cfg(not(target_feature = "simd128"))]
      let _ = tier;
      if input.len() < 17 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return scalar_skip_until_pair(input, first, second);
      }
      #[cfg(target_feature = "simd128")]
      if tier().simd128() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
        return simd128::skip_until_pair(input, first, second);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      scalar_skip_until_pair(input, first, second)
    }
    _ => {
      let _ = tier;
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      scalar_skip_until_pair(input, first, second)
    }
  }
}

/// Returns the index of the first byte in `input` that matches any of `needles`
/// or is not ASCII (`0x80..=0xFF`).
///
/// This is [`skip_until`] with every non-ASCII byte added to the needle set,
/// and it dispatches the same way: the same tiers, thresholds and loops. Each
/// SIMD chunk costs at most one vector compare and one OR more than in
/// [`skip_until`] (one OR on SSE2, AVX2, and SIMD128; one mask extract
/// `vpmovb2m` and one OR on AVX-512BW). At the scalar
/// tier, and on a target with no SIMD tier, an input of 16 bytes or more with
/// at most three needles takes the word search, which tests the needles and
/// the high bit in one pass. Anything else takes the input 64 bytes at a time:
/// the needle search, then an ASCII check of the bytes before the needle it
/// found.
///
/// An empty `needles` finds the first non-ASCII byte. A non-ASCII needle is
/// redundant, because every non-ASCII byte already stops the scan.
///
/// The typical caller is a lexer whose input must be UTF-8. It scans for its
/// delimiters with this function, and where the scan stops on a non-ASCII byte
/// it measures the run with [`skip_non_ascii`] and validates it, for example
/// with [`core::str::from_utf8`]. A maximal non-ASCII run holds whole sequences
/// when it is valid, because no UTF-8 sequence contains an ASCII byte. memspan
/// itself does no UTF-8 validation.
///
/// # Examples
///
/// ```
/// use memspan::{skip_non_ascii, skip_until_or_non_ascii};
///
/// // Whichever comes first: a needle, or a non-ASCII byte.
/// assert_eq!(skip_until_or_non_ascii("say \"caf\u{e9}\"".as_bytes(), *b"\"\\"), Some(4));
/// assert_eq!(skip_until_or_non_ascii("caf\u{e9} \"x\"".as_bytes(), *b"\"\\"), Some(3));
///
/// // No needles: the first non-ASCII byte, if any.
/// assert_eq!(skip_until_or_non_ascii("caf\u{e9}".as_bytes(), []), Some(3));
/// assert_eq!(skip_until_or_non_ascii(b"plain", []), None);
///
/// // The length of a string body that ends at `"` and must be UTF-8.
/// fn string_body_len(src: &[u8]) -> Option<usize> {
///   let mut pos = 0;
///   loop {
///     pos += skip_until_or_non_ascii(&src[pos..], b'"')?;
///     if src[pos] == b'"' {
///       return Some(pos);
///     }
///     let run = skip_non_ascii(&src[pos..]);
///     core::str::from_utf8(&src[pos..pos + run]).ok()?;
///     pos += run;
///   }
/// }
///
/// assert_eq!(string_body_len("caf\u{e9}\" tail".as_bytes()), Some(5));
/// assert_eq!(string_body_len(b"caf\xFF\" tail"), None);
/// assert_eq!(string_body_len(b"unterminated"), None);
/// ```
///
/// Runs at [`Tier::current`]; [`skip_until_or_non_ascii_with`] takes the tier.
#[inline(always)]
pub fn skip_until_or_non_ascii<Nd>(input: &[u8], needles: Nd) -> Option<usize>
where
  Nd: Needles,
{
  if needles.needle_count() == 0 {
    let n = skip_ascii_from::<true, _>(Proven::current, input);
    return (n < input.len()).then_some(n);
  }
  skip_until_from::<true, _, _>(Proven::current, input, OrNonAscii(needles))
}

/// [`skip_until_or_non_ascii`] at an explicit [`Tier`]: the same answer, from only the kernels
/// `tier` proves. Take the tier once, with [`Tier::current`], to keep the CPU
/// detection out of a hot loop.
#[inline(always)]
pub fn skip_until_or_non_ascii_with<Nd>(tier: Tier, input: &[u8], needles: Nd) -> Option<usize>
where
  Nd: Needles,
{
  if needles.needle_count() == 0 {
    let n = skip_ascii_from::<false, _>(move || tier.proven(), input);
    return (n < input.len()).then_some(n);
  }
  skip_until_with(tier, input, OrNonAscii(needles))
}

/// Returns the number of leading bytes in `input` that match any of `needles`.
///
/// Runs at [`Tier::current`]; [`skip_while_with`] takes the tier.
#[inline(always)]
pub fn skip_while<Nd>(input: &[u8], needles: Nd) -> usize
where
  Nd: Needles,
{
  skip_while_from::<true, _, _>(Proven::current, input, needles)
}

/// [`skip_while`] at an explicit [`Tier`]: the same answer, from only the kernels
/// `tier` proves. Take the tier once, with [`Tier::current`], to keep the CPU
/// detection out of a hot loop.
#[inline(always)]
pub fn skip_while_with<Nd>(tier: Tier, input: &[u8], needles: Nd) -> usize
where
  Nd: Needles,
{
  skip_while_from::<false, _, _>(move || tier.proven(), input, needles)
}

/// [`skip_while_with`]'s body. It asks for the tier only where a kernel needs it,
/// after the early exits, so the original `skip_while` never consults
/// [`Tier::current`] for an input those exits answer.
#[inline(always)]
fn skip_while_from<const PLAIN: bool, Nd, T>(tier: T, input: &[u8], needles: Nd) -> usize
where
  Nd: Needles,
  T: FnOnce() -> Proven,
{
  cfg_select! {
    all(target_arch = "aarch64", target_feature = "neon") => {
      let count = needles.needle_count();
      if count <= 1 || input.len() < 32 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return needles.prefix_len(input);
      }
      if tier().neon() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
        return neon::skip_while(input, needles);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      needles.prefix_len(input)
    }
    all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2") => {
      let count = needles.needle_count();
      if count <= 1 || input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return needles.prefix_len(input);
      }
      if NEEDLE_PROBE_OVERRIDE.is_none()
        && let Some(head) = input.first_chunk::<8>()
      {
        let first = needles.prefix_len(head);
        if first != 8 {
          #[cfg(memspan_tier_probe)]
          crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
          return first;
        }
      }
      #[cfg(target_arch = "x86_64")]
      if PLAIN
        && input.len() < 32
        && !cfg!(memspan_force_scalar)
        && !cfg!(memspan_disable_sse2)
      {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
        if !crate::needles::fixed_count(&needles) {
          return cold_run(|| {
            // SAFETY: `target_feature = "sse2"` is compile-time enabled on this
            // target (`x86_64` baseline), and `cold_run` runs this closure once
            // on this thread.
            unsafe { sse2::skip_while(input, crate::needles::ColdNeedles(needles)) }
          });
        }
        // SAFETY: `target_feature = "sse2"` is compile-time enabled on this
        // target (`x86_64` baseline).
        return unsafe { sse2::skip_while(input, needles) };
      }
      dispatch_skip_while_x86(tier(), input, needles)
    }
    target_arch = "wasm32" => {
      #[cfg(not(target_feature = "simd128"))]
      let _ = tier;
      let count = needles.needle_count();
      if count <= 1 || input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return needles.prefix_len(input);
      }
      #[cfg(target_feature = "simd128")]
      if tier().simd128() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
        return simd128::skip_while(input, needles);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      needles.prefix_len(input)
    }
    _ => {
      let _ = tier;
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      needles.prefix_len(input)
    }
  }
}

/// Returns the length of the leading ASCII binary-digit prefix (`0` or `1`).
///
/// Runs at [`Tier::current`]; [`skip_binary_with`] takes the tier.
#[inline(always)]
pub fn skip_binary(input: &[u8]) -> usize {
  skip_binary_from::<true, _>(Proven::current, input)
}

/// [`skip_binary`] at an explicit [`Tier`]: the same answer, from only the kernels
/// `tier` proves. Take the tier once, with [`Tier::current`], to keep the CPU
/// detection out of a hot loop.
#[inline(always)]
pub fn skip_binary_with(tier: Tier, input: &[u8]) -> usize {
  skip_binary_from::<false, _>(move || tier.proven(), input)
}

/// [`skip_binary_with`]'s body. It asks for the tier only where a kernel needs
/// it, past the short-input exit, so [`skip_binary`] never consults
/// [`Tier::current`] for an input that exit answers.
#[inline(always)]
fn skip_binary_from<const PLAIN: bool, T: FnOnce() -> Proven>(tier: T, input: &[u8]) -> usize {
  cfg_select! {
    all(target_arch = "aarch64", target_feature = "neon") => {
      if input.len() < 32 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_binary(input);
      }
      if tier().neon() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
        return neon::skip_binary(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_binary(input)
    }
    all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2") => {
      x86_class_dispatch!(PLAIN, tier, input, prefix_len_binary, swar::probe8_fail_binary, sse2::skip_binary, avx2::skip_binary, avx512::skip_binary)
    }
    target_arch = "wasm32" => {
      #[cfg(not(target_feature = "simd128"))]
      let _ = tier;
      if input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_binary(input);
      }
      #[cfg(target_feature = "simd128")]
      if tier().simd128() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
        return simd128::skip_binary(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_binary(input)
    }
    _ => {
      let _ = tier;
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_binary(input)
    }
  }
}

/// Returns the length of the leading ASCII decimal-digit prefix (`0..=9`).
///
/// Runs at [`Tier::current`]; [`skip_digits_with`] takes the tier.
#[inline(always)]
pub fn skip_digits(input: &[u8]) -> usize {
  skip_digits_from::<true, _>(Proven::current, input)
}

/// [`skip_digits`] at an explicit [`Tier`]: the same answer, from only the kernels
/// `tier` proves. Take the tier once, with [`Tier::current`], to keep the CPU
/// detection out of a hot loop.
#[inline(always)]
pub fn skip_digits_with(tier: Tier, input: &[u8]) -> usize {
  skip_digits_from::<false, _>(move || tier.proven(), input)
}

/// [`skip_digits_with`]'s body. It asks for the tier only where a kernel needs
/// it, past the short-input exit, so [`skip_digits`] never consults
/// [`Tier::current`] for an input that exit answers.
#[inline(always)]
fn skip_digits_from<const PLAIN: bool, T: FnOnce() -> Proven>(tier: T, input: &[u8]) -> usize {
  cfg_select! {
    all(target_arch = "aarch64", target_feature = "neon") => {
      if input.len() < 32 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_digits(input);
      }
      if tier().neon() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
        return neon::skip_digits(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_digits(input)
    }
    all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2") => {
      x86_class_dispatch!(PLAIN, tier, input, prefix_len_digits, swar::probe8_fail_digits, sse2::skip_digits, avx2::skip_digits, avx512::skip_digits)
    }
    target_arch = "wasm32" => {
      #[cfg(not(target_feature = "simd128"))]
      let _ = tier;
      if input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_digits(input);
      }
      #[cfg(target_feature = "simd128")]
      if tier().simd128() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
        return simd128::skip_digits(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_digits(input)
    }
    _ => {
      let _ = tier;
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_digits(input)
    }
  }
}

/// Returns the length of the leading ASCII hexadecimal-digit prefix.
///
/// Runs at [`Tier::current`]; [`skip_hex_digits_with`] takes the tier.
#[inline(always)]
pub fn skip_hex_digits(input: &[u8]) -> usize {
  skip_hex_digits_from::<true, _>(Proven::current, input)
}

/// [`skip_hex_digits`] at an explicit [`Tier`]: the same answer, from only the kernels
/// `tier` proves. Take the tier once, with [`Tier::current`], to keep the CPU
/// detection out of a hot loop.
#[inline(always)]
pub fn skip_hex_digits_with(tier: Tier, input: &[u8]) -> usize {
  skip_hex_digits_from::<false, _>(move || tier.proven(), input)
}

/// [`skip_hex_digits_with`]'s body. It asks for the tier only where a kernel needs
/// it, past the short-input exit, so [`skip_hex_digits`] never consults
/// [`Tier::current`] for an input that exit answers.
#[inline(always)]
fn skip_hex_digits_from<const PLAIN: bool, T: FnOnce() -> Proven>(tier: T, input: &[u8]) -> usize {
  cfg_select! {
    all(target_arch = "aarch64", target_feature = "neon") => {
      if input.len() < 32 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_hex_digits(input);
      }
      if tier().neon() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
        return neon::skip_hex_digits(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_hex_digits(input)
    }
    all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2") => {
      x86_class_dispatch!(PLAIN, tier, input, prefix_len_hex_digits, swar::probe8_fail_hex_digits, sse2::skip_hex_digits, avx2::skip_hex_digits, avx512::skip_hex_digits)
    }
    target_arch = "wasm32" => {
      #[cfg(not(target_feature = "simd128"))]
      let _ = tier;
      if input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_hex_digits(input);
      }
      #[cfg(target_feature = "simd128")]
      if tier().simd128() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
        return simd128::skip_hex_digits(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_hex_digits(input)
    }
    _ => {
      let _ = tier;
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_hex_digits(input)
    }
  }
}

/// Returns the length of the leading ASCII octal-digit prefix (`0..=7`).
///
/// Runs at [`Tier::current`]; [`skip_octal_digits_with`] takes the tier.
#[inline(always)]
pub fn skip_octal_digits(input: &[u8]) -> usize {
  skip_octal_digits_from::<true, _>(Proven::current, input)
}

/// [`skip_octal_digits`] at an explicit [`Tier`]: the same answer, from only the kernels
/// `tier` proves. Take the tier once, with [`Tier::current`], to keep the CPU
/// detection out of a hot loop.
#[inline(always)]
pub fn skip_octal_digits_with(tier: Tier, input: &[u8]) -> usize {
  skip_octal_digits_from::<false, _>(move || tier.proven(), input)
}

/// [`skip_octal_digits_with`]'s body. It asks for the tier only where a kernel needs
/// it, past the short-input exit, so [`skip_octal_digits`] never consults
/// [`Tier::current`] for an input that exit answers.
#[inline(always)]
fn skip_octal_digits_from<const PLAIN: bool, T: FnOnce() -> Proven>(
  tier: T,
  input: &[u8],
) -> usize {
  cfg_select! {
    all(target_arch = "aarch64", target_feature = "neon") => {
      if input.len() < 32 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_octal_digits(input);
      }
      if tier().neon() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
        return neon::skip_octal_digits(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_octal_digits(input)
    }
    all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2") => {
      x86_class_dispatch!(PLAIN, tier, input, prefix_len_octal_digits, swar::probe8_fail_octal_digits, sse2::skip_octal_digits, avx2::skip_octal_digits, avx512::skip_octal_digits)
    }
    target_arch = "wasm32" => {
      #[cfg(not(target_feature = "simd128"))]
      let _ = tier;
      if input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_octal_digits(input);
      }
      #[cfg(target_feature = "simd128")]
      if tier().simd128() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
        return simd128::skip_octal_digits(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_octal_digits(input)
    }
    _ => {
      let _ = tier;
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_octal_digits(input)
    }
  }
}

/// Returns the length of the leading ASCII whitespace prefix.
///
/// Runs at [`Tier::current`]; [`skip_whitespace_with`] takes the tier.
#[inline(always)]
pub fn skip_whitespace(input: &[u8]) -> usize {
  skip_whitespace_from::<true, _>(Proven::current, input)
}

/// [`skip_whitespace`] at an explicit [`Tier`]: the same answer, from only the kernels
/// `tier` proves. Take the tier once, with [`Tier::current`], to keep the CPU
/// detection out of a hot loop.
#[inline(always)]
pub fn skip_whitespace_with(tier: Tier, input: &[u8]) -> usize {
  skip_whitespace_from::<false, _>(move || tier.proven(), input)
}

/// [`skip_whitespace_with`]'s body. It asks for the tier only where a kernel needs
/// it, past the short-input exit, so [`skip_whitespace`] never consults
/// [`Tier::current`] for an input that exit answers.
#[inline(always)]
fn skip_whitespace_from<const PLAIN: bool, T: FnOnce() -> Proven>(tier: T, input: &[u8]) -> usize {
  cfg_select! {
    all(target_arch = "aarch64", target_feature = "neon") => {
      if input.len() < 32 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_whitespace(input);
      }
      if tier().neon() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
        return neon::skip_whitespace(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_whitespace(input)
    }
    all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2") => {
      x86_class_dispatch!(PLAIN, tier, input, prefix_len_whitespace, swar::probe8_fail_whitespace, sse2::skip_whitespace, avx2::skip_whitespace, avx512::skip_whitespace)
    }
    target_arch = "wasm32" => {
      #[cfg(not(target_feature = "simd128"))]
      let _ = tier;
      if input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_whitespace(input);
      }
      #[cfg(target_feature = "simd128")]
      if tier().simd128() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
        return simd128::skip_whitespace(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_whitespace(input)
    }
    _ => {
      let _ = tier;
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_whitespace(input)
    }
  }
}

/// Returns the length of the leading ASCII alphabetic prefix.
///
/// Runs at [`Tier::current`]; [`skip_alpha_with`] takes the tier.
#[inline(always)]
pub fn skip_alpha(input: &[u8]) -> usize {
  skip_alpha_from::<true, _>(Proven::current, input)
}

/// [`skip_alpha`] at an explicit [`Tier`]: the same answer, from only the kernels
/// `tier` proves. Take the tier once, with [`Tier::current`], to keep the CPU
/// detection out of a hot loop.
#[inline(always)]
pub fn skip_alpha_with(tier: Tier, input: &[u8]) -> usize {
  skip_alpha_from::<false, _>(move || tier.proven(), input)
}

/// [`skip_alpha_with`]'s body. It asks for the tier only where a kernel needs
/// it, past the short-input exit, so [`skip_alpha`] never consults
/// [`Tier::current`] for an input that exit answers.
#[inline(always)]
fn skip_alpha_from<const PLAIN: bool, T: FnOnce() -> Proven>(tier: T, input: &[u8]) -> usize {
  cfg_select! {
    all(target_arch = "aarch64", target_feature = "neon") => {
      if input.len() < 32 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_alpha(input);
      }
      if tier().neon() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
        return neon::skip_alpha(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_alpha(input)
    }
    all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2") => {
      x86_class_dispatch!(PLAIN, tier, input, prefix_len_alpha, swar::probe8_fail_alpha, sse2::skip_alpha, avx2::skip_alpha, avx512::skip_alpha)
    }
    target_arch = "wasm32" => {
      #[cfg(not(target_feature = "simd128"))]
      let _ = tier;
      if input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_alpha(input);
      }
      #[cfg(target_feature = "simd128")]
      if tier().simd128() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
        return simd128::skip_alpha(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_alpha(input)
    }
    _ => {
      let _ = tier;
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_alpha(input)
    }
  }
}

/// Returns the length of the leading ASCII alphanumeric prefix.
///
/// Runs at [`Tier::current`]; [`skip_alphanumeric_with`] takes the tier.
#[inline(always)]
pub fn skip_alphanumeric(input: &[u8]) -> usize {
  skip_alphanumeric_from::<true, _>(Proven::current, input)
}

/// [`skip_alphanumeric`] at an explicit [`Tier`]: the same answer, from only the kernels
/// `tier` proves. Take the tier once, with [`Tier::current`], to keep the CPU
/// detection out of a hot loop.
#[inline(always)]
pub fn skip_alphanumeric_with(tier: Tier, input: &[u8]) -> usize {
  skip_alphanumeric_from::<false, _>(move || tier.proven(), input)
}

/// [`skip_alphanumeric_with`]'s body. It asks for the tier only where a kernel needs
/// it, past the short-input exit, so [`skip_alphanumeric`] never consults
/// [`Tier::current`] for an input that exit answers.
#[inline(always)]
fn skip_alphanumeric_from<const PLAIN: bool, T: FnOnce() -> Proven>(
  tier: T,
  input: &[u8],
) -> usize {
  cfg_select! {
    all(target_arch = "aarch64", target_feature = "neon") => {
      if input.len() < 32 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_alphanumeric(input);
      }
      if tier().neon() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
        return neon::skip_alphanumeric(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_alphanumeric(input)
    }
    all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2") => {
      x86_class_dispatch!(PLAIN, tier, input, prefix_len_alphanumeric, swar::probe8_fail_alphanumeric, sse2::skip_alphanumeric, avx2::skip_alphanumeric, avx512::skip_alphanumeric)
    }
    target_arch = "wasm32" => {
      #[cfg(not(target_feature = "simd128"))]
      let _ = tier;
      if input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_alphanumeric(input);
      }
      #[cfg(target_feature = "simd128")]
      if tier().simd128() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
        return simd128::skip_alphanumeric(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_alphanumeric(input)
    }
    _ => {
      let _ = tier;
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_alphanumeric(input)
    }
  }
}

/// Returns the length of the leading C-style identifier-start prefix.
///
/// Runs at [`Tier::current`]; [`skip_ident_start_with`] takes the tier.
#[inline(always)]
pub fn skip_ident_start(input: &[u8]) -> usize {
  skip_ident_start_from::<true, _>(Proven::current, input)
}

/// [`skip_ident_start`] at an explicit [`Tier`]: the same answer, from only the kernels
/// `tier` proves. Take the tier once, with [`Tier::current`], to keep the CPU
/// detection out of a hot loop.
#[inline(always)]
pub fn skip_ident_start_with(tier: Tier, input: &[u8]) -> usize {
  skip_ident_start_from::<false, _>(move || tier.proven(), input)
}

/// [`skip_ident_start_with`]'s body. It asks for the tier only where a kernel needs
/// it, past the short-input exit, so [`skip_ident_start`] never consults
/// [`Tier::current`] for an input that exit answers.
#[inline(always)]
fn skip_ident_start_from<const PLAIN: bool, T: FnOnce() -> Proven>(tier: T, input: &[u8]) -> usize {
  cfg_select! {
    all(target_arch = "aarch64", target_feature = "neon") => {
      if input.len() < 32 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_ident_start(input);
      }
      if tier().neon() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
        return neon::skip_ident_start(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_ident_start(input)
    }
    all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2") => {
      x86_class_dispatch!(PLAIN, tier, input, prefix_len_ident_start, swar::probe8_fail_ident_start, sse2::skip_ident_start, avx2::skip_ident_start, avx512::skip_ident_start)
    }
    target_arch = "wasm32" => {
      #[cfg(not(target_feature = "simd128"))]
      let _ = tier;
      if input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_ident_start(input);
      }
      #[cfg(target_feature = "simd128")]
      if tier().simd128() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
        return simd128::skip_ident_start(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_ident_start(input)
    }
    _ => {
      let _ = tier;
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_ident_start(input)
    }
  }
}

/// Returns the length of the leading C-style identifier-continuation prefix.
///
/// Runs at [`Tier::current`]; [`skip_ident_with`] takes the tier.
#[inline(always)]
pub fn skip_ident(input: &[u8]) -> usize {
  skip_ident_from::<true, _>(Proven::current, input)
}

/// [`skip_ident`] at an explicit [`Tier`]: the same answer, from only the kernels
/// `tier` proves. Take the tier once, with [`Tier::current`], to keep the CPU
/// detection out of a hot loop.
#[inline(always)]
pub fn skip_ident_with(tier: Tier, input: &[u8]) -> usize {
  skip_ident_from::<false, _>(move || tier.proven(), input)
}

/// [`skip_ident_with`]'s body. It asks for the tier only where a kernel needs
/// it, past the short-input exit, so [`skip_ident`] never consults
/// [`Tier::current`] for an input that exit answers.
#[inline(always)]
fn skip_ident_from<const PLAIN: bool, T: FnOnce() -> Proven>(tier: T, input: &[u8]) -> usize {
  cfg_select! {
    all(target_arch = "aarch64", target_feature = "neon") => {
      if input.len() < 32 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_ident(input);
      }
      if tier().neon() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
        return neon::skip_ident(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_ident(input)
    }
    all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2") => {
      x86_class_dispatch!(PLAIN, tier, input, prefix_len_ident, swar::probe8_fail_ident, sse2::skip_ident, avx2::skip_ident, avx512::skip_ident)
    }
    target_arch = "wasm32" => {
      #[cfg(not(target_feature = "simd128"))]
      let _ = tier;
      if input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_ident(input);
      }
      #[cfg(target_feature = "simd128")]
      if tier().simd128() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
        return simd128::skip_ident(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_ident(input)
    }
    _ => {
      let _ = tier;
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_ident(input)
    }
  }
}

/// Returns the length of the leading ASCII lowercase prefix (`a..=z`).
///
/// Runs at [`Tier::current`]; [`skip_lower_with`] takes the tier.
#[inline(always)]
pub fn skip_lower(input: &[u8]) -> usize {
  skip_lower_from::<true, _>(Proven::current, input)
}

/// [`skip_lower`] at an explicit [`Tier`]: the same answer, from only the kernels
/// `tier` proves. Take the tier once, with [`Tier::current`], to keep the CPU
/// detection out of a hot loop.
#[inline(always)]
pub fn skip_lower_with(tier: Tier, input: &[u8]) -> usize {
  skip_lower_from::<false, _>(move || tier.proven(), input)
}

/// [`skip_lower_with`]'s body. It asks for the tier only where a kernel needs
/// it, past the short-input exit, so [`skip_lower`] never consults
/// [`Tier::current`] for an input that exit answers.
#[inline(always)]
fn skip_lower_from<const PLAIN: bool, T: FnOnce() -> Proven>(tier: T, input: &[u8]) -> usize {
  cfg_select! {
    all(target_arch = "aarch64", target_feature = "neon") => {
      if input.len() < 32 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_lower(input);
      }
      if tier().neon() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
        return neon::skip_lower(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_lower(input)
    }
    all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2") => {
      x86_class_dispatch!(PLAIN, tier, input, prefix_len_lower, swar::probe8_fail_lower, sse2::skip_lower, avx2::skip_lower, avx512::skip_lower)
    }
    target_arch = "wasm32" => {
      #[cfg(not(target_feature = "simd128"))]
      let _ = tier;
      if input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_lower(input);
      }
      #[cfg(target_feature = "simd128")]
      if tier().simd128() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
        return simd128::skip_lower(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_lower(input)
    }
    _ => {
      let _ = tier;
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_lower(input)
    }
  }
}

/// Returns the length of the leading ASCII uppercase prefix (`A..=Z`).
///
/// Runs at [`Tier::current`]; [`skip_upper_with`] takes the tier.
#[inline(always)]
pub fn skip_upper(input: &[u8]) -> usize {
  skip_upper_from::<true, _>(Proven::current, input)
}

/// [`skip_upper`] at an explicit [`Tier`]: the same answer, from only the kernels
/// `tier` proves. Take the tier once, with [`Tier::current`], to keep the CPU
/// detection out of a hot loop.
#[inline(always)]
pub fn skip_upper_with(tier: Tier, input: &[u8]) -> usize {
  skip_upper_from::<false, _>(move || tier.proven(), input)
}

/// [`skip_upper_with`]'s body. It asks for the tier only where a kernel needs
/// it, past the short-input exit, so [`skip_upper`] never consults
/// [`Tier::current`] for an input that exit answers.
#[inline(always)]
fn skip_upper_from<const PLAIN: bool, T: FnOnce() -> Proven>(tier: T, input: &[u8]) -> usize {
  cfg_select! {
    all(target_arch = "aarch64", target_feature = "neon") => {
      if input.len() < 32 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_upper(input);
      }
      if tier().neon() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
        return neon::skip_upper(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_upper(input)
    }
    all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2") => {
      x86_class_dispatch!(PLAIN, tier, input, prefix_len_upper, swar::probe8_fail_upper, sse2::skip_upper, avx2::skip_upper, avx512::skip_upper)
    }
    target_arch = "wasm32" => {
      #[cfg(not(target_feature = "simd128"))]
      let _ = tier;
      if input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_upper(input);
      }
      #[cfg(target_feature = "simd128")]
      if tier().simd128() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
        return simd128::skip_upper(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_upper(input)
    }
    _ => {
      let _ = tier;
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_upper(input)
    }
  }
}

/// Returns the length of the leading ASCII byte prefix (bytes `0x00..=0x7F`).
///
/// Runs at [`Tier::current`]; [`skip_ascii_with`] takes the tier.
#[inline(always)]
pub fn skip_ascii(input: &[u8]) -> usize {
  skip_ascii_from::<true, _>(Proven::current, input)
}

/// [`skip_ascii`] at an explicit [`Tier`]: the same answer, from only the kernels
/// `tier` proves. Take the tier once, with [`Tier::current`], to keep the CPU
/// detection out of a hot loop.
#[inline(always)]
pub fn skip_ascii_with(tier: Tier, input: &[u8]) -> usize {
  skip_ascii_from::<false, _>(move || tier.proven(), input)
}

/// [`skip_ascii_with`]'s body. It asks for the tier only where a kernel needs
/// it, past the short-input exit, so [`skip_ascii`] never consults
/// [`Tier::current`] for an input that exit answers.
#[inline(always)]
fn skip_ascii_from<const PLAIN: bool, T: FnOnce() -> Proven>(tier: T, input: &[u8]) -> usize {
  cfg_select! {
    all(target_arch = "aarch64", target_feature = "neon") => {
      if input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_ascii(input);
      }
      let (offset, scan) = if input.len() > 256
        && CLASS_PROBE_OVERRIDE == 0
        && let Some(&b0) = input.first()
      {
        if b0 >= 0x80 {
          #[cfg(memspan_tier_probe)]
          crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
          return 0;
        }
        const HIGH_BITS: u64 = 0x8080_8080_8080_8080;
        if let Some(first8) = input.first_chunk::<8>() {
          let hi0 = u64::from_le_bytes(*first8) & HIGH_BITS;
          if hi0 != 0 {
            #[cfg(memspan_tier_probe)]
            crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
            return (hi0.trailing_zeros() / 8) as usize;
          }
        }
        if let Some(after8) = input.get(8..)
          && let Some(second8) = after8.first_chunk::<8>()
        {
          let hi1 = u64::from_le_bytes(*second8) & HIGH_BITS;
          if hi1 != 0 {
            #[cfg(memspan_tier_probe)]
            crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
            return 8 + (hi1.trailing_zeros() / 8) as usize;
          }
        }
        match input.get(16..) {
          Some(rest) => (16usize, rest),
          None => (0usize, input),
        }
      } else {
        (0usize, input)
      };
      if tier().neon() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
        return offset.wrapping_add(neon::skip_ascii(scan));
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      offset.wrapping_add(prefix_len_ascii(scan))
    }
    all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2") => {
      if input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_ascii(input);
      }
      #[cfg(target_arch = "x86_64")]
      if PLAIN
        && input.len() < 64
        && !cfg!(memspan_force_scalar)
        && !cfg!(memspan_disable_sse2)
      {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
        // SAFETY: `target_feature = "sse2"` is compile-time enabled on this
        // target (`x86_64` baseline), and `Tier::current()` is always at least
        // SSE2 when neither `memspan_force_scalar` nor `memspan_disable_sse2` is set.
        return unsafe { sse2::skip_ascii(input) };
      }
      // On long slices (e.g. lexer cursors over a whole document), reject a
      // non-ASCII byte in the first 16 bytes before taking an out-of-line AVX2
      // or AVX-512 call and its `vzeroupper` transition.
      let (offset, scan) = if input.len() > 256
        && CLASS_PROBE_OVERRIDE == 0
        && let Some(&b0) = input.first()
      {
        if b0 >= 0x80 {
          #[cfg(memspan_tier_probe)]
          crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
          return 0;
        }
        const HIGH_BITS: u64 = 0x8080_8080_8080_8080;
        if let Some(first8) = input.first_chunk::<8>() {
          let hi0 = u64::from_le_bytes(*first8) & HIGH_BITS;
          if hi0 != 0 {
            #[cfg(memspan_tier_probe)]
            crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
            return (hi0.trailing_zeros() / 8) as usize;
          }
        }
        if let Some(after8) = input.get(8..)
          && let Some(second8) = after8.first_chunk::<8>()
        {
          let hi1 = u64::from_le_bytes(*second8) & HIGH_BITS;
          if hi1 != 0 {
            #[cfg(memspan_tier_probe)]
            crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
            return 8 + (hi1.trailing_zeros() / 8) as usize;
          }
        }
        match input.get(16..) {
          Some(rest) => (16usize, rest),
          None => (0usize, input),
        }
      } else {
        (0usize, input)
      };
      let p = tier();
      #[cfg(target_arch = "x86_64")]
      {
        // Below 64 bytes (4 SSE2 lanes), inline SSE2 runs in 1, 2 or 4 loads
        // with no cross-feature call and no `vzeroupper` transition.
        if scan.len() < 64 && !cfg!(memspan_disable_sse2) {
          if p.sse2() {
            #[cfg(memspan_tier_probe)]
            crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
            // SAFETY: `p.sse2()` holds here, and every tier with SSE2's bit
            // proves SSE2, the feature `sse2::skip_ascii` is compiled with.
            let n = unsafe { sse2::skip_ascii(scan) };
            return offset.wrapping_add(n);
          }
          #[cfg(memspan_tier_probe)]
          crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
          return offset.wrapping_add(cold_run(|| prefix_len_ascii(scan)));
        }
        if p.avx512() && scan.len() >= 64 {
          #[cfg(memspan_tier_probe)]
          crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx512);
          // SAFETY: `p.avx512()` holds only for an AVX-512 tier's proof
          // (`Proven`), and that tier proves the Ice Lake set, the features
          // this kernel is compiled with (`Tier`'s invariant).
          let n = unsafe { avx512::skip_ascii(scan) };
          return offset.wrapping_add(n);
        }
        if p.avx2() && scan.len() >= 32 {
          #[cfg(memspan_tier_probe)]
          crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
          // SAFETY: `p.avx2()` holds only for an AVX2 or an AVX-512 tier's
          // proof, and both prove the x86-64-v3 set, the features this kernel
          // is compiled with (`Tier`'s invariant).
          let n = unsafe { avx2::skip_ascii(scan) };
          return offset.wrapping_add(n);
        }
      }
      if !p.sse2() || cfg!(memspan_disable_sse2) {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return offset.wrapping_add(cold_run(|| prefix_len_ascii(scan)));
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
      // SAFETY: `p.sse2()` holds here, since the scalar arm returned otherwise,
      // and every tier with SSE2's bit proves SSE2, the feature this kernel is
      // compiled with (`Tier`'s invariant).
      let n = unsafe { sse2::skip_ascii(scan) };
      offset.wrapping_add(n)
    }
    target_arch = "wasm32" => {
      #[cfg(not(target_feature = "simd128"))]
      let _ = tier;
      if input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_ascii(input);
      }
      #[cfg(target_feature = "simd128")]
      if tier().simd128() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
        return simd128::skip_ascii(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_ascii(input)
    }
    _ => {
      let _ = tier;
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_ascii(input)
    }
  }
}

/// Returns the length of the leading non-ASCII byte prefix (bytes `0x80..=0xFF`).
///
/// Runs at [`Tier::current`]; [`skip_non_ascii_with`] takes the tier.
#[inline(always)]
pub fn skip_non_ascii(input: &[u8]) -> usize {
  skip_non_ascii_from::<true, _>(Proven::current, input)
}

/// [`skip_non_ascii`] at an explicit [`Tier`]: the same answer, from only the kernels
/// `tier` proves. Take the tier once, with [`Tier::current`], to keep the CPU
/// detection out of a hot loop.
#[inline(always)]
pub fn skip_non_ascii_with(tier: Tier, input: &[u8]) -> usize {
  skip_non_ascii_from::<false, _>(move || tier.proven(), input)
}

/// [`skip_non_ascii_with`]'s body. It asks for the tier only where a kernel needs
/// it, past the short-input exit, so [`skip_non_ascii`] never consults
/// [`Tier::current`] for an input that exit answers.
#[inline(always)]
fn skip_non_ascii_from<const PLAIN: bool, T: FnOnce() -> Proven>(tier: T, input: &[u8]) -> usize {
  cfg_select! {
    all(target_arch = "aarch64", target_feature = "neon") => {
      if input.len() < 32 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_non_ascii(input);
      }
      if tier().neon() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
        return neon::skip_non_ascii(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_non_ascii(input)
    }
    all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2") => {
      x86_class_dispatch!(PLAIN, tier, input, prefix_len_non_ascii, swar::probe8_fail_non_ascii, sse2::skip_non_ascii, avx2::skip_non_ascii, avx512::skip_non_ascii)
    }
    target_arch = "wasm32" => {
      #[cfg(not(target_feature = "simd128"))]
      let _ = tier;
      if input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_non_ascii(input);
      }
      #[cfg(target_feature = "simd128")]
      if tier().simd128() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
        return simd128::skip_non_ascii(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_non_ascii(input)
    }
    _ => {
      let _ = tier;
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_non_ascii(input)
    }
  }
}

/// Returns the length of the leading ASCII graphic character prefix (`0x21..=0x7E`,
/// i.e. printable non-space characters).
///
/// Runs at [`Tier::current`]; [`skip_ascii_graphic_with`] takes the tier.
#[inline(always)]
pub fn skip_ascii_graphic(input: &[u8]) -> usize {
  skip_ascii_graphic_from::<true, _>(Proven::current, input)
}

/// [`skip_ascii_graphic`] at an explicit [`Tier`]: the same answer, from only the kernels
/// `tier` proves. Take the tier once, with [`Tier::current`], to keep the CPU
/// detection out of a hot loop.
#[inline(always)]
pub fn skip_ascii_graphic_with(tier: Tier, input: &[u8]) -> usize {
  skip_ascii_graphic_from::<false, _>(move || tier.proven(), input)
}

/// [`skip_ascii_graphic_with`]'s body. It asks for the tier only where a kernel needs
/// it, past the short-input exit, so [`skip_ascii_graphic`] never consults
/// [`Tier::current`] for an input that exit answers.
#[inline(always)]
fn skip_ascii_graphic_from<const PLAIN: bool, T: FnOnce() -> Proven>(
  tier: T,
  input: &[u8],
) -> usize {
  cfg_select! {
    all(target_arch = "aarch64", target_feature = "neon") => {
      if input.len() < 32 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_ascii_graphic(input);
      }
      if tier().neon() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
        return neon::skip_ascii_graphic(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_ascii_graphic(input)
    }
    all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2") => {
      x86_class_dispatch!(PLAIN, tier, input, prefix_len_ascii_graphic, swar::probe8_fail_ascii_graphic, sse2::skip_ascii_graphic, avx2::skip_ascii_graphic, avx512::skip_ascii_graphic)
    }
    target_arch = "wasm32" => {
      #[cfg(not(target_feature = "simd128"))]
      let _ = tier;
      if input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_ascii_graphic(input);
      }
      #[cfg(target_feature = "simd128")]
      if tier().simd128() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
        return simd128::skip_ascii_graphic(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_ascii_graphic(input)
    }
    _ => {
      let _ = tier;
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_ascii_graphic(input)
    }
  }
}

/// Returns the length of the leading ASCII control character prefix
/// (`0x00..=0x1F` and `0x7F`).
///
/// Runs at [`Tier::current`]; [`skip_ascii_control_with`] takes the tier.
#[inline(always)]
pub fn skip_ascii_control(input: &[u8]) -> usize {
  skip_ascii_control_from::<true, _>(Proven::current, input)
}

/// [`skip_ascii_control`] at an explicit [`Tier`]: the same answer, from only the kernels
/// `tier` proves. Take the tier once, with [`Tier::current`], to keep the CPU
/// detection out of a hot loop.
#[inline(always)]
pub fn skip_ascii_control_with(tier: Tier, input: &[u8]) -> usize {
  skip_ascii_control_from::<false, _>(move || tier.proven(), input)
}

/// [`skip_ascii_control_with`]'s body. It asks for the tier only where a kernel needs
/// it, past the short-input exit, so [`skip_ascii_control`] never consults
/// [`Tier::current`] for an input that exit answers.
#[inline(always)]
fn skip_ascii_control_from<const PLAIN: bool, T: FnOnce() -> Proven>(
  tier: T,
  input: &[u8],
) -> usize {
  cfg_select! {
    all(target_arch = "aarch64", target_feature = "neon") => {
      if input.len() < 32 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_ascii_control(input);
      }
      if tier().neon() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
        return neon::skip_ascii_control(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_ascii_control(input)
    }
    all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2") => {
      x86_class_dispatch!(PLAIN, tier, input, prefix_len_ascii_control, swar::probe8_fail_ascii_control, sse2::skip_ascii_control, avx2::skip_ascii_control, avx512::skip_ascii_control)
    }
    target_arch = "wasm32" => {
      #[cfg(not(target_feature = "simd128"))]
      let _ = tier;
      if input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_ascii_control(input);
      }
      #[cfg(target_feature = "simd128")]
      if tier().simd128() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
        return simd128::skip_ascii_control(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_ascii_control(input)
    }
    _ => {
      let _ = tier;
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_ascii_control(input)
    }
  }
}

/// Returns the length of the leading run of `input` whose bytes are all in
/// `C`'s class: the index of the first byte not in it, or `input.len()`.
///
/// The class is a type ([`ClassSpec`]), so each kernel is compiled for it and
/// its compares fold to constants.
///
/// Runs at [`Tier::current`]; [`skip_while_class_with`] takes the tier.
#[inline(always)]
pub fn skip_while_class<C: ClassSpec>(input: &[u8]) -> usize {
  skip_while_class_from::<C>(Proven::current, input)
}

/// [`skip_while_class`] at an explicit [`Tier`]: the same answer, from only the kernels
/// `tier` proves. Take the tier once, with [`Tier::current`], to keep the CPU
/// detection out of a hot loop.
#[inline(always)]
pub fn skip_while_class_with<C: ClassSpec>(tier: Tier, input: &[u8]) -> usize {
  skip_while_class_from::<C>(move || tier.proven(), input)
}

/// [`skip_while_class_with`]'s body. It asks for the tier only where a kernel needs
/// it, past the short-input exit, so [`skip_while_class`] never consults
/// [`Tier::current`] for an input that exit answers.
#[inline(always)]
fn skip_while_class_from<C: ClassSpec>(tier: impl FnOnce() -> Proven, input: &[u8]) -> usize {
  cfg_select! {
    all(target_arch = "aarch64", target_feature = "neon") => {
      if input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_class::<C>(input);
      }
      if tier().neon() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
        return neon::skip_while_class::<C>(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_class::<C>(input)
    }
    all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2") => {
      if input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_class::<C>(input);
      }
      let p = tier();
      #[cfg(target_arch = "x86_64")]
      {
        if p.avx512() && input.len() >= 64 {
          #[cfg(memspan_tier_probe)]
          crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx512);
          // SAFETY: `p.avx512()` holds only for an AVX-512 tier's proof
          // (`Proven`), and that tier proves the Ice Lake set, the features
          // this kernel is compiled with (`Tier`'s invariant).
          return unsafe { avx512::skip_while_class::<C>(input) };
        }
        if p.avx2() {
          #[cfg(memspan_tier_probe)]
          crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
          if input.len() >= 32 {
            // SAFETY: `p.avx2()` holds only for an AVX2 or an AVX-512 tier's
            // proof, and both prove the x86-64-v3 set, the features this
            // kernel is compiled with (`Tier`'s invariant).
            return unsafe { avx2::skip_while_class::<C>(input) };
          }
          // SAFETY: `p.avx2()` holds only for an AVX2 or an AVX-512 tier's
          // proof, and both prove the x86-64-v3 set, the features this
          // 128-bit kernel is compiled with (`Tier`'s invariant).
          return unsafe { sse2::skip_while_class_v3::<C>(input) };
        }
      }
      if !p.sse2() || cfg!(memspan_disable_sse2) {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return cold_run(|| prefix_len_class::<C>(input));
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
      // SAFETY: `p.sse2()` holds here, since the scalar arm returned
      // otherwise, and every tier with SSE2's bit proves SSE2, the feature
      // this kernel is compiled with (`Tier`'s invariant).
      unsafe { sse2::skip_while_class::<C>(input) }
    }
    target_arch = "wasm32" => {
      #[cfg(not(target_feature = "simd128"))]
      let _ = tier;
      if input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return prefix_len_class::<C>(input);
      }
      #[cfg(target_feature = "simd128")]
      if tier().simd128() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
        return simd128::skip_while_class::<C>(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_class::<C>(input)
    }
    _ => {
      let _ = tier;
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      prefix_len_class::<C>(input)
    }
  }
}

/// Returns the index of the first byte of `input` in `C`'s class, or `None`
/// when no byte is in it.
///
/// The class is a type ([`ClassSpec`]), so each kernel is compiled for it and
/// its compares fold to constants.
///
/// Runs at [`Tier::current`]; [`skip_until_class_with`] takes the tier.
#[inline(always)]
pub fn skip_until_class<C: ClassSpec>(input: &[u8]) -> Option<usize> {
  skip_until_class_from::<C>(Proven::current, input)
}

/// [`skip_until_class`] at an explicit [`Tier`]: the same answer, from only the kernels
/// `tier` proves. Take the tier once, with [`Tier::current`], to keep the CPU
/// detection out of a hot loop.
#[inline(always)]
pub fn skip_until_class_with<C: ClassSpec>(tier: Tier, input: &[u8]) -> Option<usize> {
  skip_until_class_from::<C>(move || tier.proven(), input)
}

/// [`skip_until_class_with`]'s body. It asks for the tier only where a kernel needs
/// it, past the short-input exit, so [`skip_until_class`] never consults
/// [`Tier::current`] for an input that exit answers.
#[inline(always)]
fn skip_until_class_from<C: ClassSpec>(
  tier: impl FnOnce() -> Proven,
  input: &[u8],
) -> Option<usize> {
  cfg_select! {
    all(target_arch = "aarch64", target_feature = "neon") => {
      if input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return find_class::<C>(input);
      }
      if tier().neon() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
        return neon::skip_until_class::<C>(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      find_class::<C>(input)
    }
    all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2") => {
      if input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return find_class::<C>(input);
      }
      let p = tier();
      #[cfg(target_arch = "x86_64")]
      {
        if p.avx512() && input.len() >= 64 {
          #[cfg(memspan_tier_probe)]
          crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx512);
          // SAFETY: `p.avx512()` holds only for an AVX-512 tier's proof
          // (`Proven`), and that tier proves the Ice Lake set, the features
          // this kernel is compiled with (`Tier`'s invariant).
          return unsafe { avx512::skip_until_class::<C>(input) };
        }
        if p.avx2() {
          #[cfg(memspan_tier_probe)]
          crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
          if input.len() >= 32 {
            // SAFETY: `p.avx2()` holds only for an AVX2 or an AVX-512 tier's
            // proof, and both prove the x86-64-v3 set, the features this
            // kernel is compiled with (`Tier`'s invariant).
            return unsafe { avx2::skip_until_class::<C>(input) };
          }
          // SAFETY: `p.avx2()` holds only for an AVX2 or an AVX-512 tier's
          // proof, and both prove the x86-64-v3 set, the features this
          // 128-bit kernel is compiled with (`Tier`'s invariant).
          return unsafe { sse2::skip_until_class_v3::<C>(input) };
        }
      }
      if !p.sse2() || cfg!(memspan_disable_sse2) {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return cold_run(|| find_class::<C>(input));
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
      // SAFETY: `p.sse2()` holds here, since the scalar arm returned
      // otherwise, and every tier with SSE2's bit proves SSE2, the feature
      // this kernel is compiled with (`Tier`'s invariant).
      unsafe { sse2::skip_until_class::<C>(input) }
    }
    target_arch = "wasm32" => {
      #[cfg(not(target_feature = "simd128"))]
      let _ = tier;
      if input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return find_class::<C>(input);
      }
      #[cfg(target_feature = "simd128")]
      if tier().simd128() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
        return simd128::skip_until_class::<C>(input);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      find_class::<C>(input)
    }
    _ => {
      let _ = tier;
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      find_class::<C>(input)
    }
  }
}

/// Returns the length of the leading run of RFC 9110 section 5.6.2 `tchar`
/// bytes: the bytes of a token (`!#$%&'*+-.^_` and backtick, `|`, `~`, DIGIT
/// and ALPHA).
///
/// Runs at [`Tier::current`]; [`skip_tchar_with`] takes the tier.
#[inline(always)]
pub fn skip_tchar(input: &[u8]) -> usize {
  skip_while_class::<Tchar>(input)
}

/// [`skip_tchar`] at an explicit [`Tier`].
#[inline(always)]
pub fn skip_tchar_with(tier: Tier, input: &[u8]) -> usize {
  skip_while_class_with::<Tchar>(tier, input)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
fn skip_field_content_neon_from(tier: impl FnOnce() -> Proven, input: &[u8]) -> usize {
  if input.len() < 16 {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
    return prefix_len_field_content(input);
  }
  if tier().neon() {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
    return neon::skip_field_content(input);
  }
  #[cfg(memspan_tier_probe)]
  crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
  prefix_len_field_content(input)
}

/// Returns the length of the leading run of RFC 9110 section 5.5 field-content
/// bytes: HTAB, SP, VCHAR and obs-text. The run ends at the first other
/// control byte, CR and LF included.
///
/// Runs at [`Tier::current`]; [`skip_field_content_with`] takes the tier.
#[inline(always)]
pub fn skip_field_content(input: &[u8]) -> usize {
  #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
  {
    skip_field_content_neon_from(Proven::current, input)
  }
  #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
  {
    skip_while_class::<FieldContent>(input)
  }
}

/// [`skip_field_content`] at an explicit [`Tier`].
#[inline(always)]
pub fn skip_field_content_with(tier: Tier, input: &[u8]) -> usize {
  #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
  {
    skip_field_content_neon_from(move || tier.proven(), input)
  }
  #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
  {
    skip_while_class_with::<FieldContent>(tier, input)
  }
}

/// Returns the number of bytes in `input` that match any of `needles`.
///
/// Unlike [`skip_until`] this never returns early — every byte is examined and
/// matching bytes are counted via SIMD popcount (`count_ones` on the bitmask).
/// Useful for counting newlines to build line-number tables, counting delimiter
/// occurrences, etc.
///
/// Runs at [`Tier::current`]; [`count_matches_with`] takes the tier.
#[inline(always)]
pub fn count_matches<Nd>(input: &[u8], needles: Nd) -> usize
where
  Nd: Needles,
{
  count_matches_from(Proven::current, input, needles)
}

/// [`count_matches`] at an explicit [`Tier`]: the same answer, from only the kernels
/// `tier` proves. Take the tier once, with [`Tier::current`], to keep the CPU
/// detection out of a hot loop.
#[inline(always)]
pub fn count_matches_with<Nd>(tier: Tier, input: &[u8], needles: Nd) -> usize
where
  Nd: Needles,
{
  count_matches_from(move || tier.proven(), input, needles)
}

/// [`count_matches_with`]'s body. It asks for the tier only where a kernel needs
/// it, past the short-input exit, so [`count_matches`] never consults
/// [`Tier::current`] for an input that exit answers.
#[inline(always)]
fn count_matches_from<Nd: Needles>(
  tier: impl FnOnce() -> Proven,
  input: &[u8],
  needles: Nd,
) -> usize {
  cfg_select! {
    all(target_arch = "aarch64", target_feature = "neon") => {
      if tier().neon() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
        return neon::count_matches(input, needles);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      count_matches_scalar(input, needles)
    }
    all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2") => {
      // Below one SSE2 chunk no kernel runs, so the tier is not asked for.
      if input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return count_matches_scalar(input, needles);
      }
      dispatch_count_matches_x86(tier(), input, needles)
    }
    target_arch = "wasm32" => {
      #[cfg(not(target_feature = "simd128"))]
      let _ = tier;
      #[cfg(target_feature = "simd128")]
      if tier().simd128() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
        return simd128::count_matches(input, needles);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      count_matches_scalar(input, needles)
    }
    _ => {
      let _ = tier;
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      count_matches_scalar(input, needles)
    }
  }
}

/// Returns the index of the **last** byte in `input` that matches any of
/// `needles`, or `None` if no byte matches.
///
/// Scans the entire input front-to-back, accumulating the rightmost match
/// position using SIMD bitmask `leading_zeros` to find the last set bit in
/// each chunk. The SIMD backends are the same as those used by [`skip_until`].
///
/// Runs at [`Tier::current`]; [`find_last_with`] takes the tier.
#[inline(always)]
pub fn find_last<Nd>(input: &[u8], needles: Nd) -> Option<usize>
where
  Nd: Needles,
{
  find_last_from(Proven::current, input, needles)
}

/// [`find_last`] at an explicit [`Tier`]: the same answer, from only the kernels
/// `tier` proves. Take the tier once, with [`Tier::current`], to keep the CPU
/// detection out of a hot loop.
#[inline(always)]
pub fn find_last_with<Nd>(tier: Tier, input: &[u8], needles: Nd) -> Option<usize>
where
  Nd: Needles,
{
  find_last_from(move || tier.proven(), input, needles)
}

/// [`find_last_with`]'s body. It asks for the tier only where a kernel needs it,
/// after the early exits, so the original `find_last` never consults
/// [`Tier::current`] for an input those exits answer.
#[inline(always)]
fn find_last_from<Nd, T>(tier: T, input: &[u8], needles: Nd) -> Option<usize>
where
  Nd: Needles,
  T: FnOnce() -> Proven,
{
  cfg_select! {
    all(target_arch = "aarch64", target_feature = "neon") => {
      if needles.needle_count() == 0 { return None; }
      if tier().neon() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
        return neon::find_last(input, needles);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      find_last_scalar(input, needles)
    }
    all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2") => {
      if needles.needle_count() == 0 { return None; }
      // Below one SSE2 chunk no kernel runs, so the tier is not asked for.
      if input.len() < 16 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return find_last_scalar(input, needles);
      }
      dispatch_find_last_x86(tier(), input, needles)
    }
    target_arch = "wasm32" => {
      #[cfg(not(target_feature = "simd128"))]
      let _ = tier;
      if needles.needle_count() == 0 { return None; }
      #[cfg(target_feature = "simd128")]
      if tier().simd128() {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
        return simd128::find_last(input, needles);
      }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      find_last_scalar(input, needles)
    }
    _ => {
      let _ = tier;
      if needles.needle_count() == 0 { return None; }
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      find_last_scalar(input, needles)
    }
  }
}

/// Returns the number of bytes before the first `\n`, or `input.len()` if
/// there is no newline. Equivalent to `skip_until(input, b'\n').unwrap_or(input.len())`.
///
/// Runs at [`Tier::current`]; [`skip_until_newline_with`] takes the tier.
#[inline(always)]
pub fn skip_until_newline(input: &[u8]) -> usize {
  skip_until_from::<true, _, _>(Proven::current, input, b'\n').unwrap_or(input.len())
}

/// [`skip_until_newline`] at an explicit [`Tier`]: the same answer, from only the kernels
/// `tier` proves. Take the tier once, with [`Tier::current`], to keep the CPU
/// detection out of a hot loop.
#[inline(always)]
pub fn skip_until_newline_with(tier: Tier, input: &[u8]) -> usize {
  skip_until_with(tier, input, b'\n').unwrap_or(input.len())
}

/// Returns `true` if any byte in `input` matches any of `needles`.
///
/// This is `skip_until(input, needles).is_some()` with a cleaner call-site name.
///
/// Runs at [`Tier::current`]; [`contains_any_with`] takes the tier.
#[inline(always)]
pub fn contains_any<Nd: Needles>(input: &[u8], needles: Nd) -> bool {
  skip_until_from::<true, _, _>(Proven::current, input, needles).is_some()
}

/// [`contains_any`] at an explicit [`Tier`]: the same answer, from only the kernels
/// `tier` proves. Take the tier once, with [`Tier::current`], to keep the CPU
/// detection out of a hot loop.
#[inline(always)]
pub fn contains_any_with<Nd: Needles>(tier: Tier, input: &[u8], needles: Nd) -> bool {
  skip_until_with(tier, input, needles).is_some()
}
