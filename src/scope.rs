//! Enter-once SIMD region dispatch: [`Tier::dispatch`], [`dispatch`],
//! [`WithTier`], and the sealed [`Scanner`] trait.
//!
//! Calling standalone `skip_*_with` helpers repeatedly in a parser loop pays a
//! tier branch, a cross-`#[target_feature]` call, `vzeroupper`, and constant
//! reloads on every call. [`Tier::dispatch`] matches the tier once and enters
//! a single `#[target_feature]` region where every [`Scanner`] method inlines
//! directly into the caller's loop with zero `unsafe` in user code.

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use crate::skip::neon;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use crate::skip::simd128;
#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
use crate::skip::sse2;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use crate::skip::{avx2, avx512};
use crate::{
  ClassSpec, Needles, Tier, TierKind,
  class::{FieldContent, Tchar},
  needles::OrNonAscii,
  tier::Kind,
};

mod sealed {
  /// Seals [`Scanner`](super::Scanner) so external crates cannot forge tier
  /// proof tokens.
  pub trait Sealed {}
}

/// A computation run inside a single dispatched SIMD region via
/// [`Tier::dispatch`] or [`dispatch`].
///
/// Implement this trait on a struct carrying the slice references or parser
/// state your loop needs, and mark [`call`](Self::call) (and any hot inner scan
/// helpers it calls) `#[inline(always)]`. That lets LLVM compile the entire
/// loop inside one `#[target_feature]` region, eliminating per-call tier
/// checks, cross-feature calls, `vzeroupper` transitions, register spills, and
/// repeated LUT or needle splat reloads.
///
/// Callers need no `unsafe`: the [`Scanner`] handed to [`call`](Self::call) is
/// a sealed zero-sized proof token for the dispatched [`Tier`].
///
/// # Examples
///
/// ```
/// use memspan::{Scanner, WithTier, dispatch};
///
/// struct CountHeaderValues<'a>(&'a [u8]);
///
/// impl WithTier for CountHeaderValues<'_> {
///   type Output = usize;
///
///   #[inline(always)]
///   fn call<S: Scanner>(self, scan: S) -> usize {
///     let mut rest = self.0;
///     let mut total = 0;
///     while !rest.is_empty() {
///       let name = scan.skip_tchar(rest);
///       let Some(after_name) = rest.get(name..) else { break };
///       let Some(after_colon) = after_name.strip_prefix(b":") else { break };
///       let val = scan.skip_field_content(after_colon);
///       total += val;
///       let Some(tail) = after_colon.get(val..) else { break };
///       let nl = scan.skip_until_newline(tail);
///       rest = tail.get(nl.saturating_add(1)..).unwrap_or(&[]);
///     }
///     total
///   }
/// }
///
/// let head = b"Host: example.com\r\nAccept: */*\r\n";
/// assert_eq!(dispatch(CountHeaderValues(head)), 12 + 4);
/// ```
pub trait WithTier {
  /// The value returned by [`call`](Self::call) and [`Tier::dispatch`].
  type Output;

  /// Runs this computation using `scan` at the dispatched SIMD tier.
  ///
  /// Mark implementations `#[inline(always)]` so LLVM compiles the loop body
  /// directly inside the tier's `#[target_feature]` region and hoists nibble
  /// lookup tables and needle splats into vector registers.
  fn call<S: Scanner>(self, scan: S) -> Self::Output;
}

/// Sealed, zero-sized SIMD scanner handle passed to [`WithTier::call`].
///
/// Every scanning operation mirrors the crate-root `skip_*`, `count_matches`,
/// `find_last`, and `contains_any` functions, executing with the tier proved
/// when [`Tier::dispatch`] entered the region and with no runtime tier
/// branching on each call.
///
/// Every implementation is zero-sized, `Copy`, `Send`, `Sync`, and `'static`.
/// Even if a `Scanner` escapes [`Tier::dispatch`] inside a closure or another
/// thread, calling its methods remains sound because every SIMD kernel callee
/// carries its own `#[target_feature]` attribute and the dispatched tier's CPU
/// features hold for the lifetime of the process.
pub trait Scanner: sealed::Sealed + Copy + Send + Sync + 'static {
  /// The [`Tier`] this scanner runs at.
  fn tier(self) -> Tier;

  /// The [`TierKind`] this scanner runs at.
  #[inline(always)]
  fn kind(self) -> TierKind {
    self.tier().kind()
  }

  /// Returns the index of the first byte in `input` that matches any of
  /// `needles`. See [`crate::skip_until`].
  fn skip_until<Nd: Needles>(self, input: &[u8], needles: Nd) -> Option<usize>;

  /// Returns the index of the first byte in `input` that matches any of
  /// `needles` or is not ASCII (`0x80..=0xFF`). See
  /// [`crate::skip_until_or_non_ascii`].
  #[inline(always)]
  fn skip_until_or_non_ascii<Nd: Needles>(self, input: &[u8], needles: Nd) -> Option<usize> {
    if needles.needle_count() == 0 {
      let n = self.skip_ascii(input);
      return (n < input.len()).then_some(n);
    }
    self.skip_until(input, OrNonAscii(needles))
  }

  /// Returns the number of leading bytes in `input` that match any of
  /// `needles`. See [`crate::skip_while`].
  fn skip_while<Nd: Needles>(self, input: &[u8], needles: Nd) -> usize;

  /// Returns the length of the leading ASCII binary-digit prefix (`0` or `1`).
  /// See [`crate::skip_binary`].
  fn skip_binary(self, input: &[u8]) -> usize;

  /// Returns the length of the leading ASCII decimal-digit prefix (`0..=9`).
  /// See [`crate::skip_digits`].
  fn skip_digits(self, input: &[u8]) -> usize;

  /// Returns the length of the leading ASCII hexadecimal-digit prefix. See
  /// [`crate::skip_hex_digits`].
  fn skip_hex_digits(self, input: &[u8]) -> usize;

  /// Returns the length of the leading ASCII octal-digit prefix (`0..=7`). See
  /// [`crate::skip_octal_digits`].
  fn skip_octal_digits(self, input: &[u8]) -> usize;

  /// Returns the length of the leading ASCII whitespace prefix. See
  /// [`crate::skip_whitespace`].
  fn skip_whitespace(self, input: &[u8]) -> usize;

  /// Returns the length of the leading ASCII alphabetic prefix. See
  /// [`crate::skip_alpha`].
  fn skip_alpha(self, input: &[u8]) -> usize;

  /// Returns the length of the leading ASCII alphanumeric prefix. See
  /// [`crate::skip_alphanumeric`].
  fn skip_alphanumeric(self, input: &[u8]) -> usize;

  /// Returns the length of the leading C-style identifier-start prefix. See
  /// [`crate::skip_ident_start`].
  fn skip_ident_start(self, input: &[u8]) -> usize;

  /// Returns the length of the leading C-style identifier-continuation prefix.
  /// See [`crate::skip_ident`].
  fn skip_ident(self, input: &[u8]) -> usize;

  /// Returns the length of the leading ASCII lowercase prefix (`a..=z`). See
  /// [`crate::skip_lower`].
  fn skip_lower(self, input: &[u8]) -> usize;

  /// Returns the length of the leading ASCII uppercase prefix (`A..=Z`). See
  /// [`crate::skip_upper`].
  fn skip_upper(self, input: &[u8]) -> usize;

  /// Returns the length of the leading ASCII byte prefix (`0x00..=0x7F`). See
  /// [`crate::skip_ascii`].
  fn skip_ascii(self, input: &[u8]) -> usize;

  /// Returns the length of the leading non-ASCII byte prefix (`0x80..=0xFF`).
  /// See [`crate::skip_non_ascii`].
  fn skip_non_ascii(self, input: &[u8]) -> usize;

  /// Returns the length of the leading ASCII graphic character prefix
  /// (`0x21..=0x7E`). See [`crate::skip_ascii_graphic`].
  fn skip_ascii_graphic(self, input: &[u8]) -> usize;

  /// Returns the length of the leading ASCII control character prefix
  /// (`0x00..=0x1F` and `0x7F`). See [`crate::skip_ascii_control`].
  fn skip_ascii_control(self, input: &[u8]) -> usize;

  /// Returns the length of the leading run of `input` whose bytes are all in
  /// `C`'s class. See [`crate::skip_while_class`].
  fn skip_while_class<C: ClassSpec>(self, input: &[u8]) -> usize;

  /// Returns the index of the first byte of `input` in `C`'s class, or `None`
  /// when no byte is in it. See [`crate::skip_until_class`].
  fn skip_until_class<C: ClassSpec>(self, input: &[u8]) -> Option<usize>;

  /// Returns the length of the leading run of RFC 9110 section 5.6.2 `tchar`
  /// bytes. See [`crate::skip_tchar`].
  #[inline(always)]
  fn skip_tchar(self, input: &[u8]) -> usize {
    self.skip_while_class::<Tchar>(input)
  }

  /// Returns the length of the leading run of RFC 9110 section 5.5
  /// field-content bytes. See [`crate::skip_field_content`].
  #[inline(always)]
  fn skip_field_content(self, input: &[u8]) -> usize {
    self.skip_while_class::<FieldContent>(input)
  }

  /// Returns the number of bytes in `input` that match any of `needles`. See
  /// [`crate::count_matches`].
  fn count_matches<Nd: Needles>(self, input: &[u8], needles: Nd) -> usize;

  /// Returns the index of the last byte in `input` that matches any of
  /// `needles`, or `None` if no byte matches. See [`crate::find_last`].
  fn find_last<Nd: Needles>(self, input: &[u8], needles: Nd) -> Option<usize>;

  /// Returns the number of bytes before the first `\n`, or `input.len()` if
  /// there is no newline. See [`crate::skip_until_newline`].
  #[inline(always)]
  fn skip_until_newline(self, input: &[u8]) -> usize {
    self.skip_until(input, b'\n').unwrap_or(input.len())
  }

  /// Returns `true` if any byte in `input` matches any of `needles`. See
  /// [`crate::contains_any`].
  #[inline(always)]
  fn contains_any<Nd: Needles>(self, input: &[u8], needles: Nd) -> bool {
    self.skip_until(input, needles).is_some()
  }
}

/// Private zero-sized proof tokens, one per tier this target compiles.
///
/// Placing the types in their own submodule ensures a token can only be
/// constructed via its `new` constructor: for x86/x86_64 SIMD tiers, `new`
/// carries the tier's exact `#[target_feature]` attribute so safe code can
/// only forge one inside a function already compiled with that feature set.
mod tokens {
  #[derive(Clone, Copy)]
  pub(super) struct ScalarScanner {
    _proof: (),
  }

  impl ScalarScanner {
    #[inline(always)]
    pub(super) const fn new() -> Self {
      Self { _proof: () }
    }
  }

  #[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
  ))]
  #[derive(Clone, Copy)]
  pub(super) struct Sse2Scanner {
    _proof: (),
  }

  #[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
  ))]
  impl Sse2Scanner {
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(super) fn new() -> Self {
      Self { _proof: () }
    }
  }

  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  #[derive(Clone, Copy)]
  pub(super) struct Avx2Scanner {
    _proof: (),
  }

  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  impl Avx2Scanner {
    #[inline]
    #[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
    pub(super) fn new() -> Self {
      Self { _proof: () }
    }
  }

  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  #[derive(Clone, Copy)]
  pub(super) struct Avx512Scanner {
    _proof: (),
  }

  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  impl Avx512Scanner {
    #[inline]
    #[target_feature(
      enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
    )]
    pub(super) fn new() -> Self {
      Self { _proof: () }
    }
  }

  #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
  #[derive(Clone, Copy)]
  pub(super) struct NeonScanner {
    _proof: (),
  }

  #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
  impl NeonScanner {
    #[inline(always)]
    pub(super) const fn new() -> Self {
      Self { _proof: () }
    }
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[derive(Clone, Copy)]
  pub(super) struct Simd128Scanner {
    _proof: (),
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  impl Simd128Scanner {
    #[inline(always)]
    pub(super) const fn new() -> Self {
      Self { _proof: () }
    }
  }
}

// ── ScalarScanner ────────────────────────────────────────────────────────────

macro_rules! scalar_builtin_classes {
  ($(($method:ident, $prefix_len:ident)),+ $(,)?) => {
    $(
      #[inline(always)]
      fn $method(self, input: &[u8]) -> usize {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        crate::skip::$prefix_len(input)
      }
    )+
  };
}

impl sealed::Sealed for tokens::ScalarScanner {}

impl Scanner for tokens::ScalarScanner {
  #[inline(always)]
  fn tier(self) -> Tier {
    Tier::from_kind(Kind::Scalar)
  }

  #[inline(always)]
  fn skip_until<Nd: Needles>(self, input: &[u8], needles: Nd) -> Option<usize> {
    if needles.needle_count() == 0 {
      return None;
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
    crate::skip::scalar_skip_until(input, needles)
  }

  #[inline(always)]
  fn skip_while<Nd: Needles>(self, input: &[u8], needles: Nd) -> usize {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
    needles.prefix_len(input)
  }

  scalar_builtin_classes!(
    (skip_binary, prefix_len_binary),
    (skip_digits, prefix_len_digits),
    (skip_hex_digits, prefix_len_hex_digits),
    (skip_octal_digits, prefix_len_octal_digits),
    (skip_whitespace, prefix_len_whitespace),
    (skip_alpha, prefix_len_alpha),
    (skip_alphanumeric, prefix_len_alphanumeric),
    (skip_ident_start, prefix_len_ident_start),
    (skip_ident, prefix_len_ident),
    (skip_lower, prefix_len_lower),
    (skip_upper, prefix_len_upper),
    (skip_ascii, prefix_len_ascii),
    (skip_non_ascii, prefix_len_non_ascii),
    (skip_ascii_graphic, prefix_len_ascii_graphic),
    (skip_ascii_control, prefix_len_ascii_control),
  );

  #[inline(always)]
  fn skip_while_class<C: ClassSpec>(self, input: &[u8]) -> usize {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
    crate::skip::prefix_len_class::<C>(input)
  }

  #[inline(always)]
  fn skip_until_class<C: ClassSpec>(self, input: &[u8]) -> Option<usize> {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
    crate::skip::find_class::<C>(input)
  }

  #[inline(always)]
  fn count_matches<Nd: Needles>(self, input: &[u8], needles: Nd) -> usize {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
    crate::skip::count_matches_scalar(input, needles)
  }

  #[inline(always)]
  fn find_last<Nd: Needles>(self, input: &[u8], needles: Nd) -> Option<usize> {
    if needles.needle_count() == 0 {
      return None;
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
    crate::skip::find_last_scalar(input, needles)
  }
}

// ── Sse2Scanner ──────────────────────────────────────────────────────────────

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
macro_rules! sse2_builtin_classes {
  ($(($method:ident, $prefix_len:ident)),+ $(,)?) => {
    $(
      #[inline(always)]
      fn $method(self, input: &[u8]) -> usize {
        if input.len() < 16 {
          #[cfg(memspan_tier_probe)]
          crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
          return crate::skip::$prefix_len(input);
        }
        if cfg!(memspan_disable_sse2) {
          #[cfg(memspan_tier_probe)]
          crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
          return crate::skip::cold_run(|| crate::skip::$prefix_len(input));
        }
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
        // SAFETY: `Sse2Scanner` is only constructed inside `enter_sse2` after
        // `Tier::dispatch` proves `Kind::Sse2` (and `target_feature = "sse2"`
        // holds for the whole build); the callee carries `#[target_feature]`.
        unsafe { sse2::$method(input) }
      }
    )+
  };
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
impl sealed::Sealed for tokens::Sse2Scanner {}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
impl Scanner for tokens::Sse2Scanner {
  #[inline(always)]
  fn tier(self) -> Tier {
    Tier::from_kind(Kind::Sse2)
  }

  #[inline(always)]
  fn skip_until<Nd: Needles>(self, input: &[u8], needles: Nd) -> Option<usize> {
    if needles.needle_count() == 0 {
      return None;
    }
    if input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return needles.tail_find(input);
    }
    if cfg!(memspan_disable_sse2) {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::cold_run(|| crate::skip::scalar_skip_until(input, needles));
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
    // SAFETY: `Sse2Scanner` is only constructed inside `enter_sse2` after
    // `Tier::dispatch` proves `Kind::Sse2` (and `target_feature = "sse2"`
    // holds for the whole build); the callee carries `#[target_feature]`.
    unsafe { sse2::skip_until(input, needles) }
  }

  #[inline(always)]
  fn skip_while<Nd: Needles>(self, input: &[u8], needles: Nd) -> usize {
    if needles.needle_count() <= 1 || input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return needles.prefix_len(input);
    }
    if cfg!(memspan_disable_sse2) {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::cold_prefix_len(input, &needles);
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
    // SAFETY: `Sse2Scanner` is only constructed inside `enter_sse2` after
    // `Tier::dispatch` proves `Kind::Sse2` (and `target_feature = "sse2"`
    // holds for the whole build); the callee carries `#[target_feature]`.
    unsafe { sse2::skip_while(input, needles) }
  }

  sse2_builtin_classes!(
    (skip_binary, prefix_len_binary),
    (skip_digits, prefix_len_digits),
    (skip_hex_digits, prefix_len_hex_digits),
    (skip_octal_digits, prefix_len_octal_digits),
    (skip_whitespace, prefix_len_whitespace),
    (skip_alpha, prefix_len_alpha),
    (skip_alphanumeric, prefix_len_alphanumeric),
    (skip_ident_start, prefix_len_ident_start),
    (skip_ident, prefix_len_ident),
    (skip_lower, prefix_len_lower),
    (skip_upper, prefix_len_upper),
    (skip_non_ascii, prefix_len_non_ascii),
    (skip_ascii_graphic, prefix_len_ascii_graphic),
    (skip_ascii_control, prefix_len_ascii_control),
  );

  #[inline(always)]
  fn skip_ascii(self, input: &[u8]) -> usize {
    if input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::prefix_len_ascii(input);
    }
    if input.len() > 256
      && crate::skip::CLASS_PROBE_OVERRIDE == 0
      && let Some(first16) = input.first_chunk::<16>()
    {
      let hi = u128::from_le_bytes(*first16) & 0x8080_8080_8080_8080_8080_8080_8080_8080;
      if hi != 0 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return (hi.trailing_zeros() / 8) as usize;
      }
    }
    if cfg!(memspan_disable_sse2) {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::cold_run(|| crate::skip::prefix_len_ascii(input));
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
    // SAFETY: `Sse2Scanner` is only constructed inside `enter_sse2` after
    // `Tier::dispatch` proves `Kind::Sse2` (and `target_feature = "sse2"`
    // holds for the whole build); the callee carries `#[target_feature]`.
    unsafe { sse2::skip_ascii(input) }
  }

  #[inline(always)]
  fn skip_while_class<C: ClassSpec>(self, input: &[u8]) -> usize {
    if input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::prefix_len_class::<C>(input);
    }
    if cfg!(memspan_disable_sse2) {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::cold_run(|| crate::skip::prefix_len_class::<C>(input));
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
    // SAFETY: `Sse2Scanner` is only constructed inside `enter_sse2` after
    // `Tier::dispatch` proves `Kind::Sse2` (and `target_feature = "sse2"`
    // holds for the whole build); the callee carries `#[target_feature]`.
    unsafe { sse2::skip_while_class::<C>(input) }
  }

  #[inline(always)]
  fn skip_until_class<C: ClassSpec>(self, input: &[u8]) -> Option<usize> {
    if input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::find_class::<C>(input);
    }
    if cfg!(memspan_disable_sse2) {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::cold_run(|| crate::skip::find_class::<C>(input));
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
    // SAFETY: `Sse2Scanner` is only constructed inside `enter_sse2` after
    // `Tier::dispatch` proves `Kind::Sse2` (and `target_feature = "sse2"`
    // holds for the whole build); the callee carries `#[target_feature]`.
    unsafe { sse2::skip_until_class::<C>(input) }
  }

  #[inline(always)]
  fn count_matches<Nd: Needles>(self, input: &[u8], needles: Nd) -> usize {
    if input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::count_matches_scalar(input, needles);
    }
    if cfg!(memspan_disable_sse2) {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::cold_count_matches(input, &needles);
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
    // SAFETY: `Sse2Scanner` is only constructed inside `enter_sse2` after
    // `Tier::dispatch` proves `Kind::Sse2` (and `target_feature = "sse2"`
    // holds for the whole build); the callee carries `#[target_feature]`.
    unsafe { sse2::count_matches(input, needles) }
  }

  #[inline(always)]
  fn find_last<Nd: Needles>(self, input: &[u8], needles: Nd) -> Option<usize> {
    if needles.needle_count() == 0 {
      return None;
    }
    if input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::find_last_scalar(input, needles);
    }
    if cfg!(memspan_disable_sse2) {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::cold_find_last(input, &needles);
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
    // SAFETY: `Sse2Scanner` is only constructed inside `enter_sse2` after
    // `Tier::dispatch` proves `Kind::Sse2` (and `target_feature = "sse2"`
    // holds for the whole build); the callee carries `#[target_feature]`.
    unsafe { sse2::find_last(input, needles) }
  }
}

// ── Avx2Scanner ──────────────────────────────────────────────────────────────

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
macro_rules! avx2_builtin_classes {
  ($(($method:ident, $prefix_len:ident)),+ $(,)?) => {
    $(
      #[inline(always)]
      fn $method(self, input: &[u8]) -> usize {
        if input.len() < 16 {
          #[cfg(memspan_tier_probe)]
          crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
          return crate::skip::$prefix_len(input);
        }
        if input.len() >= 32 {
          #[cfg(memspan_tier_probe)]
          crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
          // SAFETY: `Avx2Scanner` is only constructed inside `enter_avx2` after
          // `Tier::dispatch` proves the x86-64-v3 set (`Tier`'s invariant);
          // those features hold for the process lifetime and the callee carries
          // `#[target_feature]` for them.
          return unsafe { avx2::$method(input) };
        }
        if cfg!(memspan_disable_sse2) {
          #[cfg(memspan_tier_probe)]
          crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
          return crate::skip::cold_run(|| crate::skip::$prefix_len(input));
        }
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
        // SAFETY: `Avx2Scanner` proves the x86-64-v3 set, which includes SSE2,
        // and the callee carries `#[target_feature(enable = "sse2")]`.
        unsafe { sse2::$method(input) }
      }
    )+
  };
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
impl sealed::Sealed for tokens::Avx2Scanner {}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
impl Scanner for tokens::Avx2Scanner {
  #[inline(always)]
  fn tier(self) -> Tier {
    Tier::from_kind(Kind::Avx2)
  }

  #[inline(always)]
  fn skip_until<Nd: Needles>(self, input: &[u8], needles: Nd) -> Option<usize> {
    if needles.needle_count() == 0 {
      return None;
    }
    if input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return needles.tail_find(input);
    }
    if input.len() >= 32 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
      // SAFETY: `Avx2Scanner` is only constructed inside `enter_avx2` after
      // `Tier::dispatch` proves the x86-64-v3 set (`Tier`'s invariant); those
      // features hold for the process lifetime and the callee carries
      // `#[target_feature]` for them.
      return unsafe { avx2::skip_until(input, needles) };
    }
    if cfg!(memspan_disable_sse2) {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::cold_run(|| crate::skip::scalar_skip_until(input, needles));
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
    if !crate::needles::fixed_count(&needles) {
      return crate::skip::cold_run(|| {
        // SAFETY: `Avx2Scanner` proves the x86-64-v3 set, which includes SSE2,
        // `cold_run` invokes the closure synchronously, and the callee carries
        // `#[target_feature(enable = "sse2")]`.
        unsafe { sse2::skip_until(input, crate::needles::ColdNeedles(needles)) }
      });
    }
    // SAFETY: `Avx2Scanner` proves the x86-64-v3 set, which includes SSE2, and
    // the callee carries `#[target_feature(enable = "sse2")]`.
    unsafe { sse2::skip_until(input, needles) }
  }

  #[inline(always)]
  fn skip_while<Nd: Needles>(self, input: &[u8], needles: Nd) -> usize {
    if needles.needle_count() <= 1 || input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return needles.prefix_len(input);
    }
    if input.len() >= 32 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
      // SAFETY: `Avx2Scanner` is only constructed inside `enter_avx2` after
      // `Tier::dispatch` proves the x86-64-v3 set (`Tier`'s invariant); those
      // features hold for the process lifetime and the callee carries
      // `#[target_feature]` for them.
      return unsafe { avx2::skip_while(input, needles) };
    }
    if cfg!(memspan_disable_sse2) {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::cold_prefix_len(input, &needles);
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
    if !crate::needles::fixed_count(&needles) {
      return crate::skip::cold_run(|| {
        // SAFETY: `Avx2Scanner` proves the x86-64-v3 set, which includes SSE2,
        // `cold_run` invokes the closure synchronously, and the callee carries
        // `#[target_feature(enable = "sse2")]`.
        unsafe { sse2::skip_while(input, crate::needles::ColdNeedles(needles)) }
      });
    }
    // SAFETY: `Avx2Scanner` proves the x86-64-v3 set, which includes SSE2, and
    // the callee carries `#[target_feature(enable = "sse2")]`.
    unsafe { sse2::skip_while(input, needles) }
  }

  avx2_builtin_classes!(
    (skip_binary, prefix_len_binary),
    (skip_digits, prefix_len_digits),
    (skip_hex_digits, prefix_len_hex_digits),
    (skip_octal_digits, prefix_len_octal_digits),
    (skip_whitespace, prefix_len_whitespace),
    (skip_alpha, prefix_len_alpha),
    (skip_alphanumeric, prefix_len_alphanumeric),
    (skip_ident_start, prefix_len_ident_start),
    (skip_ident, prefix_len_ident),
    (skip_lower, prefix_len_lower),
    (skip_upper, prefix_len_upper),
    (skip_non_ascii, prefix_len_non_ascii),
    (skip_ascii_graphic, prefix_len_ascii_graphic),
    (skip_ascii_control, prefix_len_ascii_control),
  );

  #[inline(always)]
  fn skip_ascii(self, input: &[u8]) -> usize {
    if input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::prefix_len_ascii(input);
    }
    if input.len() > 256
      && crate::skip::CLASS_PROBE_OVERRIDE == 0
      && let Some(first16) = input.first_chunk::<16>()
    {
      let hi = u128::from_le_bytes(*first16) & 0x8080_8080_8080_8080_8080_8080_8080_8080;
      if hi != 0 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return (hi.trailing_zeros() / 8) as usize;
      }
    }
    if input.len() < 64 && !cfg!(memspan_disable_sse2) {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
      // SAFETY: `Avx2Scanner` proves the x86-64-v3 set, which includes SSE2,
      // and the callee carries `#[target_feature(enable = "sse2")]`.
      return unsafe { sse2::skip_ascii(input) };
    }
    if input.len() >= 32 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
      // SAFETY: `Avx2Scanner` proves the x86-64-v3 set (`Tier`'s invariant),
      // and the callee carries `#[target_feature]` for it.
      return unsafe { avx2::skip_ascii(input) };
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
    crate::skip::cold_run(|| crate::skip::prefix_len_ascii(input))
  }

  #[inline(always)]
  fn skip_while_class<C: ClassSpec>(self, input: &[u8]) -> usize {
    if input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::prefix_len_class::<C>(input);
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
    if input.len() >= 32 {
      // SAFETY: `Avx2Scanner` proves the x86-64-v3 set (`Tier`'s invariant),
      // and the callee carries `#[target_feature]` for it.
      return unsafe { avx2::skip_while_class::<C>(input) };
    }
    // SAFETY: `Avx2Scanner` proves the x86-64-v3 set (`Tier`'s invariant),
    // and this 128-bit x86-64-v3 kernel carries `#[target_feature]` for it.
    unsafe { sse2::skip_while_class_v3::<C>(input) }
  }

  #[inline(always)]
  fn skip_until_class<C: ClassSpec>(self, input: &[u8]) -> Option<usize> {
    if input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::find_class::<C>(input);
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
    if input.len() >= 32 {
      // SAFETY: `Avx2Scanner` proves the x86-64-v3 set (`Tier`'s invariant),
      // and the callee carries `#[target_feature]` for it.
      return unsafe { avx2::skip_until_class::<C>(input) };
    }
    // SAFETY: `Avx2Scanner` proves the x86-64-v3 set (`Tier`'s invariant),
    // and this 128-bit x86-64-v3 kernel carries `#[target_feature]` for it.
    unsafe { sse2::skip_until_class_v3::<C>(input) }
  }

  #[inline(always)]
  fn count_matches<Nd: Needles>(self, input: &[u8], needles: Nd) -> usize {
    if input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::count_matches_scalar(input, needles);
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
    // SAFETY: `Avx2Scanner` proves the x86-64-v3 set (`Tier`'s invariant),
    // and the callee carries `#[target_feature]` for it.
    unsafe { avx2::count_matches(input, needles) }
  }

  #[inline(always)]
  fn find_last<Nd: Needles>(self, input: &[u8], needles: Nd) -> Option<usize> {
    if needles.needle_count() == 0 {
      return None;
    }
    if input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::find_last_scalar(input, needles);
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
    // SAFETY: `Avx2Scanner` proves the x86-64-v3 set (`Tier`'s invariant),
    // and the callee carries `#[target_feature]` for it.
    unsafe { avx2::find_last(input, needles) }
  }
}

// ── Avx512Scanner ────────────────────────────────────────────────────────────

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
macro_rules! avx512_builtin_classes {
  ($(($method:ident, $prefix_len:ident)),+ $(,)?) => {
    $(
      #[inline(always)]
      fn $method(self, input: &[u8]) -> usize {
        if input.len() < 16 {
          #[cfg(memspan_tier_probe)]
          crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
          return crate::skip::$prefix_len(input);
        }
        if input.len() >= 64 {
          #[cfg(memspan_tier_probe)]
          crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx512);
          // SAFETY: `Avx512Scanner` is only constructed inside `enter_avx512`
          // after `Tier::dispatch` proves the Ice Lake set (`Tier`'s
          // invariant); those features hold for the process lifetime and the
          // callee carries `#[target_feature]` for them.
          return unsafe { avx512::$method(input) };
        }
        if input.len() >= 32 {
          #[cfg(memspan_tier_probe)]
          crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
          // SAFETY: `Avx512Scanner` proves the Ice Lake set, which is a
          // superset of x86-64-v3, and the callee carries `#[target_feature]`
          // for x86-64-v3.
          return unsafe { avx2::$method(input) };
        }
        if cfg!(memspan_disable_sse2) {
          #[cfg(memspan_tier_probe)]
          crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
          return crate::skip::cold_run(|| crate::skip::$prefix_len(input));
        }
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
        // SAFETY: `Avx512Scanner` proves the Ice Lake set, which includes SSE2,
        // and the callee carries `#[target_feature(enable = "sse2")]`.
        unsafe { sse2::$method(input) }
      }
    )+
  };
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
impl sealed::Sealed for tokens::Avx512Scanner {}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
impl Scanner for tokens::Avx512Scanner {
  #[inline(always)]
  fn tier(self) -> Tier {
    Tier::from_kind(Kind::Avx512)
  }

  #[inline(always)]
  fn skip_until<Nd: Needles>(self, input: &[u8], needles: Nd) -> Option<usize> {
    if needles.needle_count() == 0 {
      return None;
    }
    if input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return needles.tail_find(input);
    }
    if input.len() >= 64 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx512);
      // SAFETY: `Avx512Scanner` is only constructed inside `enter_avx512` after
      // `Tier::dispatch` proves the Ice Lake set (`Tier`'s invariant); those
      // features hold for the process lifetime and the callee carries
      // `#[target_feature]` for them.
      return unsafe { avx512::skip_until(input, needles) };
    }
    if input.len() >= 32 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
      // SAFETY: `Avx512Scanner` proves the Ice Lake set, which is a superset of
      // x86-64-v3, and the callee carries `#[target_feature]` for x86-64-v3.
      return unsafe { avx2::skip_until(input, needles) };
    }
    if cfg!(memspan_disable_sse2) {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::cold_run(|| crate::skip::scalar_skip_until(input, needles));
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
    if !crate::needles::fixed_count(&needles) {
      return crate::skip::cold_run(|| {
        // SAFETY: `Avx512Scanner` proves the Ice Lake set, which includes SSE2,
        // `cold_run` invokes the closure synchronously, and the callee carries
        // `#[target_feature(enable = "sse2")]`.
        unsafe { sse2::skip_until(input, crate::needles::ColdNeedles(needles)) }
      });
    }
    // SAFETY: `Avx512Scanner` proves the Ice Lake set, which includes SSE2, and
    // the callee carries `#[target_feature(enable = "sse2")]`.
    unsafe { sse2::skip_until(input, needles) }
  }

  #[inline(always)]
  fn skip_while<Nd: Needles>(self, input: &[u8], needles: Nd) -> usize {
    if needles.needle_count() <= 1 || input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return needles.prefix_len(input);
    }
    if input.len() >= 64 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx512);
      // SAFETY: `Avx512Scanner` is only constructed inside `enter_avx512` after
      // `Tier::dispatch` proves the Ice Lake set (`Tier`'s invariant); those
      // features hold for the process lifetime and the callee carries
      // `#[target_feature]` for them.
      return unsafe { avx512::skip_while(input, needles) };
    }
    if input.len() >= 32 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
      // SAFETY: `Avx512Scanner` proves the Ice Lake set, which is a superset of
      // x86-64-v3, and the callee carries `#[target_feature]` for x86-64-v3.
      return unsafe { avx2::skip_while(input, needles) };
    }
    if cfg!(memspan_disable_sse2) {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::cold_prefix_len(input, &needles);
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
    if !crate::needles::fixed_count(&needles) {
      return crate::skip::cold_run(|| {
        // SAFETY: `Avx512Scanner` proves the Ice Lake set, which includes SSE2,
        // `cold_run` invokes the closure synchronously, and the callee carries
        // `#[target_feature(enable = "sse2")]`.
        unsafe { sse2::skip_while(input, crate::needles::ColdNeedles(needles)) }
      });
    }
    // SAFETY: `Avx512Scanner` proves the Ice Lake set, which includes SSE2, and
    // the callee carries `#[target_feature(enable = "sse2")]`.
    unsafe { sse2::skip_while(input, needles) }
  }

  avx512_builtin_classes!(
    (skip_binary, prefix_len_binary),
    (skip_digits, prefix_len_digits),
    (skip_hex_digits, prefix_len_hex_digits),
    (skip_octal_digits, prefix_len_octal_digits),
    (skip_whitespace, prefix_len_whitespace),
    (skip_alpha, prefix_len_alpha),
    (skip_alphanumeric, prefix_len_alphanumeric),
    (skip_ident_start, prefix_len_ident_start),
    (skip_ident, prefix_len_ident),
    (skip_lower, prefix_len_lower),
    (skip_upper, prefix_len_upper),
    (skip_non_ascii, prefix_len_non_ascii),
    (skip_ascii_graphic, prefix_len_ascii_graphic),
    (skip_ascii_control, prefix_len_ascii_control),
  );

  #[inline(always)]
  fn skip_ascii(self, input: &[u8]) -> usize {
    if input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::prefix_len_ascii(input);
    }
    if input.len() > 256
      && crate::skip::CLASS_PROBE_OVERRIDE == 0
      && let Some(first16) = input.first_chunk::<16>()
    {
      let hi = u128::from_le_bytes(*first16) & 0x8080_8080_8080_8080_8080_8080_8080_8080;
      if hi != 0 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return (hi.trailing_zeros() / 8) as usize;
      }
    }
    if input.len() < 64 && !cfg!(memspan_disable_sse2) {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
      // SAFETY: `Avx512Scanner` proves the Ice Lake set, which includes SSE2,
      // and the callee carries `#[target_feature(enable = "sse2")]`.
      return unsafe { sse2::skip_ascii(input) };
    }
    if input.len() >= 64 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx512);
      // SAFETY: `Avx512Scanner` proves the Ice Lake set (`Tier`'s invariant),
      // and the callee carries `#[target_feature]` for it.
      return unsafe { avx512::skip_ascii(input) };
    }
    if input.len() >= 32 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
      // SAFETY: `Avx512Scanner` proves the Ice Lake set, which is a superset of
      // x86-64-v3, and the callee carries `#[target_feature]` for x86-64-v3.
      return unsafe { avx2::skip_ascii(input) };
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
    crate::skip::cold_run(|| crate::skip::prefix_len_ascii(input))
  }

  #[inline(always)]
  fn skip_while_class<C: ClassSpec>(self, input: &[u8]) -> usize {
    if input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::prefix_len_class::<C>(input);
    }
    if input.len() >= 64 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx512);
      // SAFETY: `Avx512Scanner` proves the Ice Lake set (`Tier`'s invariant),
      // and the callee carries `#[target_feature]` for it.
      return unsafe { avx512::skip_while_class::<C>(input) };
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
    if input.len() >= 32 {
      // SAFETY: `Avx512Scanner` proves the Ice Lake set, which is a superset of
      // x86-64-v3, and the callee carries `#[target_feature]` for x86-64-v3.
      return unsafe { avx2::skip_while_class::<C>(input) };
    }
    // SAFETY: `Avx512Scanner` proves the Ice Lake set, which is a superset of
    // x86-64-v3, and this 128-bit x86-64-v3 kernel carries `#[target_feature]`
    // for x86-64-v3.
    unsafe { sse2::skip_while_class_v3::<C>(input) }
  }

  #[inline(always)]
  fn skip_until_class<C: ClassSpec>(self, input: &[u8]) -> Option<usize> {
    if input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::find_class::<C>(input);
    }
    if input.len() >= 64 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx512);
      // SAFETY: `Avx512Scanner` proves the Ice Lake set (`Tier`'s invariant),
      // and the callee carries `#[target_feature]` for it.
      return unsafe { avx512::skip_until_class::<C>(input) };
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
    if input.len() >= 32 {
      // SAFETY: `Avx512Scanner` proves the Ice Lake set, which is a superset of
      // x86-64-v3, and the callee carries `#[target_feature]` for x86-64-v3.
      return unsafe { avx2::skip_until_class::<C>(input) };
    }
    // SAFETY: `Avx512Scanner` proves the Ice Lake set, which is a superset of
    // x86-64-v3, and this 128-bit x86-64-v3 kernel carries `#[target_feature]`
    // for x86-64-v3.
    unsafe { sse2::skip_until_class_v3::<C>(input) }
  }

  #[inline(always)]
  fn count_matches<Nd: Needles>(self, input: &[u8], needles: Nd) -> usize {
    if input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::count_matches_scalar(input, needles);
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx512);
    // SAFETY: `Avx512Scanner` proves the Ice Lake set (`Tier`'s invariant),
    // and the callee carries `#[target_feature]` for it.
    unsafe { avx512::count_matches(input, needles) }
  }

  #[inline(always)]
  fn find_last<Nd: Needles>(self, input: &[u8], needles: Nd) -> Option<usize> {
    if needles.needle_count() == 0 {
      return None;
    }
    if input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::find_last_scalar(input, needles);
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx512);
    // SAFETY: `Avx512Scanner` proves the Ice Lake set (`Tier`'s invariant),
    // and the callee carries `#[target_feature]` for it.
    unsafe { avx512::find_last(input, needles) }
  }
}

// ── NeonScanner ──────────────────────────────────────────────────────────────

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
macro_rules! neon_builtin_classes {
  ($(($method:ident, $prefix_len:ident)),+ $(,)?) => {
    $(
      #[inline(always)]
      fn $method(self, input: &[u8]) -> usize {
        if input.len() < 32 {
          #[cfg(memspan_tier_probe)]
          crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
          return crate::skip::$prefix_len(input);
        }
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
        neon::$method(input)
      }
    )+
  };
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
impl sealed::Sealed for tokens::NeonScanner {}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
impl Scanner for tokens::NeonScanner {
  #[inline(always)]
  fn tier(self) -> Tier {
    Tier::from_kind(Kind::Neon)
  }

  #[inline(always)]
  fn skip_until<Nd: Needles>(self, input: &[u8], needles: Nd) -> Option<usize> {
    if needles.needle_count() == 0 {
      return None;
    }
    if input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return needles.tail_find(input);
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
    neon::skip_until(input, needles)
  }

  #[inline(always)]
  fn skip_while<Nd: Needles>(self, input: &[u8], needles: Nd) -> usize {
    if needles.needle_count() <= 1 || input.len() < 32 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return needles.prefix_len(input);
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
    neon::skip_while(input, needles)
  }

  neon_builtin_classes!(
    (skip_binary, prefix_len_binary),
    (skip_digits, prefix_len_digits),
    (skip_hex_digits, prefix_len_hex_digits),
    (skip_octal_digits, prefix_len_octal_digits),
    (skip_whitespace, prefix_len_whitespace),
    (skip_alpha, prefix_len_alpha),
    (skip_alphanumeric, prefix_len_alphanumeric),
    (skip_ident_start, prefix_len_ident_start),
    (skip_ident, prefix_len_ident),
    (skip_lower, prefix_len_lower),
    (skip_upper, prefix_len_upper),
    (skip_non_ascii, prefix_len_non_ascii),
    (skip_ascii_graphic, prefix_len_ascii_graphic),
    (skip_ascii_control, prefix_len_ascii_control),
  );

  #[inline(always)]
  fn skip_ascii(self, input: &[u8]) -> usize {
    if input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::prefix_len_ascii(input);
    }
    if input.len() > 256
      && crate::skip::CLASS_PROBE_OVERRIDE == 0
      && let Some(first16) = input.first_chunk::<16>()
    {
      let hi = u128::from_le_bytes(*first16) & 0x8080_8080_8080_8080_8080_8080_8080_8080;
      if hi != 0 {
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
        return (hi.trailing_zeros() / 8) as usize;
      }
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
    neon::skip_ascii(input)
  }

  #[inline(always)]
  fn skip_while_class<C: ClassSpec>(self, input: &[u8]) -> usize {
    if input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::prefix_len_class::<C>(input);
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
    neon::skip_while_class::<C>(input)
  }

  #[inline(always)]
  fn skip_until_class<C: ClassSpec>(self, input: &[u8]) -> Option<usize> {
    if input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::find_class::<C>(input);
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
    neon::skip_until_class::<C>(input)
  }

  #[inline(always)]
  fn count_matches<Nd: Needles>(self, input: &[u8], needles: Nd) -> usize {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
    neon::count_matches(input, needles)
  }

  #[inline(always)]
  fn find_last<Nd: Needles>(self, input: &[u8], needles: Nd) -> Option<usize> {
    if needles.needle_count() == 0 {
      return None;
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
    neon::find_last(input, needles)
  }
}

// ── Simd128Scanner ───────────────────────────────────────────────────────────

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
macro_rules! simd128_builtin_classes {
  ($(($method:ident, $prefix_len:ident)),+ $(,)?) => {
    $(
      #[inline(always)]
      fn $method(self, input: &[u8]) -> usize {
        if input.len() < 16 {
          #[cfg(memspan_tier_probe)]
          crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
          return crate::skip::$prefix_len(input);
        }
        #[cfg(memspan_tier_probe)]
        crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
        simd128::$method(input)
      }
    )+
  };
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
impl sealed::Sealed for tokens::Simd128Scanner {}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
impl Scanner for tokens::Simd128Scanner {
  #[inline(always)]
  fn tier(self) -> Tier {
    Tier::from_kind(Kind::Simd128)
  }

  #[inline(always)]
  fn skip_until<Nd: Needles>(self, input: &[u8], needles: Nd) -> Option<usize> {
    if needles.needle_count() == 0 {
      return None;
    }
    if input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return needles.tail_find(input);
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
    simd128::skip_until(input, needles)
  }

  #[inline(always)]
  fn skip_while<Nd: Needles>(self, input: &[u8], needles: Nd) -> usize {
    if needles.needle_count() <= 1 || input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return needles.prefix_len(input);
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
    simd128::skip_while(input, needles)
  }

  simd128_builtin_classes!(
    (skip_binary, prefix_len_binary),
    (skip_digits, prefix_len_digits),
    (skip_hex_digits, prefix_len_hex_digits),
    (skip_octal_digits, prefix_len_octal_digits),
    (skip_whitespace, prefix_len_whitespace),
    (skip_alpha, prefix_len_alpha),
    (skip_alphanumeric, prefix_len_alphanumeric),
    (skip_ident_start, prefix_len_ident_start),
    (skip_ident, prefix_len_ident),
    (skip_lower, prefix_len_lower),
    (skip_upper, prefix_len_upper),
    (skip_ascii, prefix_len_ascii),
    (skip_non_ascii, prefix_len_non_ascii),
    (skip_ascii_graphic, prefix_len_ascii_graphic),
    (skip_ascii_control, prefix_len_ascii_control),
  );

  #[inline(always)]
  fn skip_while_class<C: ClassSpec>(self, input: &[u8]) -> usize {
    if input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::prefix_len_class::<C>(input);
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
    simd128::skip_while_class::<C>(input)
  }

  #[inline(always)]
  fn skip_until_class<C: ClassSpec>(self, input: &[u8]) -> Option<usize> {
    if input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::find_class::<C>(input);
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
    simd128::skip_until_class::<C>(input)
  }

  #[inline(always)]
  fn count_matches<Nd: Needles>(self, input: &[u8], needles: Nd) -> usize {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
    simd128::count_matches(input, needles)
  }

  #[inline(always)]
  fn find_last<Nd: Needles>(self, input: &[u8], needles: Nd) -> Option<usize> {
    if needles.needle_count() == 0 {
      return None;
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
    simd128::find_last(input, needles)
  }
}

// ── Per-tier region trampolines ──────────────────────────────────────────────

#[cfg_attr(
  any(
    all(
      any(target_arch = "x86", target_arch = "x86_64"),
      target_feature = "sse2"
    ),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128"),
  ),
  cold,
  inline
)]
#[cfg_attr(
  not(any(
    all(
      any(target_arch = "x86", target_arch = "x86_64"),
      target_feature = "sse2"
    ),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128"),
  )),
  inline(always)
)]
fn enter_scalar<F: WithTier>(f: F) -> F::Output {
  f.call(tokens::ScalarScanner::new())
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline]
#[target_feature(enable = "sse2")]
fn enter_sse2<F: WithTier>(f: F) -> F::Output {
  f.call(tokens::Sse2Scanner::new())
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn enter_avx2<F: WithTier>(f: F) -> F::Output {
  f.call(tokens::Avx2Scanner::new())
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
fn enter_avx512<F: WithTier>(f: F) -> F::Output {
  f.call(tokens::Avx512Scanner::new())
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
fn enter_neon<F: WithTier>(f: F) -> F::Output {
  f.call(tokens::NeonScanner::new())
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn enter_simd128<F: WithTier>(f: F) -> F::Output {
  f.call(tokens::Simd128Scanner::new())
}

impl Tier {
  /// Enters this tier's SIMD region once and runs `f` with a zero-sized
  /// [`Scanner`] bound to this tier.
  ///
  /// Matching the tier once at the region boundary lets LLVM compile the entire
  /// body of [`WithTier::call`] (when marked `#[inline(always)]`) under one
  /// `#[target_feature]` set, avoiding per-call tier checks, cross-feature
  /// calls, `vzeroupper` transitions, register spills, and repeated constant
  /// reloads across multi-scan loops.
  #[inline(always)]
  pub fn dispatch<F: WithTier>(self, f: F) -> F::Output {
    match self.select() {
      Kind::Scalar => enter_scalar(f),
      #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "sse2"
      ))]
      Kind::Sse2 => {
        // SAFETY: `self.select()` returned `Kind::Sse2`, which proves SSE2
        // (`Tier`'s invariant), the exact feature `enter_sse2` enables.
        unsafe { enter_sse2(f) }
      }
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Kind::Avx2 => {
        // SAFETY: `self.select()` returned `Kind::Avx2`, which proves the
        // x86-64-v3 set (`Tier`'s invariant), the exact feature set
        // `enter_avx2` enables.
        unsafe { enter_avx2(f) }
      }
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Kind::Avx512 => {
        // SAFETY: `self.select()` returned `Kind::Avx512`, which proves the
        // Ice Lake set (`Tier`'s invariant), the exact feature set
        // `enter_avx512` enables.
        unsafe { enter_avx512(f) }
      }
      #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
      Kind::Neon => enter_neon(f),
      #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
      Kind::Simd128 => enter_simd128(f),
    }
  }
}

/// Enters [`Tier::current`]'s SIMD region once and runs `f`.
///
/// Equivalent to `Tier::current().dispatch(f)`. See [`WithTier`] and
/// [`Tier::dispatch`] for details.
#[inline]
pub fn dispatch<F: WithTier>(f: F) -> F::Output {
  Tier::current().dispatch(f)
}
