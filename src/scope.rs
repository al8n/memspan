//! Enter-once SIMD region dispatch: [`Tier::dispatch`], [`dispatch`],
//! [`WithTier`], and the sealed [`Scanner`] trait.
//!
//! Calling standalone `skip_*_with` helpers repeatedly in a parser loop pays a
//! tier branch, a cross-`#[target_feature]` call, `vzeroupper`, and constant
//! reloads on every call. [`Tier::dispatch`] matches the tier once and enters
//! a single `#[target_feature]` region, with zero `unsafe` in user code, where
//! no [`Scanner`] method asks for the tier again. The trait's docs say which
//! methods inline into the caller's loop.

#[cfg(all(target_arch = "x86", target_feature = "sse2"))]
use core::arch::x86::*;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use core::arch::x86_64::*;

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
use crate::class::table::ClassTable;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use crate::needles::arch::x86::{Avx2, Avx512, eq_any_mask_avx2, eq_any_mask_avx512};
#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
use crate::needles::{NeedleSet, arch::x86::eq_any_mask_sse2};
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
  ClassSpec, ClassTriple, Needles, Tier, TierKind,
  class::{FieldContent, Tchar},
  mask,
  needles::OrNonAscii,
  tier::Kind,
};

mod sealed {
  /// Seals [`Scanner`](super::Scanner) so external crates cannot forge tier
  /// proof tokens.
  pub trait Sealed {}
}

/// Returns the index of the first byte in `block` that is in `C`, or 16 if
/// none is in the class. Runs at the build's baseline without dispatch.
#[inline(always)]
pub fn first_of_class_16<C: ClassSpec>(block: &[u8; 16]) -> usize {
  if !cfg!(memspan_force_scalar) {
    #[cfg(all(
      any(target_arch = "x86", target_arch = "x86_64"),
      target_feature = "sse2"
    ))]
    if !cfg!(memspan_disable_sse2) {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
      let bits = sse2_movemask(sse2_class_mask::<C>(load_chunk_16(block)));
      return (bits | (1 << 16)).trailing_zeros() as usize;
    }

    #[cfg(all(
      target_arch = "aarch64",
      target_feature = "neon",
      target_endian = "little"
    ))]
    {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
      let lanes = neon::members::<C>(crate::neon_safe::load_chunk(block));
      return neon::nibble_mask(lanes).trailing_zeros() as usize / 4;
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if !cfg!(memspan_disable_simd128) {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
      let bits = simd128::members::<C>(simd128::load_chunk(block));
      return (bits | (1 << 16)).trailing_zeros() as usize;
    }
  }

  #[cfg(memspan_tier_probe)]
  crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
  crate::skip::find_class::<C>(block).unwrap_or(16)
}

/// A computation run inside a single dispatched SIMD region via
/// [`Tier::dispatch`] or [`dispatch`].
///
/// Implement this trait on a struct carrying the slice references or parser
/// state your loop needs, and mark [`call`](Self::call) (and any hot inner scan
/// helpers it calls) `#[inline(always)]`. That lets LLVM compile the entire
/// loop inside one `#[target_feature]` region, and the tier is checked once.
/// The common scans then run without a call; [`Scanner`] lists which do. LLVM
/// can also keep lookup tables and needle splats in registers from one scan to
/// the next, as far as the registers go.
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
  /// directly inside the tier's `#[target_feature]` region, where it can keep
  /// nibble lookup tables and needle splats in vector registers.
  fn call<S: Scanner>(self, scan: S) -> Self::Output;
}

/// Sealed, zero-sized SIMD scanner handle passed to [`WithTier::call`].
///
/// Every scanning operation mirrors the crate-root `skip_*`, `count_matches`,
/// `find_last`, and `contains_any` functions, executing with the tier proved
/// when [`Tier::dispatch`] entered the region and with no runtime tier
/// branching on each call.
///
/// # Which scans inline
///
/// An input too short for a vector load takes a scalar loop in the caller.
/// Beyond that, on x86 and x86_64:
///
/// - `skip_until` and `skip_while` over a `u8` or `[u8; N]` set of at most
///   eight needles, `skip_ascii`, and `skip_while_class` and `skip_until_class`
///   (`skip_tchar` and `skip_field_content` with them) keep a short loop in the
///   caller, and call a kernel only for a long input.
/// - `skip_until` and `skip_while` over a `&[u8]` set or more than eight
///   needles, the other built-in class scans (`skip_digits`, `skip_whitespace`
///   and the rest), `skip_until_pair`, `count_matches` and `find_last` call a
///   kernel. So do the two class methods at the SSE2 tier, for a class whose
///   single bytes plus twice its ranges come to more than 24.
/// - `ascii_str` stays in the caller for up to 64 bytes, and may call a kernel
///   for more.
/// - `class_mask`, `class_mask_32` and `positions` take blocks of a fixed size
///   and stay in the caller, apart from the masks at the SSE2 tier for a class
///   of many bytes.
///
/// The methods built on `skip_until` do as it does. On aarch64 and wasm32 every
/// kernel inlines, apart from the long-input loops of `skip_ascii`, of
/// `ascii_str` and of NEON's `skip_field_content`. With debug assertions on, none
/// is forced to, so that a debug build's stack frames stay small.
///
/// # Escaping the region
///
/// Every implementation is zero-sized, `Copy`, `Send`, `Sync`, and `'static`,
/// so a `Scanner` can leave [`Tier::dispatch`] in a closure or go to another
/// thread. Calling its methods there is sound. A kernel that needs more than
/// the features this build is compiled with carries its own
/// `#[target_feature]` attribute, and the CPU has the tier's features: the safe
/// [`Tier`] constructors made sure of that. For an `assume_*` tier it is what
/// the caller promised, for every later use of the scanner too.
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

  /// Returns the lowest index `i` with `i + 1 < input.len()` such that
  /// `input[i] == first && input[i + 1] == second`, or `None`. See
  /// [`crate::skip_until_pair`].
  fn skip_until_pair(self, input: &[u8], first: u8, second: u8) -> Option<usize>;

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

  /// `input` as text, if every byte of it is ASCII. See [`crate::ascii_str`].
  #[inline(always)]
  fn ascii_str(self, input: &[u8]) -> Option<&str> {
    // The tier is a constant here, so its tests fold away.
    crate::ascii_str_with(self.tier(), input)
  }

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

  /// Bit `i` of the answer is set when `block[i]` is in `C`'s class.
  ///
  /// Where matches stand close together, this and
  /// [`positions`](Self::positions) cost less than a search for each of them:
  /// every byte is read once, and no search waits for the one before it.
  ///
  /// # Examples
  ///
  /// ```
  /// use memspan::{Class, ClassSpec, Scanner, WithTier, dispatch};
  ///
  /// struct Separator;
  ///
  /// impl ClassSpec for Separator {
  ///   const CLASS: Class = match Class::new(b",;", &[]) {
  ///     Some(class) => class,
  ///     None => panic!("a range has lo > hi"),
  ///   };
  /// }
  ///
  /// /// The index of every separator in the text's whole blocks.
  /// struct Separators<'a>(&'a [u8]);
  ///
  /// impl WithTier for Separators<'_> {
  ///   type Output = Vec<u16>;
  ///
  ///   #[inline(always)]
  ///   fn call<S: Scanner>(self, scan: S) -> Vec<u16> {
  ///     let mut found = Vec::new();
  ///     let mut out = [0; 64];
  ///     let mut base = 0;
  ///     for block in self.0.as_chunks::<64>().0 {
  ///       let mask = scan.class_mask::<Separator>(block);
  ///       let count = scan.positions(mask, base, &mut out);
  ///       found.extend_from_slice(&out[..count]);
  ///       base += 64;
  ///     }
  ///     found
  ///   }
  /// }
  ///
  /// let row = b"id,name;city,country,continent;;population,area,density,capital,";
  /// let want = [2, 7, 12, 20, 30, 31, 42, 47, 55, 63];
  /// assert_eq!(dispatch(Separators(row)), want);
  /// ```
  fn class_mask<C: ClassSpec>(self, block: &[u8; 64]) -> u64;

  /// Classifies each chunk of `block` against three classes from a single load.
  ///
  /// `class_masks::<(A, B, C)>` returns the three [`class_mask`](Self::class_mask)
  /// results in tuple order. The classes may overlap.
  fn class_masks<T: ClassTriple>(self, block: &[u8; 64]) -> [u64; 3];

  /// [`class_mask`](Self::class_mask) for 32 bytes.
  fn class_mask_32<C: ClassSpec>(self, block: &[u8; 32]) -> u32;

  /// Returns the inclusive prefix XOR of `mask`, starting at the low bit.
  /// Bit `i` of the answer is set if bits `0..=i` contain an odd number of ones.
  ///
  /// A carry-less product with all ones gives these parities in its low half.
  /// Where neither the tier nor the build guarantees that instruction, each
  /// shift doubles the length of the prefix.
  #[inline(always)]
  fn prefix_xor(self, mut mask: u64) -> u64 {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
    mask ^= mask << 1;
    mask ^= mask << 2;
    mask ^= mask << 4;
    mask ^= mask << 8;
    mask ^= mask << 16;
    mask ^ (mask << 32)
  }

  /// Writes `base + i` for each set bit `i` of `mask`, lowest bit first, into the
  /// first slots of `out`, and returns how many: `mask.count_ones()`. The sums
  /// wrap around.
  ///
  /// Only that many slots of `out` hold positions. Any of the others may be
  /// overwritten too, and which ones differs from tier to tier: keep nothing of
  /// your own in `out`.
  fn positions(self, mask: u64, base: u16, out: &mut [u16; 64]) -> usize;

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

// ── Compact inline fast paths for x86 / x86_64 enter-once loops ─────────────
//
// Standalone kernels in `src/skip/{sse2,avx2,avx512}.rs` carry 4× unrolled
// loops, alignment setup, and multi-probe dispatch (~300–450 IR instructions),
// which exceeds LLVM's inline threshold for `#[inline]` `#[target_feature]`
// callees. Inside a multi-scan `WithTier::call` loop that forces out-of-line
// calls and caller-saved register spills on every header or delimiter scan.
//
// The compact helpers below keep the hot loop to a single 1× chunk loop up to
// `MAX_INLINE` bytes (or 2 loads for `16..31` / `32..63` ranges) and hand long
// runs or probe-override builds to `#[cold] #[inline]` wrappers around the full
// 4× kernels. That keeps every hot helper small enough for LLVM to inline into
// `enter_sse2` / `enter_avx2` / `enter_avx512`. Each carries its own
// `#[target_feature]`, so a `Scanner` that escapes its region stays sound.

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
fn load_chunk_16(bytes: &[u8; 16]) -> __m128i {
  // SAFETY: `bytes` is 16 readable bytes and this helper compiles only when
  // `target_feature = "sse2"` holds for the entire build.
  unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) }
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
fn sse2_movemask(m: __m128i) -> u32 {
  // SAFETY: this helper compiles only when `target_feature = "sse2"` holds for
  // the entire build.
  unsafe { _mm_movemask_epi8(m) as u32 }
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
fn sse2_range_mask(chunk: __m128i, lo: u8, hi: u8) -> __m128i {
  // SAFETY: this helper compiles only when `target_feature = "sse2"` holds for
  // the entire build.
  unsafe {
    let x = _mm_sub_epi8(chunk, _mm_set1_epi8(lo as i8));
    let limit = _mm_set1_epi8(hi.wrapping_sub(lo) as i8);
    _mm_cmpeq_epi8(x, _mm_min_epu8(x, limit))
  }
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
fn sse2_class_mask<C: ClassSpec>(chunk: __m128i) -> __m128i {
  let class = C::CLASS;
  // SAFETY: this helper compiles only when `target_feature = "sse2"` holds for
  // the entire build.
  unsafe {
    let mut acc = _mm_setzero_si128();
    for &byte in class.bytes() {
      acc = _mm_or_si128(acc, _mm_cmpeq_epi8(chunk, _mm_set1_epi8(byte as i8)));
    }
    for &(lo, hi) in class.ranges() {
      acc = _mm_or_si128(acc, sse2_range_mask(chunk, lo, hi));
    }
    acc
  }
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[cold]
#[inline]
#[target_feature(enable = "sse2")]
fn cold_sse2_skip_until<Nd: Needles>(input: &[u8], needles: Nd) -> Option<usize> {
  sse2::skip_until(input, needles)
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[cold]
#[inline]
#[target_feature(enable = "sse2")]
fn cold_sse2_skip_while<Nd: Needles>(input: &[u8], needles: Nd) -> usize {
  sse2::skip_while(input, needles)
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[cold]
#[inline]
#[target_feature(enable = "sse2")]
fn cold_sse2_skip_ascii(input: &[u8]) -> usize {
  sse2::skip_ascii(input)
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[cold]
#[inline]
#[target_feature(enable = "sse2")]
fn cold_sse2_skip_while_class<C: ClassSpec>(input: &[u8]) -> usize {
  sse2::skip_while_class::<C>(input)
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[cold]
#[inline]
#[target_feature(enable = "sse2")]
fn cold_sse2_skip_until_class<C: ClassSpec>(input: &[u8]) -> Option<usize> {
  sse2::skip_until_class::<C>(input)
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline]
#[target_feature(enable = "sse2")]
fn sse2_skip_until_inline<Nd: Needles>(input: &[u8], needles: Nd) -> Option<usize> {
  const MAX_INLINE: usize = 1024;
  let set = NeedleSet::of(&needles);
  if crate::skip::NEEDLE_PROBE_OVERRIDE.is_some()
    || !crate::needles::fixed_count(&needles)
    || set.bytes().len() > 8
  {
    return cold_sse2_skip_until(input, needles);
  }
  let len = input.len();
  let base_addr = input.as_ptr().addr();
  let (chunks, tail) = input.as_chunks::<16>();
  let fast_chunks = chunks.get(..(MAX_INLINE / 16)).unwrap_or(chunks);
  for b in fast_chunks {
    let bits = sse2_movemask(eq_any_mask_sse2(set, load_chunk_16(b)));
    if bits != 0 {
      return Some(b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize);
    }
  }
  if chunks.len() > MAX_INLINE / 16 {
    let Some(rest) = input.get(MAX_INLINE..) else {
      return cold_sse2_skip_until(input, needles);
    };
    return cold_sse2_skip_until(rest, needles).map(|pos| MAX_INLINE + pos);
  }
  if !tail.is_empty() {
    let Some(last) = input.last_chunk::<16>() else {
      return cold_sse2_skip_until(input, needles);
    };
    let bits = sse2_movemask(eq_any_mask_sse2(set, load_chunk_16(last)));
    if bits != 0 {
      return Some(len.wrapping_sub(16) + bits.trailing_zeros() as usize);
    }
  }
  None
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[target_feature(enable = "sse2")]
fn sse2_skip_until_16_31<Nd: Needles>(input: &[u8], needles: Nd) -> Option<usize> {
  if !crate::needles::fixed_count(&needles) {
    return cold_sse2_skip_until(input, crate::needles::ColdNeedles(needles));
  }
  let set = NeedleSet::of(&needles);
  if crate::skip::NEEDLE_PROBE_OVERRIDE.is_some() || set.bytes().len() > 8 {
    return cold_sse2_skip_until(input, needles);
  }
  let (Some(first), Some(last)) = (input.first_chunk::<16>(), input.last_chunk::<16>()) else {
    return cold_sse2_skip_until(input, needles);
  };
  let bits0 = sse2_movemask(eq_any_mask_sse2(set, load_chunk_16(first)));
  if bits0 != 0 {
    return Some(bits0.trailing_zeros() as usize);
  }
  let len = input.len();
  if len == 16 {
    return None;
  }
  let bits1 = sse2_movemask(eq_any_mask_sse2(set, load_chunk_16(last)));
  (bits1 != 0).then(|| len.wrapping_sub(16) + bits1.trailing_zeros() as usize)
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline]
#[target_feature(enable = "sse2")]
fn sse2_skip_while_inline<Nd: Needles>(input: &[u8], needles: Nd) -> usize {
  const MAX_INLINE: usize = 512;
  let set = NeedleSet::of(&needles);
  if crate::skip::NEEDLE_PROBE_OVERRIDE.is_some()
    || !crate::needles::fixed_count(&needles)
    || set.bytes().len() > 8
  {
    return cold_sse2_skip_while(input, needles);
  }
  let len = input.len();
  let base_addr = input.as_ptr().addr();
  let (chunks, tail) = input.as_chunks::<16>();
  let fast_chunks = chunks.get(..(MAX_INLINE / 16)).unwrap_or(chunks);
  for b in fast_chunks {
    let bits = sse2_movemask(eq_any_mask_sse2(set, load_chunk_16(b)));
    if bits != 0xFFFF {
      return b.as_ptr().addr().wrapping_sub(base_addr)
        + ((!bits) & 0xFFFF).trailing_zeros() as usize;
    }
  }
  if chunks.len() > MAX_INLINE / 16 {
    let Some(rest) = input.get(MAX_INLINE..) else {
      return cold_sse2_skip_while(input, needles);
    };
    return MAX_INLINE + cold_sse2_skip_while(rest, needles);
  }
  if !tail.is_empty() {
    let Some(last) = input.last_chunk::<16>() else {
      return cold_sse2_skip_while(input, needles);
    };
    let bits = sse2_movemask(eq_any_mask_sse2(set, load_chunk_16(last)));
    if bits != 0xFFFF {
      return len.wrapping_sub(16) + ((!bits) & 0xFFFF).trailing_zeros() as usize;
    }
  }
  len
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[target_feature(enable = "sse2")]
fn sse2_skip_while_16_31<Nd: Needles>(input: &[u8], needles: Nd) -> usize {
  if !crate::needles::fixed_count(&needles) {
    return cold_sse2_skip_while(input, crate::needles::ColdNeedles(needles));
  }
  let set = NeedleSet::of(&needles);
  if crate::skip::NEEDLE_PROBE_OVERRIDE.is_some() || set.bytes().len() > 8 {
    return cold_sse2_skip_while(input, needles);
  }
  let (Some(first), Some(last)) = (input.first_chunk::<16>(), input.last_chunk::<16>()) else {
    return cold_sse2_skip_while(input, needles);
  };
  let bits0 = sse2_movemask(eq_any_mask_sse2(set, load_chunk_16(first)));
  if bits0 != 0xFFFF {
    return ((!bits0) & 0xFFFF).trailing_zeros() as usize;
  }
  let len = input.len();
  if len == 16 {
    return 16;
  }
  let bits1 = sse2_movemask(eq_any_mask_sse2(set, load_chunk_16(last)));
  if bits1 != 0xFFFF {
    len.wrapping_sub(16) + ((!bits1) & 0xFFFF).trailing_zeros() as usize
  } else {
    len
  }
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline]
#[target_feature(enable = "sse2")]
fn sse2_skip_ascii_16_64(input: &[u8]) -> usize {
  if crate::skip::CLASS_PROBE_OVERRIDE != 0 {
    return cold_sse2_skip_ascii(input);
  }
  let len = input.len();
  if len <= 32 {
    let (Some(b0), Some(b1)) = (input.first_chunk::<16>(), input.last_chunk::<16>()) else {
      return cold_sse2_skip_ascii(input);
    };
    let v0 = load_chunk_16(b0);
    let v1 = load_chunk_16(b1);
    if sse2_movemask(_mm_or_si128(v0, v1)) == 0 {
      return len;
    }
    let k0 = sse2_movemask(v0);
    if k0 != 0 {
      return k0.trailing_zeros() as usize;
    }
    return len.wrapping_sub(16) + sse2_movemask(v1).trailing_zeros() as usize;
  }
  let (Some(front), Some(back)) = (input.first_chunk::<32>(), input.last_chunk::<32>()) else {
    return cold_sse2_skip_ascii(input);
  };
  let (Some(b0), Some(b1), Some(b2), Some(b3)) = (
    front.first_chunk::<16>(),
    front.last_chunk::<16>(),
    back.first_chunk::<16>(),
    back.last_chunk::<16>(),
  ) else {
    return cold_sse2_skip_ascii(input);
  };
  let v0 = load_chunk_16(b0);
  let v1 = load_chunk_16(b1);
  let v2 = load_chunk_16(b2);
  let v3 = load_chunk_16(b3);
  let any = sse2_movemask(_mm_or_si128(_mm_or_si128(v0, v1), _mm_or_si128(v2, v3)));
  if any == 0 {
    return len;
  }
  let k0 = sse2_movemask(v0);
  if k0 != 0 {
    return k0.trailing_zeros() as usize;
  }
  let k1 = sse2_movemask(v1);
  if k1 != 0 {
    return 16 + k1.trailing_zeros() as usize;
  }
  let k2 = sse2_movemask(v2);
  if k2 != 0 {
    return len.wrapping_sub(32) + k2.trailing_zeros() as usize;
  }
  len.wrapping_sub(16) + sse2_movemask(v3).trailing_zeros() as usize
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline]
#[target_feature(enable = "sse2")]
fn sse2_skip_ascii_inline(input: &[u8]) -> usize {
  const MAX_INLINE: usize = 512;
  if crate::skip::CLASS_PROBE_OVERRIDE != 0 {
    return cold_sse2_skip_ascii(input);
  }
  let len = input.len();
  if len <= 64 {
    return sse2_skip_ascii_16_64(input);
  }
  let base_addr = input.as_ptr().addr();
  let (chunks, tail) = input.as_chunks::<16>();
  let fast_chunks = chunks.get(..(MAX_INLINE / 16)).unwrap_or(chunks);
  for b in fast_chunks {
    let bits = sse2_movemask(load_chunk_16(b));
    if bits != 0 {
      return b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize;
    }
  }
  if chunks.len() > MAX_INLINE / 16 {
    let Some(rest) = input.get(MAX_INLINE..) else {
      return cold_sse2_skip_ascii(input);
    };
    return MAX_INLINE + cold_sse2_skip_ascii(rest);
  }
  if !tail.is_empty() {
    let Some(last) = input.last_chunk::<16>() else {
      return cold_sse2_skip_ascii(input);
    };
    let bits = sse2_movemask(load_chunk_16(last));
    if bits != 0 {
      return len.wrapping_sub(16) + bits.trailing_zeros() as usize;
    }
  }
  len
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline]
#[target_feature(enable = "sse2")]
fn sse2_skip_while_class_inline<C: ClassSpec>(input: &[u8]) -> usize {
  const MAX_INLINE: usize = 512;
  if crate::skip::CLASS_PROBE_OVERRIDE != 0 || C::COST > 24 {
    return cold_sse2_skip_while_class::<C>(input);
  }
  let len = input.len();
  let base_addr = input.as_ptr().addr();
  let (chunks, tail) = input.as_chunks::<16>();
  let fast_chunks = chunks.get(..(MAX_INLINE / 16)).unwrap_or(chunks);
  for b in fast_chunks {
    let bits = sse2_movemask(sse2_class_mask::<C>(load_chunk_16(b)));
    if bits != 0xFFFF {
      return b.as_ptr().addr().wrapping_sub(base_addr)
        + ((!bits) & 0xFFFF).trailing_zeros() as usize;
    }
  }
  if chunks.len() > MAX_INLINE / 16 {
    let Some(rest) = input.get(MAX_INLINE..) else {
      return cold_sse2_skip_while_class::<C>(input);
    };
    return MAX_INLINE + cold_sse2_skip_while_class::<C>(rest);
  }
  if !tail.is_empty() {
    let Some(last) = input.last_chunk::<16>() else {
      return cold_sse2_skip_while_class::<C>(input);
    };
    let bits = sse2_movemask(sse2_class_mask::<C>(load_chunk_16(last)));
    if bits != 0xFFFF {
      return len.wrapping_sub(16) + ((!bits) & 0xFFFF).trailing_zeros() as usize;
    }
  }
  len
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline]
#[target_feature(enable = "sse2")]
fn sse2_skip_until_class_inline<C: ClassSpec>(input: &[u8]) -> Option<usize> {
  const MAX_INLINE: usize = 512;
  if crate::skip::CLASS_PROBE_OVERRIDE != 0 || C::COST > 24 {
    return cold_sse2_skip_until_class::<C>(input);
  }
  let len = input.len();
  let base_addr = input.as_ptr().addr();
  let (chunks, tail) = input.as_chunks::<16>();
  let fast_chunks = chunks.get(..(MAX_INLINE / 16)).unwrap_or(chunks);
  for b in fast_chunks {
    let bits = sse2_movemask(sse2_class_mask::<C>(load_chunk_16(b)));
    if bits != 0 {
      return Some(b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize);
    }
  }
  if chunks.len() > MAX_INLINE / 16 {
    let Some(rest) = input.get(MAX_INLINE..) else {
      return cold_sse2_skip_until_class::<C>(input);
    };
    return cold_sse2_skip_until_class::<C>(rest).map(|pos| MAX_INLINE + pos);
  }
  if !tail.is_empty() {
    let Some(last) = input.last_chunk::<16>() else {
      return cold_sse2_skip_until_class::<C>(input);
    };
    let bits = sse2_movemask(sse2_class_mask::<C>(load_chunk_16(last)));
    if bits != 0 {
      return Some(len.wrapping_sub(16) + bits.trailing_zeros() as usize);
    }
  }
  None
}

// ── x86-64-v3 (AVX2 + 128-bit v3) compact inline fast paths ──────────────────

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[cold]
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn cold_avx2_skip_until<Nd: Needles>(input: &[u8], needles: Nd) -> Option<usize> {
  avx2::skip_until(input, needles)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[cold]
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn cold_avx2_skip_while<Nd: Needles>(input: &[u8], needles: Nd) -> usize {
  avx2::skip_while(input, needles)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[cold]
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn cold_avx2_skip_ascii(input: &[u8]) -> usize {
  avx2::skip_ascii(input)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[cold]
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn cold_avx2_skip_while_class<C: ClassSpec>(input: &[u8]) -> usize {
  avx2::skip_while_class::<C>(input)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[cold]
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn cold_avx2_skip_until_class<C: ClassSpec>(input: &[u8]) -> Option<usize> {
  avx2::skip_until_class::<C>(input)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[cold]
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn cold_v3_skip_while_class<C: ClassSpec>(input: &[u8]) -> usize {
  sse2::skip_while_class_v3::<C>(input)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[cold]
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn cold_v3_skip_until_class<C: ClassSpec>(input: &[u8]) -> Option<usize> {
  sse2::skip_until_class_v3::<C>(input)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn avx2_skip_until_inline<Nd: Needles>(input: &[u8], needles: Nd) -> Option<usize> {
  const MAX_INLINE: usize = 1024;
  let set = NeedleSet::of(&needles);
  if crate::skip::NEEDLE_PROBE_OVERRIDE.is_some()
    || !crate::needles::fixed_count(&needles)
    || set.bytes().len() > 8
  {
    return cold_avx2_skip_until(input, needles);
  }
  let avx2 = Avx2::new();
  let len = input.len();
  let base_addr = input.as_ptr().addr();
  let (chunks, tail) = input.as_chunks::<32>();
  let fast_chunks = chunks.get(..(MAX_INLINE / 32)).unwrap_or(chunks);
  for b in fast_chunks {
    let bits = avx2::movemask(eq_any_mask_avx2(avx2, set, avx2::load_chunk(b)));
    if bits != 0 {
      return Some(b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize);
    }
  }
  if chunks.len() > MAX_INLINE / 32 {
    let Some(rest) = input.get(MAX_INLINE..) else {
      return cold_avx2_skip_until(input, needles);
    };
    return cold_avx2_skip_until(rest, needles).map(|pos| MAX_INLINE + pos);
  }
  if !tail.is_empty() {
    let Some(last) = input.last_chunk::<32>() else {
      return cold_avx2_skip_until(input, needles);
    };
    let bits = avx2::movemask(eq_any_mask_avx2(avx2, set, avx2::load_chunk(last)));
    if bits != 0 {
      return Some(len.wrapping_sub(32) + bits.trailing_zeros() as usize);
    }
  }
  None
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn avx2_skip_until_32_63<Nd: Needles>(input: &[u8], needles: Nd) -> Option<usize> {
  let set = NeedleSet::of(&needles);
  if crate::skip::NEEDLE_PROBE_OVERRIDE.is_some()
    || !crate::needles::fixed_count(&needles)
    || set.bytes().len() > 8
  {
    return cold_avx2_skip_until(input, needles);
  }
  let avx2 = Avx2::new();
  let (Some(first), Some(last)) = (input.first_chunk::<32>(), input.last_chunk::<32>()) else {
    return cold_avx2_skip_until(input, needles);
  };
  let bits0 = avx2::movemask(eq_any_mask_avx2(avx2, set, avx2::load_chunk(first)));
  if bits0 != 0 {
    return Some(bits0.trailing_zeros() as usize);
  }
  let len = input.len();
  if len == 32 {
    return None;
  }
  let bits1 = avx2::movemask(eq_any_mask_avx2(avx2, set, avx2::load_chunk(last)));
  (bits1 != 0).then(|| len.wrapping_sub(32) + bits1.trailing_zeros() as usize)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn avx2_skip_while_inline<Nd: Needles>(input: &[u8], needles: Nd) -> usize {
  const MAX_INLINE: usize = 512;
  let set = NeedleSet::of(&needles);
  if crate::skip::NEEDLE_PROBE_OVERRIDE.is_some()
    || !crate::needles::fixed_count(&needles)
    || set.bytes().len() > 8
  {
    return cold_avx2_skip_while(input, needles);
  }
  let avx2 = Avx2::new();
  let len = input.len();
  let base_addr = input.as_ptr().addr();
  let (chunks, tail) = input.as_chunks::<32>();
  let fast_chunks = chunks.get(..(MAX_INLINE / 32)).unwrap_or(chunks);
  for b in fast_chunks {
    let bits = avx2::movemask(eq_any_mask_avx2(avx2, set, avx2::load_chunk(b)));
    if bits != !0u32 {
      return b.as_ptr().addr().wrapping_sub(base_addr) + (!bits).trailing_zeros() as usize;
    }
  }
  if chunks.len() > MAX_INLINE / 32 {
    let Some(rest) = input.get(MAX_INLINE..) else {
      return cold_avx2_skip_while(input, needles);
    };
    return MAX_INLINE + cold_avx2_skip_while(rest, needles);
  }
  if !tail.is_empty() {
    let Some(last) = input.last_chunk::<32>() else {
      return cold_avx2_skip_while(input, needles);
    };
    let bits = avx2::movemask(eq_any_mask_avx2(avx2, set, avx2::load_chunk(last)));
    if bits != !0u32 {
      return len.wrapping_sub(32) + (!bits).trailing_zeros() as usize;
    }
  }
  len
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn avx2_skip_while_32_63<Nd: Needles>(input: &[u8], needles: Nd) -> usize {
  let set = NeedleSet::of(&needles);
  if crate::skip::NEEDLE_PROBE_OVERRIDE.is_some()
    || !crate::needles::fixed_count(&needles)
    || set.bytes().len() > 8
  {
    return cold_avx2_skip_while(input, needles);
  }
  let avx2 = Avx2::new();
  let (Some(first), Some(last)) = (input.first_chunk::<32>(), input.last_chunk::<32>()) else {
    return cold_avx2_skip_while(input, needles);
  };
  let bits0 = avx2::movemask(eq_any_mask_avx2(avx2, set, avx2::load_chunk(first)));
  if bits0 != !0u32 {
    return (!bits0).trailing_zeros() as usize;
  }
  let len = input.len();
  if len == 32 {
    return 32;
  }
  let bits1 = avx2::movemask(eq_any_mask_avx2(avx2, set, avx2::load_chunk(last)));
  if bits1 != !0u32 {
    len.wrapping_sub(32) + (!bits1).trailing_zeros() as usize
  } else {
    len
  }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn avx2_skip_ascii_inline(input: &[u8]) -> usize {
  const MAX_INLINE: usize = 512;
  if crate::skip::CLASS_PROBE_OVERRIDE != 0 {
    return cold_avx2_skip_ascii(input);
  }
  let len = input.len();
  let base_addr = input.as_ptr().addr();
  let (chunks, tail) = input.as_chunks::<32>();
  let fast_chunks = chunks.get(..(MAX_INLINE / 32)).unwrap_or(chunks);
  for b in fast_chunks {
    let bits = avx2::movemask(avx2::load_chunk(b));
    if bits != 0 {
      return b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize;
    }
  }
  if chunks.len() > MAX_INLINE / 32 {
    let Some(rest) = input.get(MAX_INLINE..) else {
      return cold_avx2_skip_ascii(input);
    };
    return MAX_INLINE + cold_avx2_skip_ascii(rest);
  }
  if !tail.is_empty() {
    let Some(last) = input.last_chunk::<32>() else {
      return cold_avx2_skip_ascii(input);
    };
    let bits = avx2::movemask(avx2::load_chunk(last));
    if bits != 0 {
      return len.wrapping_sub(32) + bits.trailing_zeros() as usize;
    }
  }
  len
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn v3_skip_while_class_16_31<C: ClassSpec>(input: &[u8]) -> usize {
  if crate::skip::TABLE_MIN_OVERRIDE.is_some()
    || crate::skip::TABLE_PROBE_OVERRIDE.is_some()
    || crate::skip::CLASS_PROBE_OVERRIDE != 0
  {
    return cold_v3_skip_while_class::<C>(input);
  }
  let (Some(first), Some(last)) = (input.first_chunk::<16>(), input.last_chunk::<16>()) else {
    return cold_v3_skip_while_class::<C>(input);
  };
  let len = input.len();
  if C::TABLE.use_table(C::COST, 5, 7) {
    let bits0 = _mm_movemask_epi8(sse2::table_non_match_mask_v3::<C>(load_chunk_16(first))) as u32;
    if bits0 != 0 {
      return bits0.trailing_zeros() as usize;
    }
    if len == 16 {
      return 16;
    }
    let bits1 = _mm_movemask_epi8(sse2::table_non_match_mask_v3::<C>(load_chunk_16(last))) as u32;
    if bits1 != 0 {
      len.wrapping_sub(16) + bits1.trailing_zeros() as usize
    } else {
      len
    }
  } else {
    let bits0 = _mm_movemask_epi8(sse2_class_mask::<C>(load_chunk_16(first))) as u32;
    if bits0 != 0xFFFF {
      return ((!bits0) & 0xFFFF).trailing_zeros() as usize;
    }
    if len == 16 {
      return 16;
    }
    let bits1 = _mm_movemask_epi8(sse2_class_mask::<C>(load_chunk_16(last))) as u32;
    if bits1 != 0xFFFF {
      len.wrapping_sub(16) + ((!bits1) & 0xFFFF).trailing_zeros() as usize
    } else {
      len
    }
  }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn v3_skip_until_class_16_31<C: ClassSpec>(input: &[u8]) -> Option<usize> {
  if crate::skip::TABLE_MIN_OVERRIDE.is_some()
    || crate::skip::TABLE_PROBE_OVERRIDE.is_some()
    || crate::skip::CLASS_PROBE_OVERRIDE != 0
  {
    return cold_v3_skip_until_class::<C>(input);
  }
  let (Some(first), Some(last)) = (input.first_chunk::<16>(), input.last_chunk::<16>()) else {
    return cold_v3_skip_until_class::<C>(input);
  };
  let len = input.len();
  if C::TABLE.use_table(C::COST, 5, 7) {
    let bits0 = _mm_movemask_epi8(sse2::table_non_match_mask_v3::<C>(load_chunk_16(first))) as u32;
    if bits0 != 0xFFFF {
      return Some(((!bits0) & 0xFFFF).trailing_zeros() as usize);
    }
    if len == 16 {
      return None;
    }
    let bits1 = _mm_movemask_epi8(sse2::table_non_match_mask_v3::<C>(load_chunk_16(last))) as u32;
    (bits1 != 0xFFFF).then(|| len.wrapping_sub(16) + ((!bits1) & 0xFFFF).trailing_zeros() as usize)
  } else {
    let bits0 = _mm_movemask_epi8(sse2_class_mask::<C>(load_chunk_16(first))) as u32;
    if bits0 != 0 {
      return Some(bits0.trailing_zeros() as usize);
    }
    if len == 16 {
      return None;
    }
    let bits1 = _mm_movemask_epi8(sse2_class_mask::<C>(load_chunk_16(last))) as u32;
    (bits1 != 0).then(|| len.wrapping_sub(16) + bits1.trailing_zeros() as usize)
  }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn avx2_skip_while_class_32_63<C: ClassSpec>(input: &[u8]) -> usize {
  if crate::skip::TABLE_MIN_OVERRIDE.is_some()
    || crate::skip::TABLE_PROBE_OVERRIDE.is_some()
    || crate::skip::CLASS_PROBE_OVERRIDE != 0
  {
    return cold_avx2_skip_while_class::<C>(input);
  }
  let (Some(first), Some(last)) = (input.first_chunk::<32>(), input.last_chunk::<32>()) else {
    return cold_avx2_skip_while_class::<C>(input);
  };
  let len = input.len();
  if C::TABLE.use_table(C::COST, 5, 7) {
    let bits0 = avx2::movemask(avx2::table_non_match_mask::<C>(avx2::load_chunk(first)));
    if bits0 != 0 {
      return bits0.trailing_zeros() as usize;
    }
    if len == 32 {
      return 32;
    }
    let bits1 = avx2::movemask(avx2::table_non_match_mask::<C>(avx2::load_chunk(last)));
    if bits1 != 0 {
      len.wrapping_sub(32) + bits1.trailing_zeros() as usize
    } else {
      len
    }
  } else {
    let bits0 = avx2::movemask(avx2::class_mask::<C>(avx2::load_chunk(first)));
    if bits0 != !0u32 {
      return (!bits0).trailing_zeros() as usize;
    }
    if len == 32 {
      return 32;
    }
    let bits1 = avx2::movemask(avx2::class_mask::<C>(avx2::load_chunk(last)));
    if bits1 != !0u32 {
      len.wrapping_sub(32) + (!bits1).trailing_zeros() as usize
    } else {
      len
    }
  }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn avx2_skip_until_class_32_63<C: ClassSpec>(input: &[u8]) -> Option<usize> {
  if crate::skip::TABLE_MIN_OVERRIDE.is_some()
    || crate::skip::TABLE_PROBE_OVERRIDE.is_some()
    || crate::skip::CLASS_PROBE_OVERRIDE != 0
  {
    return cold_avx2_skip_until_class::<C>(input);
  }
  let (Some(first), Some(last)) = (input.first_chunk::<32>(), input.last_chunk::<32>()) else {
    return cold_avx2_skip_until_class::<C>(input);
  };
  let len = input.len();
  if C::TABLE.use_table(C::COST, 5, 7) {
    let bits0 = avx2::movemask(avx2::table_non_match_mask::<C>(avx2::load_chunk(first)));
    if bits0 != !0u32 {
      return Some((!bits0).trailing_zeros() as usize);
    }
    if len == 32 {
      return None;
    }
    let bits1 = avx2::movemask(avx2::table_non_match_mask::<C>(avx2::load_chunk(last)));
    (bits1 != !0u32).then(|| len.wrapping_sub(32) + (!bits1).trailing_zeros() as usize)
  } else {
    let bits0 = avx2::movemask(avx2::class_mask::<C>(avx2::load_chunk(first)));
    if bits0 != 0 {
      return Some(bits0.trailing_zeros() as usize);
    }
    if len == 32 {
      return None;
    }
    let bits1 = avx2::movemask(avx2::class_mask::<C>(avx2::load_chunk(last)));
    (bits1 != 0).then(|| len.wrapping_sub(32) + bits1.trailing_zeros() as usize)
  }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn avx2_skip_while_class_inline<C: ClassSpec>(input: &[u8]) -> usize {
  const MAX_INLINE: usize = 512;
  if crate::skip::TABLE_MIN_OVERRIDE.is_some()
    || crate::skip::TABLE_PROBE_OVERRIDE.is_some()
    || crate::skip::CLASS_PROBE_OVERRIDE != 0
  {
    return cold_avx2_skip_while_class::<C>(input);
  }
  let len = input.len();
  let base_addr = input.as_ptr().addr();
  let (chunks, tail) = input.as_chunks::<32>();
  let fast_chunks = chunks.get(..(MAX_INLINE / 32)).unwrap_or(chunks);
  if C::TABLE.use_table(C::COST, 5, 7) {
    for b in fast_chunks {
      let bits = avx2::movemask(avx2::table_non_match_mask::<C>(avx2::load_chunk(b)));
      if bits != 0 {
        return b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize;
      }
    }
    if chunks.len() > MAX_INLINE / 32 {
      let Some(rest) = input.get(MAX_INLINE..) else {
        return cold_avx2_skip_while_class::<C>(input);
      };
      return MAX_INLINE + cold_avx2_skip_while_class::<C>(rest);
    }
    if !tail.is_empty() {
      let Some(last) = input.last_chunk::<32>() else {
        return cold_avx2_skip_while_class::<C>(input);
      };
      let bits = avx2::movemask(avx2::table_non_match_mask::<C>(avx2::load_chunk(last)));
      if bits != 0 {
        return len.wrapping_sub(32) + bits.trailing_zeros() as usize;
      }
    }
  } else {
    for b in fast_chunks {
      let bits = avx2::movemask(avx2::class_mask::<C>(avx2::load_chunk(b)));
      if bits != !0u32 {
        return b.as_ptr().addr().wrapping_sub(base_addr) + (!bits).trailing_zeros() as usize;
      }
    }
    if chunks.len() > MAX_INLINE / 32 {
      let Some(rest) = input.get(MAX_INLINE..) else {
        return cold_avx2_skip_while_class::<C>(input);
      };
      return MAX_INLINE + cold_avx2_skip_while_class::<C>(rest);
    }
    if !tail.is_empty() {
      let Some(last) = input.last_chunk::<32>() else {
        return cold_avx2_skip_while_class::<C>(input);
      };
      let bits = avx2::movemask(avx2::class_mask::<C>(avx2::load_chunk(last)));
      if bits != !0u32 {
        return len.wrapping_sub(32) + (!bits).trailing_zeros() as usize;
      }
    }
  }
  len
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")]
fn avx2_skip_until_class_inline<C: ClassSpec>(input: &[u8]) -> Option<usize> {
  const MAX_INLINE: usize = 512;
  if crate::skip::TABLE_MIN_OVERRIDE.is_some()
    || crate::skip::TABLE_PROBE_OVERRIDE.is_some()
    || crate::skip::CLASS_PROBE_OVERRIDE != 0
  {
    return cold_avx2_skip_until_class::<C>(input);
  }
  let len = input.len();
  let base_addr = input.as_ptr().addr();
  let (chunks, tail) = input.as_chunks::<32>();
  let fast_chunks = chunks.get(..(MAX_INLINE / 32)).unwrap_or(chunks);
  if C::TABLE.use_table(C::COST, 5, 7) {
    for b in fast_chunks {
      let bits = avx2::movemask(avx2::table_non_match_mask::<C>(avx2::load_chunk(b)));
      if bits != !0u32 {
        return Some(b.as_ptr().addr().wrapping_sub(base_addr) + (!bits).trailing_zeros() as usize);
      }
    }
    if chunks.len() > MAX_INLINE / 32 {
      let Some(rest) = input.get(MAX_INLINE..) else {
        return cold_avx2_skip_until_class::<C>(input);
      };
      return cold_avx2_skip_until_class::<C>(rest).map(|pos| MAX_INLINE + pos);
    }
    if !tail.is_empty() {
      let Some(last) = input.last_chunk::<32>() else {
        return cold_avx2_skip_until_class::<C>(input);
      };
      let bits = avx2::movemask(avx2::table_non_match_mask::<C>(avx2::load_chunk(last)));
      if bits != !0u32 {
        return Some(len.wrapping_sub(32) + (!bits).trailing_zeros() as usize);
      }
    }
  } else {
    for b in fast_chunks {
      let bits = avx2::movemask(avx2::class_mask::<C>(avx2::load_chunk(b)));
      if bits != 0 {
        return Some(b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize);
      }
    }
    if chunks.len() > MAX_INLINE / 32 {
      let Some(rest) = input.get(MAX_INLINE..) else {
        return cold_avx2_skip_until_class::<C>(input);
      };
      return cold_avx2_skip_until_class::<C>(rest).map(|pos| MAX_INLINE + pos);
    }
    if !tail.is_empty() {
      let Some(last) = input.last_chunk::<32>() else {
        return cold_avx2_skip_until_class::<C>(input);
      };
      let bits = avx2::movemask(avx2::class_mask::<C>(avx2::load_chunk(last)));
      if bits != 0 {
        return Some(len.wrapping_sub(32) + bits.trailing_zeros() as usize);
      }
    }
  }
  None
}

// ── Ice Lake (AVX-512) compact inline fast paths ─────────────────────────────

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[cold]
#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
fn cold_avx512_skip_until<Nd: Needles>(input: &[u8], needles: Nd) -> Option<usize> {
  avx512::skip_until(input, needles)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[cold]
#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
fn cold_avx512_skip_while<Nd: Needles>(input: &[u8], needles: Nd) -> usize {
  avx512::skip_while(input, needles)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[cold]
#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
fn cold_avx512_skip_ascii(input: &[u8]) -> usize {
  avx512::skip_ascii(input)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[cold]
#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
fn cold_avx512_skip_while_class<C: ClassSpec>(input: &[u8]) -> usize {
  avx512::skip_while_class::<C>(input)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[cold]
#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
fn cold_avx512_skip_until_class<C: ClassSpec>(input: &[u8]) -> Option<usize> {
  avx512::skip_until_class::<C>(input)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
fn avx512_skip_until_inline<Nd: Needles>(input: &[u8], needles: Nd) -> Option<usize> {
  const MAX_INLINE: usize = 1024;
  let set = NeedleSet::of(&needles);
  if crate::skip::NEEDLE_PROBE_OVERRIDE.is_some()
    || !crate::needles::fixed_count(&needles)
    || set.bytes().len() > 8
  {
    return cold_avx512_skip_until(input, needles);
  }
  let avx512 = Avx512::new();
  let len = input.len();
  let base_addr = input.as_ptr().addr();
  let (chunks, tail) = input.as_chunks::<64>();
  let fast_chunks = chunks.get(..(MAX_INLINE / 64)).unwrap_or(chunks);
  for b in fast_chunks {
    let bits = eq_any_mask_avx512(avx512, set, avx512::load_chunk(b));
    if bits != 0 {
      return Some(b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize);
    }
  }
  if chunks.len() > MAX_INLINE / 64 {
    let Some(rest) = input.get(MAX_INLINE..) else {
      return cold_avx512_skip_until(input, needles);
    };
    return cold_avx512_skip_until(rest, needles).map(|pos| MAX_INLINE + pos);
  }
  if !tail.is_empty() {
    let Some(last) = input.last_chunk::<64>() else {
      return cold_avx512_skip_until(input, needles);
    };
    let bits = eq_any_mask_avx512(avx512, set, avx512::load_chunk(last));
    if bits != 0 {
      return Some(len.wrapping_sub(64) + bits.trailing_zeros() as usize);
    }
  }
  None
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
fn avx512_skip_while_inline<Nd: Needles>(input: &[u8], needles: Nd) -> usize {
  const MAX_INLINE: usize = 1024;
  let set = NeedleSet::of(&needles);
  if crate::skip::NEEDLE_PROBE_OVERRIDE.is_some()
    || !crate::needles::fixed_count(&needles)
    || set.bytes().len() > 8
  {
    return cold_avx512_skip_while(input, needles);
  }
  let avx512 = Avx512::new();
  let len = input.len();
  let base_addr = input.as_ptr().addr();
  let (chunks, tail) = input.as_chunks::<64>();
  let fast_chunks = chunks.get(..(MAX_INLINE / 64)).unwrap_or(chunks);
  for b in fast_chunks {
    let bits = eq_any_mask_avx512(avx512, set, avx512::load_chunk(b));
    if bits != !0u64 {
      return b.as_ptr().addr().wrapping_sub(base_addr) + (!bits).trailing_zeros() as usize;
    }
  }
  if chunks.len() > MAX_INLINE / 64 {
    let Some(rest) = input.get(MAX_INLINE..) else {
      return cold_avx512_skip_while(input, needles);
    };
    return MAX_INLINE + cold_avx512_skip_while(rest, needles);
  }
  if !tail.is_empty() {
    let Some(last) = input.last_chunk::<64>() else {
      return cold_avx512_skip_while(input, needles);
    };
    let bits = eq_any_mask_avx512(avx512, set, avx512::load_chunk(last));
    if bits != !0u64 {
      return len.wrapping_sub(64) + (!bits).trailing_zeros() as usize;
    }
  }
  len
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
fn avx512_skip_ascii_inline(input: &[u8]) -> usize {
  const MAX_INLINE: usize = 1024;
  if crate::skip::CLASS_PROBE_OVERRIDE != 0 {
    return cold_avx512_skip_ascii(input);
  }
  let len = input.len();
  let base_addr = input.as_ptr().addr();
  let (chunks, tail) = input.as_chunks::<64>();
  let fast_chunks = chunks.get(..(MAX_INLINE / 64)).unwrap_or(chunks);
  for b in fast_chunks {
    let bits = _mm512_movepi8_mask(avx512::load_chunk(b));
    if bits != 0 {
      return b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize;
    }
  }
  if chunks.len() > MAX_INLINE / 64 {
    let Some(rest) = input.get(MAX_INLINE..) else {
      return cold_avx512_skip_ascii(input);
    };
    return MAX_INLINE + cold_avx512_skip_ascii(rest);
  }
  if !tail.is_empty() {
    let Some(last) = input.last_chunk::<64>() else {
      return cold_avx512_skip_ascii(input);
    };
    let bits = _mm512_movepi8_mask(avx512::load_chunk(last));
    if bits != 0 {
      return len.wrapping_sub(64) + bits.trailing_zeros() as usize;
    }
  }
  len
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
fn avx512_skip_while_class_inline<C: ClassSpec>(input: &[u8]) -> usize {
  const MAX_INLINE: usize = 1024;
  if crate::skip::TABLE_MIN_OVERRIDE.is_some()
    || crate::skip::TABLE_PROBE_OVERRIDE.is_some()
    || crate::skip::CLASS_PROBE_OVERRIDE != 0
  {
    return cold_avx512_skip_while_class::<C>(input);
  }
  let len = input.len();
  let base_addr = input.as_ptr().addr();
  let (chunks, tail) = input.as_chunks::<64>();
  let fast_chunks = chunks.get(..(MAX_INLINE / 64)).unwrap_or(chunks);
  for b in fast_chunks {
    let bits = if C::TABLE.use_table(C::COST, 5, 7) {
      avx512::table_match_mask::<C>(avx512::load_chunk(b))
    } else {
      avx512::class_mask::<C>(avx512::load_chunk(b))
    };
    if bits != !0u64 {
      return b.as_ptr().addr().wrapping_sub(base_addr) + (!bits).trailing_zeros() as usize;
    }
  }
  if chunks.len() > MAX_INLINE / 64 {
    let Some(rest) = input.get(MAX_INLINE..) else {
      return cold_avx512_skip_while_class::<C>(input);
    };
    return MAX_INLINE + cold_avx512_skip_while_class::<C>(rest);
  }
  if !tail.is_empty() {
    let Some(last) = input.last_chunk::<64>() else {
      return cold_avx512_skip_while_class::<C>(input);
    };
    let bits = if C::TABLE.use_table(C::COST, 5, 7) {
      avx512::table_match_mask::<C>(avx512::load_chunk(last))
    } else {
      avx512::class_mask::<C>(avx512::load_chunk(last))
    };
    if bits != !0u64 {
      return len.wrapping_sub(64) + (!bits).trailing_zeros() as usize;
    }
  }
  len
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[target_feature(
  enable = "avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512ifma,avx512vnni,avx512bitalg,avx512vpopcntdq,gfni,vaes,vpclmulqdq,bmi1,bmi2,cmpxchg16b,lzcnt,movbe,popcnt,xsave,fxsr"
)]
fn avx512_skip_until_class_inline<C: ClassSpec>(input: &[u8]) -> Option<usize> {
  const MAX_INLINE: usize = 1024;
  if crate::skip::TABLE_MIN_OVERRIDE.is_some()
    || crate::skip::TABLE_PROBE_OVERRIDE.is_some()
    || crate::skip::CLASS_PROBE_OVERRIDE != 0
  {
    return cold_avx512_skip_until_class::<C>(input);
  }
  let len = input.len();
  let base_addr = input.as_ptr().addr();
  let (chunks, tail) = input.as_chunks::<64>();
  let fast_chunks = chunks.get(..(MAX_INLINE / 64)).unwrap_or(chunks);
  for b in fast_chunks {
    let bits = if C::TABLE.use_table(C::COST, 5, 7) {
      avx512::table_match_mask::<C>(avx512::load_chunk(b))
    } else {
      avx512::class_mask::<C>(avx512::load_chunk(b))
    };
    if bits != 0 {
      return Some(b.as_ptr().addr().wrapping_sub(base_addr) + bits.trailing_zeros() as usize);
    }
  }
  if chunks.len() > MAX_INLINE / 64 {
    let Some(rest) = input.get(MAX_INLINE..) else {
      return cold_avx512_skip_until_class::<C>(input);
    };
    return cold_avx512_skip_until_class::<C>(rest).map(|pos| MAX_INLINE + pos);
  }
  if !tail.is_empty() {
    let Some(last) = input.last_chunk::<64>() else {
      return cold_avx512_skip_until_class::<C>(input);
    };
    let bits = if C::TABLE.use_table(C::COST, 5, 7) {
      avx512::table_match_mask::<C>(avx512::load_chunk(last))
    } else {
      avx512::class_mask::<C>(avx512::load_chunk(last))
    };
    if bits != 0 {
      return Some(len.wrapping_sub(64) + bits.trailing_zeros() as usize);
    }
  }
  None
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
    Tier::scalar()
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
  fn skip_until_pair(self, input: &[u8], first: u8, second: u8) -> Option<usize> {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
    crate::skip::scalar_skip_until_pair(input, first, second)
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
  fn class_mask<C: ClassSpec>(self, block: &[u8; 64]) -> u64 {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
    mask::class_mask_scalar::<C, 64>(block)
  }

  #[inline(always)]
  fn class_masks<T: ClassTriple>(self, block: &[u8; 64]) -> [u64; 3] {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
    mask::class_masks_scalar::<T>(block)
  }

  #[inline(always)]
  fn class_mask_32<C: ClassSpec>(self, block: &[u8; 32]) -> u32 {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
    mask::class_mask_scalar::<C, 32>(block) as u32
  }

  #[inline(always)]
  fn positions(self, mask: u64, base: u16, out: &mut [u16; 64]) -> usize {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
    mask::positions(mask, base, out)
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
    // SAFETY: `self` is the proof. Its constructor carries this tier's
    // `#[target_feature]` set, so only code already running with it can make one.
    unsafe { Tier::from_kind(Kind::Sse2) }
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
    // SAFETY: `Sse2Scanner` proves SSE2 (`target_feature = "sse2"` holds for
    // the entire build) and the callee carries `#[target_feature(enable = "sse2")]`.
    unsafe { sse2_skip_until_inline(input, needles) }
  }

  #[inline(always)]
  fn skip_until_pair(self, input: &[u8], first: u8, second: u8) -> Option<usize> {
    if input.len() < 17 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::scalar_skip_until_pair(input, first, second);
    }
    if cfg!(memspan_disable_sse2) {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::cold_run(|| crate::skip::scalar_skip_until_pair(input, first, second));
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
    // SAFETY: `Sse2Scanner` is only constructed inside `enter_sse2` after
    // `Tier::dispatch` proves `Kind::Sse2` (and `target_feature = "sse2"`
    // holds for the whole build); the callee carries `#[target_feature]`.
    unsafe { sse2::skip_until_pair(input, first, second) }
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
    // SAFETY: `Sse2Scanner` proves SSE2 (`target_feature = "sse2"` holds for
    // the entire build) and the callee carries `#[target_feature(enable = "sse2")]`.
    unsafe { sse2_skip_while_inline(input, needles) }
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
    // SAFETY: `Sse2Scanner` proves SSE2 (`target_feature = "sse2"` holds for
    // the entire build) and the callee carries `#[target_feature(enable = "sse2")]`.
    unsafe { sse2_skip_ascii_inline(input) }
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
    // SAFETY: `Sse2Scanner` proves SSE2 (`target_feature = "sse2"` holds for
    // the entire build) and the callee carries `#[target_feature(enable = "sse2")]`.
    unsafe { sse2_skip_while_class_inline::<C>(input) }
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
    // SAFETY: `Sse2Scanner` proves SSE2 (`target_feature = "sse2"` holds for
    // the entire build) and the callee carries `#[target_feature(enable = "sse2")]`.
    unsafe { sse2_skip_until_class_inline::<C>(input) }
  }

  #[inline(always)]
  fn class_mask<C: ClassSpec>(self, block: &[u8; 64]) -> u64 {
    if cfg!(memspan_disable_sse2) {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return mask::class_mask_scalar::<C, 64>(block);
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
    // SAFETY: `Sse2Scanner` proves SSE2 (`target_feature = "sse2"` holds for
    // the entire build) and the callee carries `#[target_feature(enable = "sse2")]`.
    unsafe { mask::sse2::class_mask::<C>(block) }
  }

  #[inline(always)]
  fn class_masks<T: ClassTriple>(self, block: &[u8; 64]) -> [u64; 3] {
    if cfg!(memspan_disable_sse2) {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return mask::class_masks_scalar::<T>(block);
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
    // SAFETY: SSE2 is enabled for the entire build and is the only feature
    // the callee enables.
    unsafe { mask::sse2::class_masks::<T>(block) }
  }

  #[inline(always)]
  fn class_mask_32<C: ClassSpec>(self, block: &[u8; 32]) -> u32 {
    if cfg!(memspan_disable_sse2) {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return mask::class_mask_scalar::<C, 32>(block) as u32;
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
    // SAFETY: `Sse2Scanner` proves SSE2 (`target_feature = "sse2"` holds for
    // the entire build) and the callee carries `#[target_feature(enable = "sse2")]`.
    unsafe { mask::sse2::class_mask_32::<C>(block) }
  }

  #[cfg(all(
    target_arch = "x86_64",
    target_feature = "pclmulqdq",
    not(memspan_disable_sse2)
  ))]
  #[inline(always)]
  fn prefix_xor(self, mask: u64) -> u64 {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
    mask::prefix_xor_baseline(mask)
  }

  #[inline(always)]
  fn positions(self, mask: u64, base: u16, out: &mut [u16; 64]) -> usize {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
    mask::positions(mask, base, out)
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
    // SAFETY: `self` is the proof. Its constructor carries this tier's
    // `#[target_feature]` set, so only code already running with it can make one.
    unsafe { Tier::from_kind(Kind::Avx2) }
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
      return unsafe { avx2_skip_until_inline(input, needles) };
    }
    if cfg!(memspan_disable_sse2) {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::cold_run(|| crate::skip::scalar_skip_until(input, needles));
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
    // SAFETY: `Avx2Scanner` proves the x86-64-v3 set, which includes SSE2,
    // and the callee carries `#[target_feature(enable = "sse2")]`.
    unsafe { sse2_skip_until_16_31(input, needles) }
  }

  #[inline(always)]
  fn skip_until_pair(self, input: &[u8], first: u8, second: u8) -> Option<usize> {
    if input.len() < 17 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::scalar_skip_until_pair(input, first, second);
    }
    if input.len() >= 33 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
      // SAFETY: `Avx2Scanner` is only constructed inside `enter_avx2` after
      // `Tier::dispatch` proves the x86-64-v3 set (`Tier`'s invariant); those
      // features hold for the process lifetime and the callee carries
      // `#[target_feature]` for them.
      return unsafe { avx2::skip_until_pair(input, first, second) };
    }
    if cfg!(memspan_disable_sse2) {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::cold_run(|| crate::skip::scalar_skip_until_pair(input, first, second));
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
    // SAFETY: `Avx2Scanner` proves the x86-64-v3 set, which includes SSE2,
    // and the callee carries `#[target_feature(enable = "sse2")]`.
    unsafe { sse2::skip_until_pair(input, first, second) }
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
      return unsafe { avx2_skip_while_inline(input, needles) };
    }
    if cfg!(memspan_disable_sse2) {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::cold_prefix_len(input, &needles);
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
    // SAFETY: `Avx2Scanner` proves the x86-64-v3 set, which includes SSE2,
    // and the callee carries `#[target_feature(enable = "sse2")]`.
    unsafe { sse2_skip_while_16_31(input, needles) }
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
      return unsafe { sse2_skip_ascii_16_64(input) };
    }
    if input.len() >= 32 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
      // SAFETY: `Avx2Scanner` proves the x86-64-v3 set (`Tier`'s invariant),
      // and the callee carries `#[target_feature]` for it.
      return unsafe { avx2_skip_ascii_inline(input) };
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
      return unsafe { avx2_skip_while_class_inline::<C>(input) };
    }
    // SAFETY: `Avx2Scanner` proves the x86-64-v3 set (`Tier`'s invariant),
    // and this 128-bit x86-64-v3 helper carries `#[target_feature]` for it.
    unsafe { v3_skip_while_class_16_31::<C>(input) }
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
      return unsafe { avx2_skip_until_class_inline::<C>(input) };
    }
    // SAFETY: `Avx2Scanner` proves the x86-64-v3 set (`Tier`'s invariant),
    // and this 128-bit x86-64-v3 helper carries `#[target_feature]` for it.
    unsafe { v3_skip_until_class_16_31::<C>(input) }
  }

  #[inline(always)]
  fn class_mask<C: ClassSpec>(self, block: &[u8; 64]) -> u64 {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
    // SAFETY: `Avx2Scanner` proves the x86-64-v3 set (`Tier`'s invariant),
    // and the callee carries `#[target_feature]` for it.
    unsafe { mask::avx2::class_mask::<C>(block) }
  }

  #[inline(always)]
  fn class_masks<T: ClassTriple>(self, block: &[u8; 64]) -> [u64; 3] {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
    // SAFETY: `Avx2Scanner` proves the x86-64-v3 features the callee enables.
    unsafe { mask::avx2::class_masks::<T>(block) }
  }

  #[inline(always)]
  fn class_mask_32<C: ClassSpec>(self, block: &[u8; 32]) -> u32 {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
    // SAFETY: `Avx2Scanner` proves the x86-64-v3 set (`Tier`'s invariant),
    // and the callee carries `#[target_feature]` for it.
    unsafe { mask::avx2::class_mask_32::<C>(block) }
  }

  #[cfg(target_feature = "pclmulqdq")]
  #[inline(always)]
  fn prefix_xor(self, mask: u64) -> u64 {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
    mask::prefix_xor_baseline(mask)
  }

  #[inline(always)]
  fn positions(self, mask: u64, base: u16, out: &mut [u16; 64]) -> usize {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
    // SAFETY: `Avx2Scanner` proves the x86-64-v3 set (`Tier`'s invariant),
    // and the callee carries `#[target_feature]` for it.
    unsafe { mask::avx2::positions(mask, base, out) }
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
    // SAFETY: `self` is the proof. Its constructor carries this tier's
    // `#[target_feature]` set, so only code already running with it can make one.
    unsafe { Tier::from_kind(Kind::Avx512) }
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
      return unsafe { avx512_skip_until_inline(input, needles) };
    }
    if input.len() >= 32 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
      // SAFETY: `Avx512Scanner` proves the Ice Lake set, which is a superset of
      // x86-64-v3, and the callee carries `#[target_feature]` for x86-64-v3.
      return unsafe { avx2_skip_until_32_63(input, needles) };
    }
    if cfg!(memspan_disable_sse2) {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::cold_run(|| crate::skip::scalar_skip_until(input, needles));
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
    // SAFETY: `Avx512Scanner` proves the Ice Lake set, which includes SSE2,
    // and the callee carries `#[target_feature(enable = "sse2")]`.
    unsafe { sse2_skip_until_16_31(input, needles) }
  }

  #[inline(always)]
  fn skip_until_pair(self, input: &[u8], first: u8, second: u8) -> Option<usize> {
    if input.len() < 17 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::scalar_skip_until_pair(input, first, second);
    }
    if input.len() >= 65 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx512);
      // SAFETY: `Avx512Scanner` is only constructed inside `enter_avx512` after
      // `Tier::dispatch` proves the Ice Lake set (`Tier`'s invariant); those
      // features hold for the process lifetime and the callee carries
      // `#[target_feature]` for them.
      return unsafe { avx512::skip_until_pair(input, first, second) };
    }
    if input.len() >= 33 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
      // SAFETY: `Avx512Scanner` proves the Ice Lake set, which is a superset of
      // x86-64-v3, and the callee carries `#[target_feature]` for x86-64-v3.
      return unsafe { avx2::skip_until_pair(input, first, second) };
    }
    if cfg!(memspan_disable_sse2) {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::cold_run(|| crate::skip::scalar_skip_until_pair(input, first, second));
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
    // SAFETY: `Avx512Scanner` proves the Ice Lake set, which includes SSE2,
    // and the callee carries `#[target_feature(enable = "sse2")]`.
    unsafe { sse2::skip_until_pair(input, first, second) }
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
      return unsafe { avx512_skip_while_inline(input, needles) };
    }
    if input.len() >= 32 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
      // SAFETY: `Avx512Scanner` proves the Ice Lake set, which is a superset of
      // x86-64-v3, and the callee carries `#[target_feature]` for x86-64-v3.
      return unsafe { avx2_skip_while_32_63(input, needles) };
    }
    if cfg!(memspan_disable_sse2) {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::cold_prefix_len(input, &needles);
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Sse2);
    // SAFETY: `Avx512Scanner` proves the Ice Lake set, which includes SSE2,
    // and the callee carries `#[target_feature(enable = "sse2")]`.
    unsafe { sse2_skip_while_16_31(input, needles) }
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
      return unsafe { sse2_skip_ascii_16_64(input) };
    }
    if input.len() >= 64 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx512);
      // SAFETY: `Avx512Scanner` proves the Ice Lake set (`Tier`'s invariant),
      // and the callee carries `#[target_feature]` for it.
      return unsafe { avx512_skip_ascii_inline(input) };
    }
    if input.len() >= 32 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
      // SAFETY: `Avx512Scanner` proves the Ice Lake set, which is a superset of
      // x86-64-v3, and the callee carries `#[target_feature]` for x86-64-v3.
      return unsafe { avx2_skip_ascii_inline(input) };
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
      return unsafe { avx512_skip_while_class_inline::<C>(input) };
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
    if input.len() >= 32 {
      // SAFETY: `Avx512Scanner` proves the Ice Lake set, which is a superset of
      // x86-64-v3, and the callee carries `#[target_feature]` for x86-64-v3.
      return unsafe { avx2_skip_while_class_32_63::<C>(input) };
    }
    // SAFETY: `Avx512Scanner` proves the Ice Lake set, which is a superset of
    // x86-64-v3, and this 128-bit x86-64-v3 helper carries `#[target_feature]`
    // for x86-64-v3.
    unsafe { v3_skip_while_class_16_31::<C>(input) }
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
      return unsafe { avx512_skip_until_class_inline::<C>(input) };
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx2);
    if input.len() >= 32 {
      // SAFETY: `Avx512Scanner` proves the Ice Lake set, which is a superset of
      // x86-64-v3, and the callee carries `#[target_feature]` for x86-64-v3.
      return unsafe { avx2_skip_until_class_32_63::<C>(input) };
    }
    // SAFETY: `Avx512Scanner` proves the Ice Lake set, which is a superset of
    // x86-64-v3, and this 128-bit x86-64-v3 helper carries `#[target_feature]`
    // for x86-64-v3.
    unsafe { v3_skip_until_class_16_31::<C>(input) }
  }

  #[inline(always)]
  fn class_mask<C: ClassSpec>(self, block: &[u8; 64]) -> u64 {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx512);
    // SAFETY: `Avx512Scanner` proves the Ice Lake set (`Tier`'s invariant),
    // and the callee carries `#[target_feature]` for it.
    unsafe { mask::avx512::class_mask::<C>(block) }
  }

  #[inline(always)]
  fn class_masks<T: ClassTriple>(self, block: &[u8; 64]) -> [u64; 3] {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx512);
    // SAFETY: `Avx512Scanner` proves the Ice Lake features the callee enables.
    unsafe { mask::avx512::class_masks::<T>(block) }
  }

  #[inline(always)]
  fn class_mask_32<C: ClassSpec>(self, block: &[u8; 32]) -> u32 {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx512);
    // SAFETY: `Avx512Scanner` proves the Ice Lake set (`Tier`'s invariant),
    // which includes the x86-64-v3 set that the callee carries.
    unsafe { mask::avx2::class_mask_32::<C>(block) }
  }

  #[inline(always)]
  fn prefix_xor(self, mask: u64) -> u64 {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx512);
    // SAFETY: `Avx512Scanner` proves the callee's full Ice Lake feature set,
    // including PCLMULQDQ, for every use of this token.
    unsafe { mask::avx512::prefix_xor(mask) }
  }

  #[inline(always)]
  fn positions(self, mask: u64, base: u16, out: &mut [u16; 64]) -> usize {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Avx512);
    // SAFETY: `Avx512Scanner` proves the Ice Lake set (`Tier`'s invariant),
    // and the callee carries `#[target_feature]` for it.
    unsafe { mask::avx512::positions(mask, base, out) }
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
    // SAFETY: this impl exists only where `neon` is enabled at compile time, so
    // every CPU that runs this build has it.
    unsafe { Tier::from_kind(Kind::Neon) }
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
  fn skip_until_pair(self, input: &[u8], first: u8, second: u8) -> Option<usize> {
    if input.len() < 17 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::scalar_skip_until_pair(input, first, second);
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
    neon::skip_until_pair(input, first, second)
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
  fn class_mask<C: ClassSpec>(self, block: &[u8; 64]) -> u64 {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
    mask::neon::class_mask::<C>(block)
  }

  #[inline(always)]
  fn class_masks<T: ClassTriple>(self, block: &[u8; 64]) -> [u64; 3] {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
    mask::neon::class_masks::<T>(block)
  }

  #[inline(always)]
  fn class_mask_32<C: ClassSpec>(self, block: &[u8; 32]) -> u32 {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
    mask::neon::class_mask_32::<C>(block)
  }

  #[cfg(target_feature = "aes")]
  #[inline(always)]
  fn prefix_xor(self, mask: u64) -> u64 {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
    // SAFETY: this impl requires NEON and this method additionally requires
    // Rust's `aes` target feature, which covers PMULL, for the entire build.
    unsafe { core::arch::aarch64::vmull_p64(mask, u64::MAX) as u64 }
  }

  #[inline(always)]
  fn positions(self, mask: u64, base: u16, out: &mut [u16; 64]) -> usize {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
    mask::positions(mask, base, out)
  }

  #[inline(always)]
  fn skip_field_content(self, input: &[u8]) -> usize {
    if input.len() < 16 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::prefix_len_field_content(input);
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Neon);
    neon::skip_field_content(input)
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
    // SAFETY: this impl exists only where `simd128` is enabled at compile time, so
    // every CPU that runs this build has it.
    unsafe { Tier::from_kind(Kind::Simd128) }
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
  fn skip_until_pair(self, input: &[u8], first: u8, second: u8) -> Option<usize> {
    if input.len() < 17 {
      #[cfg(memspan_tier_probe)]
      crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
      return crate::skip::scalar_skip_until_pair(input, first, second);
    }
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
    simd128::skip_until_pair(input, first, second)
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
  fn class_mask<C: ClassSpec>(self, block: &[u8; 64]) -> u64 {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
    mask::simd128::class_mask::<C>(block)
  }

  #[inline(always)]
  fn class_masks<T: ClassTriple>(self, block: &[u8; 64]) -> [u64; 3] {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
    mask::simd128::class_masks::<T>(block)
  }

  #[inline(always)]
  fn class_mask_32<C: ClassSpec>(self, block: &[u8; 32]) -> u32 {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Simd128);
    mask::simd128::class_mask_32::<C>(block)
  }

  #[inline(always)]
  fn positions(self, mask: u64, base: u16, out: &mut [u16; 64]) -> usize {
    #[cfg(memspan_tier_probe)]
    crate::__tier_probe::hit(crate::__tier_probe::Tier::Scalar);
    mask::positions(mask, base, out)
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
  /// `#[target_feature]` set, so a loop of several scans checks the tier once.
  /// [`Scanner`] lists the scans that then need no call.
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
