#![doc = include_str!("../README.md")]
#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(docsrs, allow(unused_attributes))]
#![deny(missing_docs)]

#[cfg(feature = "std")]
extern crate std;

pub use skip::*;

/// SIMD-accelerated skipping utilities for lexing.
pub mod skip;

mod ascii;
pub use ascii::{ascii_str, ascii_str_with};

mod room;
pub use room::{ByteRoom, StrRoom};

mod needles;

mod tier;
pub use tier::{Tier, TierKind};

mod scope;
pub use scope::{Scanner, WithTier, dispatch, first_of_class_16};

mod class;
pub use class::{Class, ClassSpec, ClassTriple};

mod mask;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon_safe;

pub use needles::Needles;

#[doc(hidden)]
pub use core::primitive as __core_primitive;

/// Test hook: counts, per dispatch tier, the kernels the dispatchers enter.
///
/// It exists only under `--cfg memspan_tier_probe`, which no shipped build
/// sets. `tests/tier_probe.rs` reads it to assert that a CI leg's flags select
/// the tier the leg is named for. Every other build compiles neither this
/// module nor the statements that feed it.
#[cfg(memspan_tier_probe)]
#[doc(hidden)]
pub mod __tier_probe {
  use core::sync::atomic::{AtomicUsize, Ordering};

  /// How many tiers there are.
  pub const TIERS: usize = 6;

  /// A dispatch tier. Its discriminant is its index in [`snapshot`].
  #[derive(Clone, Copy, Debug, PartialEq, Eq)]
  pub enum Tier {
    /// The scalar loops.
    Scalar,
    /// The SSE2 kernels, on x86 and x86_64.
    Sse2,
    /// The AVX2 kernels, on x86_64.
    Avx2,
    /// The AVX-512BW kernels, on x86_64.
    Avx512,
    /// The NEON kernels, on aarch64.
    Neon,
    /// The SIMD128 kernels, on wasm32.
    Simd128,
  }

  impl Tier {
    /// Every tier, in counter order.
    pub const ALL: [Tier; TIERS] = [
      Tier::Scalar,
      Tier::Sse2,
      Tier::Avx2,
      Tier::Avx512,
      Tier::Neon,
      Tier::Simd128,
    ];

    /// The tier's name, as `MEMSPAN_EXPECT_TIER` spells it.
    pub const fn name(self) -> &'static str {
      match self {
        Tier::Scalar => "scalar",
        Tier::Sse2 => "sse2",
        Tier::Avx2 => "avx2",
        Tier::Avx512 => "avx512",
        Tier::Neon => "neon",
        Tier::Simd128 => "simd128",
      }
    }
  }

  static HITS: [AtomicUsize; TIERS] = [const { AtomicUsize::new(0) }; TIERS];

  /// Counts one kernel entered at `tier`.
  #[inline(always)]
  pub fn hit(tier: Tier) {
    HITS[tier as usize].fetch_add(1, Ordering::Relaxed);
  }

  /// Sets every counter to zero.
  pub fn reset() {
    for count in &HITS {
      count.store(0, Ordering::Relaxed);
    }
  }

  /// Each tier's count, indexed by `Tier as usize`.
  pub fn snapshot() -> [usize; TIERS] {
    core::array::from_fn(|index| HITS[index].load(Ordering::Relaxed))
  }
}

/// Define a custom `skip_*` function for an ASCII byte class, generating the
/// same scalar fallback + SIMD loop the built-in [`skip::skip_digits`],
/// [`skip::skip_whitespace`], etc. use internally. The generated function is
/// [`skip_while_class`] over a [`ClassSpec`] the macro writes for you, so it
/// dispatches the same way: on x86_64 through AVX-512 → AVX2 → SSE2 → scalar,
/// on aarch64 through NEON, on wasm32 through SIMD128. Its expansion contains
/// no `unsafe`.
///
/// The generated function returns the length of the leading prefix where
/// every byte is in the user-defined class. Every tier's kernel reads the same
/// [`Class`], so the scalar path and the SIMD paths cannot drift apart.
///
/// # Syntax
///
/// ```ignore
/// memspan::skip_class! {
///     /// Doc comment forwarded to the generated fn.
///     pub fn skip_my_class(
///         bytes  = [b' ', b'\t'],          // optional
///         ranges = [b'a'..=b'z', 0x30..=0x39],  // optional
///     );
/// }
/// ```
///
/// At least one byte or one range must be provided (an empty class is a
/// no-op that always returns 0). The two sections are independent and may
/// be used together or separately, but `bytes` must come first when both
/// are given.
///
/// Each entry of `bytes` is a constant expression of type `u8`: a literal, a
/// `const`, a `const fn` call, or a block a constant may hold. The class is
/// built at compile time, and that is what lets every tier compile its kernels
/// for it. Each range bound is a literal. A range whose low end is above its
/// high end fails the build where the function is defined, whether or not
/// anything calls it. The expansion reserves two names inside the generated
/// function: the item `__MEMSPAN_SKIP_CLASS`, which a byte expression must not
/// name, and the parameter `input` — a constant, `static`, unit or tuple
/// `struct`, or enum variant named `input` in scope at the definition turns
/// the parameter into a pattern, and the definition fails to compile. The
/// generated signature names `u8` and `usize` through `memspan`, so a
/// caller's own types of those names do not reach it.
///
/// ```compile_fail,E0015
/// fn separator() -> u8 {
///     b','
/// }
///
/// // `separator` is not a `const fn`, so the class cannot be built at compile time.
/// memspan::skip_class! {
///     pub fn skip_separators(bytes = [separator()]);
/// }
/// ```
///
/// ```compile_fail,E0080
/// // Never called, and still refused: the range runs downward.
/// memspan::skip_class! {
///     pub fn never_called(ranges = [b'z'..=b'a']);
/// }
/// ```
///
/// ```compile_fail
/// #[allow(non_camel_case_types, dead_code)]
/// struct input;
///
/// // `input` resolves as a unit-struct pattern in the generated signature.
/// memspan::skip_class! {
///     pub fn shadowed_input(bytes = [b'a']);
/// }
/// ```
///
/// ```
/// #[allow(non_camel_case_types, dead_code)]
/// mod shadowed_primitives {
///     struct u8;
///     struct usize;
///
///     memspan::skip_class! {
///         pub fn skip_x(bytes = [b'a']);
///     }
/// }
///
/// assert_eq!(shadowed_primitives::skip_x(b"aa b"), 2);
/// ```
///
/// # Examples
///
/// A bytes-only class — whitespace plus a comma separator:
///
/// ```
/// memspan::skip_class! {
///     pub fn skip_ws_and_comma(bytes = [b' ', b'\t', b'\r', b'\n', b',']);
/// }
///
/// assert_eq!(skip_ws_and_comma(b"   ,\t\nfoo"), 6);
/// assert_eq!(skip_ws_and_comma(b"foo"), 0);
/// ```
///
/// A range-only class — the leading run of lowercase ASCII letters:
///
/// ```
/// memspan::skip_class! {
///     pub fn skip_lowercase(ranges = [b'a'..=b'z']);
/// }
///
/// assert_eq!(skip_lowercase(b"abcXYZ"), 3);
/// ```
///
/// A mixed class — alphanumeric plus a few punctuation bytes:
///
/// ```
/// memspan::skip_class! {
///     pub fn skip_punct_ident(
///         bytes  = [b'_', b'-', b'!', b'?'],
///         ranges = [b'a'..=b'z', b'A'..=b'Z', b'0'..=b'9'],
///     );
/// }
///
/// assert_eq!(skip_punct_ident(b"hello-world! 42"), 12);
/// ```
///
/// # Multi-byte sequences
///
/// The macro is single-byte by design: each SIMD lane carries one byte and
/// answers a yes/no membership test. Multi-byte sequences (a UTF-8 BOM, a
/// keyword, a multi-char operator) require cross-lane state that doesn't fit
/// this loop shape. If you need them, layer a one-shot `slice::starts_with`
/// (or a separate scanner) at the position where this fn stops; that adds at
/// most a few cycles per occurrence and keeps the SIMD bulk fast.
///
/// # Performance
///
/// The generated function runs [`skip_while_class`]'s kernels, the same ones
/// the built-in class scans run, compiled for this class: each byte and each
/// range is one compare per chunk. `benches/skip_class_macro.rs` measures it.
#[macro_export]
macro_rules! skip_class {
  (
    $(#[$attr:meta])*
    $vis:vis fn $name:ident
    (
      $(bytes = [$($byte:expr),+ $(,)?] $(,)?)?
      $(ranges = [$($lo:literal ..= $hi:literal),+ $(,)?] $(,)?)?
    )
    ;
  ) => {
    $(#[$attr])*
    #[inline(always)]
    $vis fn $name(input: &[$crate::__core_primitive::u8]) -> $crate::__core_primitive::usize {
      // The caller's expressions are evaluated here, in a free constant, where
      // no type this macro generates is in scope. A free constant is evaluated
      // at compile time even inside a function nothing calls, so a range with
      // its low end above its high end fails the build at the definition.
      //
      // Each byte expression is its own inline `const`, so the array is
      // promoted to `'static` whatever the expression's shape (a block with a
      // `let mut` included). `expect` rather than a `match`, so the expansion
      // binds no name a caller's constant could turn into a pattern, beyond
      // the parameter `input`. The message is a literal, so no `::core` path
      // is resolved in the caller's crate.
      const __MEMSPAN_SKIP_CLASS: $crate::Class = $crate::Class::new(
        &[$($(const { $byte }),+)?],
        &[$($(($lo, $hi)),+)?],
      )
      .expect("skip_class!: a range has its low end above its high end");
      // The class as a type, so `skip_while_class` compiles its kernels for it.
      // It sits in a block of its own, out of sight of the expressions above.
      {
        struct SkipClassSpec;
        impl $crate::ClassSpec for SkipClassSpec {
          const CLASS: $crate::Class = __MEMSPAN_SKIP_CLASS;
        }
        $crate::skip_while_class::<SkipClassSpec>(input)
      }
    }
  };
}
