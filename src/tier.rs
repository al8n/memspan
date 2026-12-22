//! Dispatch tiers: which SIMD kernels a scan may run on this CPU.

/// A dispatch tier: proof that the CPU running a scan has every target feature
/// the kernels of this tier, and of every tier below it, are compiled with.
///
/// The tiers, from the top of each cascade down:
///
/// - x86_64: AVX-512 → AVX2 → SSE2 → scalar;
/// - x86: SSE2 → scalar;
/// - aarch64: NEON → scalar, with NEON on little-endian targets only;
/// - wasm32: SIMD128 → scalar.
///
/// **The x86_64 sets.** The AVX2 and AVX-512 tiers are each a whole set of
/// target features. Their kernels are compiled with all of it, and their
/// constructors and `Tier::detect` ask for all of it:
///
/// - the AVX2 tier is x86-64-v3, 18 features: `avx`, `avx2`, `bmi1`, `bmi2`,
///   `cmpxchg16b`, `f16c`, `fma`, `fxsr`, `lzcnt`, `movbe`, `popcnt`, `sse`,
///   `sse2`, `sse3`, `sse4.1`, `sse4.2`, `ssse3` and `xsave`;
/// - the AVX-512 tier is the Ice Lake set, 34 features: the x86-64-v3 set, plus
///   every Ice Lake feature with a 512-bit vector form, closed under rustc's
///   implications. That adds `aes`, `avx512bitalg`, `avx512bw`, `avx512cd`,
///   `avx512dq`, `avx512f`, `avx512ifma`, `avx512vbmi`, `avx512vbmi2`,
///   `avx512vl`, `avx512vnni`, `avx512vpopcntdq`, `gfni`, `pclmulqdq`, `vaes`
///   and `vpclmulqdq`. The closure is what keeps `aes` and `pclmulqdq`, which
///   `vaes` and `vpclmulqdq` imply. The Ice Lake features with no vector form
///   are left out: `adx`, `rdrand`, `rdseed`, `sha`, `xsavec`, `xsaveopt` and
///   `xsaves`.
///
/// **The invariant**, in two clauses:
///
/// 1. A tier proves each feature of its set and of every set below it, in the
///    sense `is_x86_feature_detected!` reports it or `cfg!(target_feature)`
///    holds.
/// 2. Features rustc lists as implied by a listed one are taken to follow from
///    it, as in Rust's own model: a function compiled with a feature enabled is
///    called once `is_x86_feature_detected!` reports that feature, though the
///    detection reads only the feature's own bit. Each set is closed under the
///    implications of every toolchain checked, so today this clause adds
///    nothing. It covers a later rustc that adds an implication, which std's
///    detection follows in the same release and `cfg!` follows by construction.
///
/// A dispatcher may therefore run any kernel at or below its tier. The
/// length-gated dispatchers rely on this: they hand an input too short for
/// their own chunk to the tier below, so an AVX-512 `skip_until` gives a
/// 40-byte input to the AVX2 kernel. On x86, `count_matches` and `find_last`
/// run their own tier's kernel from 16 bytes up, and none below that.
///
/// The safe constructors keep the invariant on their own:
///
/// - [`scalar`](Self::scalar) proves nothing and needs nothing;
/// - [`baseline`](Self::baseline) reads only the features this build was
///   compiled with, which every CPU that runs it has;
/// - `Tier::detect` asks the CPU, under `std`;
/// - [`current`](Self::current) is `detect` under `std` and `baseline`
///   otherwise.
///
/// The `assume_*` constructors are `unsafe`. Their callers state the proof.
///
/// The tier a scan runs at changes only its speed, never its answer: every
/// tier returns what the scalar loops return.
///
/// The `memspan_force_scalar` and `memspan_disable_*` cfgs, which CI sets to
/// pin a tier, lower what `baseline`, `detect` and `current` return. They do
/// not affect `assume_*`, with one exception in dispatch rather than here:
/// under `memspan_disable_sse2` no SSE2 kernel runs at any tier, assumed tiers
/// included, and the inputs that would reach one take the scalar path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tier(Kind);

/// Which tier a [`Tier`] is, for logging and tests.
///
/// There is no way back from a `TierKind` to a `Tier`: a kind names features
/// without proving them. [`Tier::at_most`] takes one to name a ceiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TierKind {
  /// The scalar loops, on every target.
  Scalar,
  /// The SSE2 (128-bit) kernels, on x86 and x86_64.
  Sse2,
  /// The AVX2 (256-bit) kernels, on x86_64 CPUs with the x86-64-v3 set.
  Avx2,
  /// The AVX-512 (512-bit) kernels, on x86_64 CPUs with the Ice Lake set: the
  /// x86-64-v3 set, plus every Ice Lake feature with a 512-bit vector form,
  /// closed under rustc's implications. [`Tier`] lists both sets.
  Avx512,
  /// The NEON (128-bit) kernels, on little-endian aarch64.
  Neon,
  /// The SIMD128 kernels, on wasm32.
  Simd128,
}

/// The tiers this build has kernels for. A variant exists only on the targets
/// whose kernels it selects.
///
/// Each discriminant is its kind's [`features`]: the bits a [`Proven`] carries
/// and the dispatchers test. Every variant names its discriminant. One added
/// without would take its predecessor's plus one, which can be a set no tier
/// proves (2 is the AVX2 bit without SSE2's), and the dispatchers would read it
/// as that set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Kind {
  Scalar = features(TierKind::Scalar),
  #[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
  ))]
  Sse2 = features(TierKind::Sse2),
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  Avx2 = features(TierKind::Avx2),
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  Avx512 = features(TierKind::Avx512),
  #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
  Neon = features(TierKind::Neon),
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  Simd128 = features(TierKind::Simd128),
}

impl Kind {
  /// The public name of this kind.
  #[inline]
  const fn tier_kind(self) -> TierKind {
    match self {
      Kind::Scalar => TierKind::Scalar,
      #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "sse2"
      ))]
      Kind::Sse2 => TierKind::Sse2,
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Kind::Avx2 => TierKind::Avx2,
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Kind::Avx512 => TierKind::Avx512,
      #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
      Kind::Neon => TierKind::Neon,
      #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
      Kind::Simd128 => TierKind::Simd128,
    }
  }

  /// The kind `kind` names, when this build has kernels for it.
  #[inline]
  const fn from_tier_kind(kind: TierKind) -> Option<Kind> {
    match kind {
      TierKind::Scalar => Some(Kind::Scalar),
      #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "sse2"
      ))]
      TierKind::Sse2 => Some(Kind::Sse2),
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      TierKind::Avx2 => Some(Kind::Avx2),
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      TierKind::Avx512 => Some(Kind::Avx512),
      #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
      TierKind::Neon => Some(Kind::Neon),
      #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
      TierKind::Simd128 => Some(Kind::Simd128),
      #[allow(unreachable_patterns)]
      _ => None,
    }
  }

  /// The detection cache's code for this kind: its bits with [`VALID`] set, so
  /// that no kind's code is 0, which means "not detected yet". The cache exists
  /// only where detection runs at run time.
  #[cfg(all(feature = "std", target_arch = "x86_64", target_feature = "sse2"))]
  const fn code(self) -> u8 {
    VALID | self as u8
  }

  /// The kind [`code`](Self::code) gave `code`, or `None` for 0 or any code
  /// this build never stores.
  #[cfg(all(feature = "std", target_arch = "x86_64", target_feature = "sse2"))]
  #[inline]
  const fn from_code(code: u8) -> Option<Kind> {
    if code & VALID == 0 {
      return None;
    }
    let bits = code & !VALID;
    if bits == Kind::Scalar as u8 {
      Some(Kind::Scalar)
    } else if bits == Kind::Sse2 as u8 {
      Some(Kind::Sse2)
    } else if bits == Kind::Avx2 as u8 {
      Some(Kind::Avx2)
    } else if bits == Kind::Avx512 as u8 {
      Some(Kind::Avx512)
    } else {
      None
    }
  }
}

// The features each kind proves, as bits: what `at_most` compares, and what
// the dispatchers test (`Proven`). Each x86_64 bit stands for a whole set,
// because its tier needs all of it: `X86_64_V3` for the AVX2 tier's 18
// features, and `ICE_LAKE` for the 16 the AVX-512 tier adds.
const SSE2: u8 = 1;
const X86_64_V3: u8 = 1 << 1;
const ICE_LAKE: u8 = 1 << 2;
const NEON: u8 = 1 << 3;
const SIMD128: u8 = 1 << 4;

/// The detection cache's flag: set in every code it stores, and in no feature
/// bit, so a cached scalar tier is not 0.
#[cfg(all(feature = "std", target_arch = "x86_64", target_feature = "sse2"))]
const VALID: u8 = 1 << 7;

// Every discriminant is its kind's features, so the bits a `Proven` carries are
// what its tier proves; the cache's flag is none of them.
const _: () = {
  assert!(Kind::Scalar as u8 == features(TierKind::Scalar));
  #[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
  ))]
  assert!(Kind::Sse2 as u8 == features(TierKind::Sse2));
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  assert!(Kind::Avx2 as u8 == features(TierKind::Avx2));
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  assert!(Kind::Avx512 as u8 == features(TierKind::Avx512));
  #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
  assert!(Kind::Neon as u8 == features(TierKind::Neon));
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  assert!(Kind::Simd128 as u8 == features(TierKind::Simd128));
  #[cfg(all(feature = "std", target_arch = "x86_64", target_feature = "sse2"))]
  assert!(VALID & (SSE2 | X86_64_V3 | ICE_LAKE | NEON | SIMD128) == 0);
};

/// The features a tier of kind `kind` proves.
#[inline]
const fn features(kind: TierKind) -> u8 {
  match kind {
    TierKind::Scalar => 0,
    TierKind::Sse2 => SSE2,
    TierKind::Avx2 => SSE2 | X86_64_V3,
    TierKind::Avx512 => SSE2 | X86_64_V3 | ICE_LAKE,
    TierKind::Neon => NEON,
    TierKind::Simd128 => SIMD128,
  }
}

impl Tier {
  /// The scalar tier, which needs no target feature and runs everywhere.
  #[inline]
  pub const fn scalar() -> Tier {
    Tier(Kind::Scalar)
  }

  /// The highest tier this build's compile-time target features prove.
  ///
  /// It reads no CPU, so it is a `const fn` and works without `std`. On a
  /// hosted x86_64 target it is SSE2, and higher under `-C target-cpu` or
  /// `-C target-feature`. On x86_64-unknown-none, which has no SSE2, it is
  /// scalar.
  #[inline]
  pub const fn baseline() -> Tier {
    Tier(baseline_kind())
  }

  /// The highest tier the running CPU supports, asked at run time.
  ///
  /// Never lower than [`baseline`](Self::baseline). On x86_64 the AVX2 tier
  /// needs every feature of the x86-64-v3 set, and the AVX-512 tier every
  /// feature of the Ice Lake set; [`Tier`] lists both. Earlier AVX-512 parts,
  /// which lower their clock under 512-bit work and lack VBMI, VBMI2, BITALG
  /// and VPOPCNTDQ (Skylake-SP, Cascade Lake), get the AVX2 tier.
  ///
  /// Each call asks the CPU again. [`current`](Self::current) caches the
  /// answer.
  #[cfg(feature = "std")]
  #[cfg_attr(docsrs, doc(cfg(feature = "std")))]
  #[inline]
  pub fn detect() -> Tier {
    Tier(detect_kind())
  }

  /// The tier the scans without a `tier` argument use: `Tier::detect`'s answer
  /// under `std`, cached after the first call, and [`baseline`](Self::baseline)
  /// otherwise.
  ///
  /// Only x86_64 with `std` asks the CPU at run time; there the answer is a
  /// cached atomic load after the first call. Every other build's detection is
  /// its baseline, so this is a compile-time constant and costs a scan nothing.
  ///
  /// Take it once and pass it to the `*_with` scans to keep even the load out
  /// of a hot loop.
  #[inline]
  pub fn current() -> Tier {
    #[cfg(all(feature = "std", target_arch = "x86_64", target_feature = "sse2"))]
    {
      if let Some(kind) = Kind::from_code(DETECTED.load(core::sync::atomic::Ordering::Relaxed)) {
        return Tier(kind);
      }
      Tier(detect_and_cache())
    }
    #[cfg(not(all(feature = "std", target_arch = "x86_64", target_feature = "sse2")))]
    {
      Tier(baseline_kind())
    }
  }

  /// The AVX2 tier, the x86-64-v3 set, without asking the CPU.
  ///
  /// # Safety
  ///
  /// Every CPU that runs one of the following has each feature listed below:
  ///
  /// - a scan given this tier;
  /// - [`Tier::dispatch`] on this tier, which compiles the caller's own code
  ///   with these features and enters it before any scan runs;
  /// - a method of a [`Scanner`](crate::Scanner) that such a `dispatch` handed
  ///   out. A scanner is `'static` and `Send`, so it may run later, and on
  ///   another CPU.
  ///
  /// A CPU has a feature when `is_x86_feature_detected!` reports it or
  /// `cfg!(target_feature)` holds. The features are `avx`, `avx2`, `bmi1`,
  /// `bmi2`, `cmpxchg16b`, `f16c`, `fma`, `fxsr`, `lzcnt`, `movbe`, `popcnt`,
  /// `sse`, `sse2`, `sse3`, `sse4.1`, `sse4.2`, `ssse3` and `xsave`. The AVX2
  /// kernels may use any of them. Running any of the three without one of them
  /// is undefined behaviour.
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  #[cfg_attr(docsrs, doc(cfg(all(target_arch = "x86_64", target_feature = "sse2"))))]
  pub const unsafe fn assume_x86_64_v3() -> Tier {
    Tier(Kind::Avx2)
  }

  /// The AVX-512 tier, the Ice Lake set, without asking the CPU.
  ///
  /// # Safety
  ///
  /// The contract of [`assume_x86_64_v3`](Self::assume_x86_64_v3), for the same
  /// three uses (a scan, [`Tier::dispatch`], and a
  /// [`Scanner`](crate::Scanner) taken from it), with a longer list of
  /// features: those 18, and `aes`, `avx512bitalg`, `avx512bw`, `avx512cd`,
  /// `avx512dq`, `avx512f`, `avx512ifma`, `avx512vbmi`, `avx512vbmi2`,
  /// `avx512vl`, `avx512vnni`, `avx512vpopcntdq`, `gfni`, `pclmulqdq`, `vaes`
  /// and `vpclmulqdq`. The AVX-512 kernels, and the kernels below them that
  /// they hand short inputs to, may use any of them. Running any of the three
  /// uses without one of them is undefined behaviour.
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  #[cfg_attr(docsrs, doc(cfg(all(target_arch = "x86_64", target_feature = "sse2"))))]
  pub const unsafe fn assume_ice_lake() -> Tier {
    Tier(Kind::Avx512)
  }

  /// Which tier this is.
  #[inline]
  pub const fn kind(self) -> TierKind {
    self.0.tier_kind()
  }

  /// This tier, lowered to `max` when this tier's features cover `max`'s.
  ///
  /// It compares features, not an order: AVX-512 at most SSE2 is SSE2, and
  /// SSE2 at most AVX2 stays SSE2. A `max` from another architecture, which
  /// this tier's features cannot cover, leaves the tier as it is. At most
  /// [`TierKind::Scalar`] is always scalar.
  ///
  /// It can only lower a tier, so it is safe: the result proves less than
  /// `self` does.
  #[inline]
  pub const fn at_most(self, max: TierKind) -> Tier {
    let have = features(self.kind());
    let want = features(max);
    if want & !have != 0 {
      return self;
    }
    match Kind::from_tier_kind(max) {
      Some(kind) => Tier(kind),
      // Unreachable: features this tier covers belong to a kind this build
      // has. Staying put is still correct.
      None => self,
    }
  }

  /// The features this tier proves, as the dispatchers test them.
  #[inline(always)]
  pub(crate) const fn proven(self) -> Proven {
    Proven(self.0 as u8)
  }

  /// This tier's kind, for [`Tier::dispatch`] and unit tests.
  #[inline(always)]
  pub(crate) const fn select(self) -> Kind {
    self.0
  }

  /// Wraps a [`Kind`] whose target features the caller has proved.
  ///
  /// # Safety
  ///
  /// Every CPU on which the returned tier, or a [`Scanner`](crate::Scanner)
  /// made from it, is ever used has every feature of `kind`'s tier. That is
  /// `Tier`'s invariant, which the safe scans rely on to call their
  /// `#[target_feature]` kernels.
  // Only the SIMD scanners call it, so it exists where one of them does.
  #[cfg(any(
    all(
      any(target_arch = "x86", target_arch = "x86_64"),
      target_feature = "sse2"
    ),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
  ))]
  #[inline(always)]
  pub(crate) const unsafe fn from_kind(kind: Kind) -> Tier {
    Tier(kind)
  }
}

/// The features a tier proves, as [`features`] bits: what the dispatchers test.
///
/// It is built only by [`Tier::proven`], from a tier, and by
/// [`Proven::current`], from the detection cache, which holds `VALID` and the
/// bits of `detect_kind`'s kind. A set bit is therefore a feature of a tier
/// this CPU has (`Tier`'s invariant). Testing a bit decodes nothing, so a
/// dispatcher reads its arms as bit tests rather than as a match on a kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
  not(any(
    all(
      any(target_arch = "x86", target_arch = "x86_64"),
      target_feature = "sse2"
    ),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
  )),
  allow(
    dead_code,
    reason = "no SIMD tier builds here, so no dispatcher tests a bit"
  )
)]
pub(crate) struct Proven(u8);

impl Proven {
  /// The tier [`Tier::current`] gives, as its proof, with no kind decoded.
  ///
  /// Only x86_64 with `std` reads the CPU at run time: there this is one load
  /// of the cache and a test of its flag after the first call. Every other
  /// build's tier is its baseline, a constant.
  #[inline(always)]
  pub(crate) fn current() -> Proven {
    #[cfg(all(feature = "std", target_arch = "x86_64", target_feature = "sse2"))]
    {
      let code = DETECTED.load(core::sync::atomic::Ordering::Relaxed);
      if code & VALID != 0 {
        return Proven(code & !VALID);
      }
      Proven(detect_and_cache() as u8)
    }
    #[cfg(not(all(feature = "std", target_arch = "x86_64", target_feature = "sse2")))]
    {
      Proven(baseline_kind() as u8)
    }
  }

  /// Whether the tier proves SSE2: every x86 tier but the scalar one.
  #[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
  ))]
  #[inline(always)]
  pub(crate) const fn sse2(self) -> bool {
    self.0 & SSE2 != 0
  }

  /// Whether the tier proves the x86-64-v3 set: an AVX2 or an AVX-512 tier.
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  #[inline(always)]
  pub(crate) const fn avx2(self) -> bool {
    self.0 & X86_64_V3 != 0
  }

  /// Whether the tier proves the Ice Lake set: an AVX-512 tier only.
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  #[inline(always)]
  pub(crate) const fn avx512(self) -> bool {
    self.0 & ICE_LAKE != 0
  }

  /// Whether the tier proves NEON.
  #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
  #[inline(always)]
  pub(crate) const fn neon(self) -> bool {
    self.0 & NEON != 0
  }

  /// Whether the tier proves SIMD128.
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline(always)]
  pub(crate) const fn simd128(self) -> bool {
    self.0 & SIMD128 != 0
  }
}

// ── The x86_64 level sets ───────────────────────────────────────────────────
//
// Each set is spelled once, here, as string-literal tokens that a list macro
// hands to `compiled!` (`cfg!`) or `detected!` (`is_x86_feature_detected!`).
// The names are `tt`s rather than `literal`s: `is_x86_feature_detected!`
// matches literal tokens, and a forwarded `literal` fragment does not match
// them. `ci/check_tier_sets.py` reads the names between each pair of
// `tier-set:` markers and holds them to `ci/cpu_tier.sh`, to rustc's own sets
// and to every kernel's `#[target_feature]` attribute.

/// Hands the AVX2 tier's set, x86-64-v3, to `$then`: 18 target features, in
/// rustc's spelling.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
macro_rules! x86_64_v3 {
  ($then:ident) => {
    $then!(
      // tier-set: x86-64-v3 begin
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
      // tier-set: x86-64-v3 end
    )
  };
}

/// Hands the AVX-512 tier's set, the Ice Lake set, to `$then`: 34 target
/// features, in rustc's spelling. It is x86-64-v3 and 16 more (see [`Tier`]).
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
macro_rules! ice_lake {
  ($then:ident) => {
    $then!(
      // tier-set: ice-lake begin
      "aes",
      "avx",
      "avx2",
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
      "bmi1",
      "bmi2",
      "cmpxchg16b",
      "f16c",
      "fma",
      "fxsr",
      "gfni",
      "lzcnt",
      "movbe",
      "pclmulqdq",
      "popcnt",
      "sse",
      "sse2",
      "sse3",
      "sse4.1",
      "sse4.2",
      "ssse3",
      "vaes",
      "vpclmulqdq",
      "xsave",
      // tier-set: ice-lake end
    )
  };
}

/// Whether this build is compiled with every listed target feature.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
macro_rules! compiled {
  ($($feature:tt),+ $(,)?) => {
    cfg!(all($(target_feature = $feature),+))
  };
}

/// Whether the running CPU has every listed target feature, in the sense
/// `is_x86_feature_detected!` reports it.
#[cfg(all(feature = "std", target_arch = "x86_64", target_feature = "sse2"))]
macro_rules! detected {
  ($($feature:tt),+ $(,)?) => {
    true $(&& std::arch::is_x86_feature_detected!($feature))+
  };
}

/// [`Tier::baseline`]'s kind on x86_64: the compile-time features, lowered by
/// the CI cfgs. Each tier above SSE2 needs its whole set enabled.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
const fn baseline_kind() -> Kind {
  if cfg!(memspan_force_scalar) {
    Kind::Scalar
  } else if !cfg!(memspan_disable_avx512) && !cfg!(memspan_disable_avx2) && ice_lake!(compiled) {
    Kind::Avx512
  } else if !cfg!(memspan_disable_avx2) && x86_64_v3!(compiled) {
    Kind::Avx2
  } else if !cfg!(memspan_disable_sse2) {
    Kind::Sse2
  } else {
    Kind::Scalar
  }
}

/// [`Tier::baseline`]'s kind on 32-bit x86 built with SSE2.
#[cfg(all(target_arch = "x86", target_feature = "sse2"))]
#[inline]
const fn baseline_kind() -> Kind {
  if cfg!(memspan_force_scalar) || cfg!(memspan_disable_sse2) {
    Kind::Scalar
  } else {
    Kind::Sse2
  }
}

/// [`Tier::baseline`]'s kind on aarch64 built with NEON.
///
/// The NEON tier is little-endian only. Its kernels read each comparison mask
/// in little-endian lane order, so on `aarch64_be` the first match would come
/// from the wrong lane. A big-endian target runs the scalar tier, whose word
/// search reads words with `from_le_bytes` and is endian-independent.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
const fn baseline_kind() -> Kind {
  if cfg!(memspan_force_scalar) || cfg!(target_endian = "big") {
    Kind::Scalar
  } else {
    Kind::Neon
  }
}

/// [`Tier::baseline`]'s kind on wasm32 built with SIMD128.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
const fn baseline_kind() -> Kind {
  if cfg!(memspan_force_scalar) || cfg!(memspan_disable_simd128) {
    Kind::Scalar
  } else {
    Kind::Simd128
  }
}

/// [`Tier::baseline`]'s kind on every target without a SIMD tier.
#[cfg(not(any(
  all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
  ),
  all(target_arch = "aarch64", target_feature = "neon"),
  all(target_arch = "wasm32", target_feature = "simd128")
)))]
#[inline]
const fn baseline_kind() -> Kind {
  Kind::Scalar
}

/// [`Tier::current`]'s cache of [`detect_kind`]: a [`Kind`] code, or 0 before
/// the first call. Relaxed is enough: every thread computes the same kind, and
/// the cache only saves the work.
#[cfg(all(feature = "std", target_arch = "x86_64", target_feature = "sse2"))]
static DETECTED: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(0);

/// [`Tier::current`]'s first call: asks the CPU and caches the answer. Out of
/// line, so the inlined [`Tier::current`] is a load and a branch.
#[cfg(all(feature = "std", target_arch = "x86_64", target_feature = "sse2"))]
#[cold]
#[inline(never)]
fn detect_and_cache() -> Kind {
  let kind = detect_kind();
  DETECTED.store(kind.code(), core::sync::atomic::Ordering::Relaxed);
  kind
}

/// [`Tier::detect`]'s kind on x86_64: the CPU's features, lowered by the CI
/// cfgs. Each tier above SSE2 needs every feature of its set. A
/// `memspan_disable_avx2` also rules out AVX-512, whose tier proves the
/// x86-64-v3 set. A `memspan_disable_sse2` leaves the AVX2 and AVX-512 tiers
/// in place; their dispatchers then send inputs shorter than their own chunk
/// to the scalar path rather than to SSE2, so no SSE2 kernel runs at any tier.
#[cfg(all(feature = "std", target_arch = "x86_64", target_feature = "sse2"))]
fn detect_kind() -> Kind {
  if cfg!(memspan_force_scalar) {
    Kind::Scalar
  } else if !cfg!(memspan_disable_avx512) && !cfg!(memspan_disable_avx2) && ice_lake!(detected) {
    Kind::Avx512
  } else if !cfg!(memspan_disable_avx2) && x86_64_v3!(detected) {
    Kind::Avx2
  } else {
    // SSE2 is compile-time here: the 128-bit kernels exist only under
    // `target_feature = "sse2"`, so every CPU that runs this build has it.
    baseline_kind().at_most_sse2()
  }
}

/// [`Tier::detect`]'s kind everywhere else: the compile-time tier. Every
/// other SIMD tier this crate has is compiled in only when its feature is a
/// compile-time one.
#[cfg(all(
  feature = "std",
  not(all(target_arch = "x86_64", target_feature = "sse2"))
))]
fn detect_kind() -> Kind {
  baseline_kind()
}

#[cfg(all(feature = "std", target_arch = "x86_64", target_feature = "sse2"))]
impl Kind {
  /// This kind lowered to SSE2: for [`detect_kind`]'s last arm, where the CPU
  /// lacks the x86-64-v3 set at run time even if a CI cfg or an odd build
  /// claims it at compile time.
  const fn at_most_sse2(self) -> Kind {
    match self {
      Kind::Scalar => Kind::Scalar,
      Kind::Sse2 | Kind::Avx2 | Kind::Avx512 => Kind::Sse2,
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  /// Every `TierKind`, in declaration order.
  const ALL: [TierKind; 6] = [
    TierKind::Scalar,
    TierKind::Sse2,
    TierKind::Avx2,
    TierKind::Avx512,
    TierKind::Neon,
    TierKind::Simd128,
  ];

  /// Whether a tier of the row's kind proves every feature of the column's,
  /// written out by hand rather than computed from `features`: the oracle
  /// `at_most` is checked against.
  ///
  /// Columns and rows are in `ALL`'s order: Scalar, Sse2, Avx2, Avx512, Neon,
  /// Simd128.
  const IMPLIES: [[bool; 6]; 6] = [
    // Scalar proves nothing beyond scalar.
    [true, false, false, false, false, false],
    // Sse2.
    [true, true, false, false, false, false],
    // Avx2 (the x86-64-v3 set) proves SSE2 too.
    [true, true, true, false, false, false],
    // Avx512 (the Ice Lake set) proves the x86-64-v3 set and SSE2 too.
    [true, true, true, true, false, false],
    // Neon.
    [true, false, false, false, true, false],
    // Simd128.
    [true, false, false, false, false, true],
  ];

  fn index(kind: TierKind) -> usize {
    ALL.iter().position(|&k| k == kind).unwrap()
  }

  /// Every tier this build can hold.
  fn tiers() -> impl Iterator<Item = Tier> {
    ALL.into_iter().filter_map(Kind::from_tier_kind).map(Tier)
  }

  #[test]
  fn at_most_matches_the_implication_table() {
    let mut checked = 0usize;
    for tier in tiers() {
      for max in ALL {
        let expected = if IMPLIES[index(tier.kind())][index(max)] {
          max
        } else {
          tier.kind()
        };
        assert_eq!(
          tier.at_most(max).kind(),
          expected,
          "{tier:?} at most {max:?}"
        );
        checked += 1;
      }
    }
    // Scalar is in every build, so at least its six pairs ran.
    assert!(checked >= ALL.len(), "checked {checked} pairs");
  }

  #[test]
  fn at_most_never_raises_a_tier() {
    for tier in tiers() {
      for max in ALL {
        let lowered = tier.at_most(max).kind();
        assert!(
          IMPLIES[index(tier.kind())][index(lowered)],
          "{tier:?} at most {max:?} gave {lowered:?}, which {tier:?} does not prove"
        );
      }
    }
  }

  #[test]
  fn scalar_is_scalar() {
    assert_eq!(Tier::scalar().kind(), TierKind::Scalar);
  }

  #[test]
  fn every_kind_names_itself() {
    for tier in tiers() {
      assert_eq!(Kind::from_tier_kind(tier.kind()), Some(tier.select()));
    }
  }

  #[cfg(all(feature = "std", target_arch = "x86_64", target_feature = "sse2"))]
  #[test]
  fn the_cache_code_round_trips_and_zero_is_empty() {
    assert_eq!(Kind::from_code(0), None);
    // A kind's bits without the flag, and a flagged set no kind has (the AVX2
    // bit without SSE2's), are not codes.
    assert_eq!(Kind::from_code(7), None);
    assert_eq!(Kind::from_code(VALID | X86_64_V3), None);
    for tier in tiers() {
      let code = tier.select().code();
      assert_ne!(code, 0);
      assert_eq!(Kind::from_code(code), Some(tier.select()));
    }
  }

  /// A tier's proof is its kind's features, for every tier this build holds
  /// and every lowering of it.
  #[test]
  fn every_tier_proves_its_features() {
    for tier in tiers() {
      assert_eq!(tier.proven(), Proven(features(tier.kind())), "{tier:?}");
      for max in ALL {
        let lowered = tier.at_most(max);
        assert_eq!(
          lowered.proven(),
          Proven(features(lowered.kind())),
          "{tier:?} at most {max:?}"
        );
      }
    }
  }

  /// The plain scans' tier source agrees with `Tier::current`. A test cannot
  /// arrange an empty cache, since any earlier call in the binary fills it, so
  /// this checks the filled one.
  #[test]
  fn proven_current_is_current_proven() {
    let current = Tier::current();
    assert_eq!(Proven::current(), current.proven());
    assert_eq!(Proven::current(), Tier::current().proven());
  }

  #[cfg(feature = "std")]
  #[test]
  fn detect_is_never_below_baseline_and_current_is_detect() {
    let baseline = Tier::baseline();
    let detected = Tier::detect();
    assert_eq!(
      detected.at_most(baseline.kind()),
      baseline,
      "detect {detected:?} does not cover baseline {baseline:?}"
    );
    assert_eq!(Tier::current(), detected);
    // Twice: the second call reads the cache.
    assert_eq!(Tier::current(), detected);
  }

  #[cfg(not(feature = "std"))]
  #[test]
  fn current_is_baseline_without_std() {
    assert_eq!(Tier::current(), Tier::baseline());
  }

  #[cfg(memspan_force_scalar)]
  #[test]
  fn forced_scalar_pins_every_safe_constructor() {
    assert_eq!(Tier::baseline().kind(), TierKind::Scalar);
    assert_eq!(Tier::current().kind(), TierKind::Scalar);
    #[cfg(feature = "std")]
    assert_eq!(Tier::detect().kind(), TierKind::Scalar);
  }

  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  #[test]
  fn the_assumed_tiers_are_what_they_name() {
    // SAFETY: the tiers are only compared, never handed to a scan.
    let (v3, ice_lake) = unsafe { (Tier::assume_x86_64_v3(), Tier::assume_ice_lake()) };
    assert_eq!(v3.kind(), TierKind::Avx2);
    assert_eq!(ice_lake.kind(), TierKind::Avx512);
  }
}
