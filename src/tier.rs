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
/// **The invariant.** A tier of kind K proves every target feature that any
/// kernel of kind K or below is compiled with, in the sense Rust's own model
/// uses. The features a kernel names in its `#[target_feature]` attribute are
/// detected at run time (`is_x86_feature_detected!`) or enabled at compile
/// time. The features rustc lists as implied by a named one (AVX-512BW
/// implies FMA and F16C, for instance) are taken to follow from it. That is
/// Rust's own pattern: a function compiled with `avx512bw` enabled is called
/// once `is_x86_feature_detected!("avx512bw")` is true, though that detection
/// reads only the feature's own bit.
///
/// A dispatcher may therefore run any kernel at or below its tier. The
/// length-gated dispatchers rely on this: they hand an input too short for
/// their own chunk to the tier below, so an AVX-512 `skip_until` gives a
/// 40-byte input to the AVX2 kernel. `count_matches` and `find_last` run
/// their own tier's kernel at every length.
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
  /// The AVX2 (256-bit) kernels, on x86_64.
  Avx2,
  /// The AVX-512 (512-bit) kernels, on x86_64 CPUs of the Ice Lake class.
  Avx512,
  /// The NEON (128-bit) kernels, on little-endian aarch64.
  Neon,
  /// The SIMD128 kernels, on wasm32.
  Simd128,
}

/// The tiers this build has kernels for. A variant exists only on the targets
/// whose kernels it selects, so a dispatcher's `match` names exactly the
/// kernels it can run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
  Scalar,
  #[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
  ))]
  Sse2,
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  Avx2,
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  Avx512,
  #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
  Neon,
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  Simd128,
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

  /// A nonzero code for the detection cache, where 0 means "not detected yet".
  /// The cache exists only where detection runs at run time.
  #[cfg(all(feature = "std", target_arch = "x86_64", target_feature = "sse2"))]
  const fn code(self) -> u8 {
    match self.tier_kind() {
      TierKind::Scalar => 1,
      TierKind::Sse2 => 2,
      TierKind::Avx2 => 3,
      TierKind::Avx512 => 4,
      TierKind::Neon => 5,
      TierKind::Simd128 => 6,
    }
  }

  /// The kind [`code`](Self::code) gave `code`, or `None` for 0 or any code
  /// this build never stores.
  #[cfg(all(feature = "std", target_arch = "x86_64", target_feature = "sse2"))]
  #[inline]
  const fn from_code(code: u8) -> Option<Kind> {
    let kind = match code {
      1 => TierKind::Scalar,
      2 => TierKind::Sse2,
      3 => TierKind::Avx2,
      4 => TierKind::Avx512,
      5 => TierKind::Neon,
      6 => TierKind::Simd128,
      _ => return None,
    };
    Kind::from_tier_kind(kind)
  }
}

// The features each kind proves, as bits: what `at_most` compares. One bit
// stands for the whole Ice Lake set, because the AVX-512 tier needs all of it.
const SSE2: u8 = 1;
const AVX2: u8 = 1 << 1;
const AVX512_ICE_LAKE: u8 = 1 << 2;
const NEON: u8 = 1 << 3;
const SIMD128: u8 = 1 << 4;

/// The features a tier of kind `kind` proves.
#[inline]
const fn features(kind: TierKind) -> u8 {
  match kind {
    TierKind::Scalar => 0,
    TierKind::Sse2 => SSE2,
    TierKind::Avx2 => SSE2 | AVX2,
    TierKind::Avx512 => SSE2 | AVX2 | AVX512_ICE_LAKE,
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
  /// Never lower than [`baseline`](Self::baseline). On x86_64, the AVX-512
  /// tier needs the Ice Lake class: AVX2, AVX-512F, AVX-512BW and
  /// AVX-512VBMI2. Earlier AVX-512 parts, which lower their clock under
  /// 512-bit work (Skylake-SP, Cascade Lake), get the AVX2 tier.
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

  /// The AVX2 tier, without asking the CPU.
  ///
  /// # Safety
  ///
  /// Every CPU that runs a scan given this tier can use AVX2: it reports the
  /// feature and its operating system has enabled the AVX register state, which
  /// is what `is_x86_feature_detected!("avx2")` checks. (SSE2 this build already
  /// requires.) Calling a scan without that is undefined behaviour.
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  #[cfg_attr(docsrs, doc(cfg(all(target_arch = "x86_64", target_feature = "sse2"))))]
  pub const unsafe fn assume_avx2() -> Tier {
    Tier(Kind::Avx2)
  }

  /// The AVX-512 tier, without asking the CPU.
  ///
  /// # Safety
  ///
  /// Every CPU that runs a scan given this tier can use AVX2, AVX-512F,
  /// AVX-512BW and AVX-512VBMI2, in the sense `is_x86_feature_detected!` checks
  /// (the CPU reports each and the OS has enabled its register state): the Ice
  /// Lake set `Tier::detect` asks for. The
  /// AVX-512 kernels may use any feature of that set. Calling a scan without
  /// one of them is undefined behaviour.
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  #[cfg_attr(docsrs, doc(cfg(all(target_arch = "x86_64", target_feature = "sse2"))))]
  pub const unsafe fn assume_avx512() -> Tier {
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

  /// The kind the dispatchers match on. Only the targets with a SIMD tier
  /// dispatch, so elsewhere only the tests call it.
  #[cfg_attr(
    not(any(
      all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "sse2"
      ),
      all(target_arch = "aarch64", target_feature = "neon"),
      all(target_arch = "wasm32", target_feature = "simd128")
    )),
    allow(dead_code)
  )]
  #[inline(always)]
  pub(crate) const fn select(self) -> Kind {
    self.0
  }
}

/// [`Tier::baseline`]'s kind on x86_64: the compile-time features, lowered by
/// the CI cfgs.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
const fn baseline_kind() -> Kind {
  if cfg!(memspan_force_scalar) {
    Kind::Scalar
  } else if !cfg!(memspan_disable_avx512)
    && !cfg!(memspan_disable_avx2)
    && cfg!(all(
      target_feature = "avx2",
      target_feature = "avx512f",
      target_feature = "avx512bw",
      target_feature = "avx512vbmi2"
    ))
  {
    Kind::Avx512
  } else if !cfg!(memspan_disable_avx2) && cfg!(target_feature = "avx2") {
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
/// cfgs. A `memspan_disable_avx2` also rules out AVX-512, whose tier proves
/// AVX2. A `memspan_disable_sse2` leaves the AVX2 and AVX-512 tiers in place;
/// their dispatchers then send inputs shorter than their own chunk to the
/// scalar path rather than to SSE2, so no SSE2 kernel runs at any tier.
#[cfg(all(feature = "std", target_arch = "x86_64", target_feature = "sse2"))]
fn detect_kind() -> Kind {
  if cfg!(memspan_force_scalar) {
    Kind::Scalar
  } else if !cfg!(memspan_disable_avx512)
    && !cfg!(memspan_disable_avx2)
    && std::arch::is_x86_feature_detected!("avx2")
    && std::arch::is_x86_feature_detected!("avx512f")
    && std::arch::is_x86_feature_detected!("avx512bw")
    && std::arch::is_x86_feature_detected!("avx512vbmi2")
  {
    Kind::Avx512
  } else if !cfg!(memspan_disable_avx2) && std::arch::is_x86_feature_detected!("avx2") {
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
  /// lacks AVX2 at run time even if a CI cfg or an odd build claims it at
  /// compile time.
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
    // Avx2 proves SSE2 too.
    [true, true, true, false, false, false],
    // Avx512 (the Ice Lake set) proves AVX2 and SSE2 too.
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
    assert_eq!(Kind::from_code(7), None);
    for tier in tiers() {
      let code = tier.select().code();
      assert_ne!(code, 0);
      assert_eq!(Kind::from_code(code), Some(tier.select()));
    }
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
    let (avx2, avx512) = unsafe { (Tier::assume_avx2(), Tier::assume_avx512()) };
    assert_eq!(avx2.kind(), TierKind::Avx2);
    assert_eq!(avx512.kind(), TierKind::Avx512);
  }
}
