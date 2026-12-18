// ── aarch64 / NEON ──────────────────────────────────────────────────────────

/// NEON availability on aarch64 — std variant (runtime detection).
#[cfg(all(target_arch = "aarch64", feature = "std"))]
#[inline(always)]
pub fn neon_available() -> bool {
  if cfg!(memspan_force_scalar) {
    return false;
  }
  std::arch::is_aarch64_feature_detected!("neon")
}

/// NEON availability on aarch64 — no-std variant (compile-time).
#[cfg(all(target_arch = "aarch64", not(feature = "std")))]
#[inline(always)]
pub const fn neon_available() -> bool {
  !cfg!(memspan_force_scalar) && cfg!(target_feature = "neon")
}

// ── x86 / x86_64 ────────────────────────────────────────────────────────────

/// SSE2 availability — std variant (runtime detection).
///
/// SSE2 is what the 128-bit x86 kernels are compiled with. Every x86_64 CPU has
/// it, and so does every hosted x86_64 target's baseline.
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "std"))]
#[inline(always)]
pub fn sse2_available() -> bool {
  if cfg!(memspan_force_scalar) || cfg!(memspan_disable_sse2) {
    return false;
  }
  std::arch::is_x86_feature_detected!("sse2")
}

/// SSE2 availability — no-std variant (compile-time).
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), not(feature = "std")))]
#[inline(always)]
pub const fn sse2_available() -> bool {
  !cfg!(memspan_force_scalar) && !cfg!(memspan_disable_sse2) && cfg!(target_feature = "sse2")
}

/// AVX2 availability — std variant (runtime detection).
///
/// This answers a narrower question than the AVX2 tier: one feature, not the
/// tier's whole x86-64-v3 set, which [`Tier::detect`](crate::Tier::detect)
/// checks and [`Tier::assume_x86_64_v3`](crate::Tier::assume_x86_64_v3) asks
/// its caller to promise.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[inline(always)]
pub fn avx2_available() -> bool {
  if cfg!(memspan_force_scalar) || cfg!(memspan_disable_avx2) {
    return false;
  }
  std::arch::is_x86_feature_detected!("avx2")
}

/// AVX2 availability — no-std variant (compile-time).
///
/// This answers a narrower question than the AVX2 tier: one feature, not the
/// tier's whole x86-64-v3 set, which
/// [`Tier::assume_x86_64_v3`](crate::Tier::assume_x86_64_v3) asks its caller
/// to promise.
#[cfg(all(target_arch = "x86_64", not(feature = "std")))]
#[inline(always)]
pub const fn avx2_available() -> bool {
  !cfg!(memspan_force_scalar) && !cfg!(memspan_disable_avx2) && cfg!(target_feature = "avx2")
}

/// AVX-512BW availability — std variant (runtime detection).
///
/// AVX-512BW is required for 512-bit byte-level operations
/// (`_mm512_cmpeq_epi8_mask`, `_mm512_cmple_epu8_mask`, …). This answers a
/// narrower question than the AVX-512 tier: one feature, not the tier's whole
/// Ice Lake set, which [`Tier::detect`](crate::Tier::detect) checks and
/// [`Tier::assume_ice_lake`](crate::Tier::assume_ice_lake) asks its caller to
/// promise.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[inline(always)]
pub fn avx512bw_available() -> bool {
  if cfg!(memspan_force_scalar) || cfg!(memspan_disable_avx512) {
    return false;
  }
  std::arch::is_x86_feature_detected!("avx512bw")
}

/// AVX-512BW availability — no-std variant (compile-time).
///
/// This answers a narrower question than the AVX-512 tier: one feature, not
/// the tier's whole Ice Lake set, which
/// [`Tier::assume_ice_lake`](crate::Tier::assume_ice_lake) asks its caller to
/// promise.
#[cfg(all(target_arch = "x86_64", not(feature = "std")))]
#[inline(always)]
pub const fn avx512bw_available() -> bool {
  !cfg!(memspan_force_scalar) && !cfg!(memspan_disable_avx512) && cfg!(target_feature = "avx512bw")
}

// ── wasm32 / SIMD128 ─────────────────────────────────────────────────────────

/// WASM SIMD128 availability (compile-time only; WASM has no runtime CPUID).
#[cfg(target_arch = "wasm32")]
#[inline(always)]
pub const fn simd128_available() -> bool {
  !cfg!(memspan_force_scalar) && !cfg!(memspan_disable_simd128) && cfg!(target_feature = "simd128")
}
