// Each module is gated on its tier's target feature as well as its
// architecture. Its functions take and return vector types, which a build
// without that feature cannot pass: `x86_64-unknown-none` enables no SSE2 and
// `aarch64-unknown-none-softfloat` no NEON, and both use the scalar paths.

/// The NEON mask of a needle set, on aarch64 builds with NEON.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[cfg_attr(
  docsrs,
  doc(cfg(all(target_arch = "aarch64", target_feature = "neon")))
)]
pub mod aarch64;

/// The SSE2, AVX2 and AVX-512BW masks of a needle set, on x86 and x86_64
/// builds with SSE2.
#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[cfg_attr(
  docsrs,
  doc(cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
  )))
)]
pub mod x86;

/// The SIMD128 mask of a needle set, on wasm32 builds with `simd128`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[cfg_attr(
  docsrs,
  doc(cfg(all(target_arch = "wasm32", target_feature = "simd128")))
)]
pub mod wasm32;
