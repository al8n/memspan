/// SIMD and vendor intrinsics module.
pub mod arch;

mod sealed {
  /// Makes [`Sealed`]'s methods uncallable outside the crate. A caller there
  /// can reach them through a `T: Needles` bound, but cannot name or build a
  /// `Seal`, so it cannot pass one: the methods stay implementation detail, not
  /// part of the public API.
  #[derive(Clone, Copy)]
  pub struct Seal(());

  /// The one [`Seal`], for the crate's own calls: `NeedleSet::of`, which every
  /// target builds, since the scalar tier's word search reads a needle set's
  /// bytes too.
  pub(crate) const SEAL: Seal = Seal(());

  /// Seals [`Needles`](super::Needles), and carries what the per-tier mask
  /// functions in [`super::arch`] and the scalar tier's word search read from a
  /// needle set, and what the dispatchers ask of its type.
  ///
  /// Every method is required, so a forwarding impl cannot forget one.
  pub trait Sealed {
    /// The needle bytes, in the order the set holds them.
    fn bytes(&self, seal: Seal) -> &[u8];

    /// Whether every non-ASCII byte (`0x80..=0xFF`) matches too.
    fn non_ascii(&self, seal: Seal) -> bool;

    /// Whether the set's size is fixed by its type: `true` for `u8` and
    /// `[u8; N]`, `false` for `[u8]`. A wrapper answers for the set it wraps.
    fn fixed_count(&self, seal: Seal) -> bool;

    /// Whether the dispatcher already checked the head bytes before entering
    /// the kernel. `true` for normal needle sets; `false` for
    /// [`super::UnprobedNeedles`].
    fn head_probed(&self, seal: Seal) -> bool;

    /// `Needles::tail_find`'s answer, for a kernel's probe.
    fn probe_find(&self, tail: &[u8], seal: Seal) -> Option<usize>;

    /// Inline 8-byte head probe run by the x86 dispatcher before SIMD tier
    /// dispatch (`None` for sets that do not probe inline).
    #[cfg(all(
      any(target_arch = "x86", target_arch = "x86_64"),
      target_feature = "sse2"
    ))]
    fn inline_head_probe(&self, input: &[u8], seal: Seal) -> Option<usize>;
  }

  impl<T> Sealed for &T
  where
    T: Sealed + ?Sized,
  {
    #[inline(always)]
    fn bytes(&self, seal: Seal) -> &[u8] {
      (**self).bytes(seal)
    }

    #[inline(always)]
    fn non_ascii(&self, seal: Seal) -> bool {
      (**self).non_ascii(seal)
    }

    #[inline(always)]
    fn fixed_count(&self, seal: Seal) -> bool {
      (**self).fixed_count(seal)
    }

    #[inline(always)]
    fn head_probed(&self, seal: Seal) -> bool {
      (**self).head_probed(seal)
    }

    #[inline(always)]
    fn probe_find(&self, tail: &[u8], seal: Seal) -> Option<usize> {
      (**self).probe_find(tail, seal)
    }

    #[cfg(all(
      any(target_arch = "x86", target_arch = "x86_64"),
      target_feature = "sse2"
    ))]
    #[inline(always)]
    fn inline_head_probe(&self, input: &[u8], seal: Seal) -> Option<usize> {
      (**self).inline_head_probe(input, seal)
    }
  }

  impl Sealed for u8 {
    #[inline(always)]
    fn bytes(&self, _: Seal) -> &[u8] {
      core::slice::from_ref(self)
    }

    #[inline(always)]
    fn non_ascii(&self, _: Seal) -> bool {
      false
    }

    #[inline(always)]
    fn fixed_count(&self, _: Seal) -> bool {
      true
    }

    #[inline(always)]
    fn head_probed(&self, _: Seal) -> bool {
      true
    }

    #[inline(always)]
    fn probe_find(&self, tail: &[u8], _: Seal) -> Option<usize> {
      super::probe_find1(tail, *self)
    }

    #[cfg(all(
      any(target_arch = "x86", target_arch = "x86_64"),
      target_feature = "sse2"
    ))]
    #[inline(always)]
    fn inline_head_probe(&self, _: &[u8], _: Seal) -> Option<usize> {
      None
    }
  }

  impl Sealed for [u8] {
    #[inline(always)]
    fn bytes(&self, _: Seal) -> &[u8] {
      self
    }

    #[inline(always)]
    fn non_ascii(&self, _: Seal) -> bool {
      false
    }

    #[inline(always)]
    fn fixed_count(&self, _: Seal) -> bool {
      false
    }

    #[inline(always)]
    fn head_probed(&self, _: Seal) -> bool {
      true
    }

    #[inline(always)]
    fn probe_find(&self, tail: &[u8], _: Seal) -> Option<usize> {
      match self {
        [] => None,
        [a] => super::probe_find1(tail, *a),
        [a, b] => super::probe_find2(tail, *a, *b),
        [a, b, c] => super::probe_find3(tail, *a, *b, *c),
        [a, b, c, d] => super::probe_find4(tail, *a, *b, *c, *d),
        [a, b, c, d, e] => super::probe_find5(tail, *a, *b, *c, *d, *e),
        [a, b, c, d, e, f] => super::probe_find6(tail, *a, *b, *c, *d, *e, *f),
        [a, b, c, d, e, f, g] => super::probe_find7(tail, *a, *b, *c, *d, *e, *f, *g),
        [a, b, c, d, e, f, g, h] => super::probe_find8(tail, *a, *b, *c, *d, *e, *f, *g, *h),
        needles => {
          for (idx, &byte) in tail.iter().enumerate() {
            if super::holds(needles, byte) {
              core::hint::cold_path();
              return Some(idx);
            }
          }
          None
        }
      }
    }

    #[cfg(all(
      any(target_arch = "x86", target_arch = "x86_64"),
      target_feature = "sse2"
    ))]
    #[inline(always)]
    fn inline_head_probe(&self, input: &[u8], _: Seal) -> Option<usize> {
      if self.len() <= 8
        && let Some(head) = input.first_chunk::<8>()
      {
        super::Needles::tail_find(self, head)
      } else {
        None
      }
    }
  }

  impl<const N: usize> Sealed for [u8; N] {
    #[inline(always)]
    fn bytes(&self, _: Seal) -> &[u8] {
      self
    }

    #[inline(always)]
    fn non_ascii(&self, _: Seal) -> bool {
      false
    }

    #[inline(always)]
    fn fixed_count(&self, _: Seal) -> bool {
      true
    }

    #[inline(always)]
    fn head_probed(&self, _: Seal) -> bool {
      true
    }

    #[inline(always)]
    fn probe_find(&self, tail: &[u8], _: Seal) -> Option<usize> {
      match self.as_slice() {
        [] => None,
        [a] => super::probe_find1(tail, *a),
        [a, b] => super::probe_find2(tail, *a, *b),
        [a, b, c] => super::probe_find3(tail, *a, *b, *c),
        [a, b, c, d] => super::probe_find4(tail, *a, *b, *c, *d),
        [a, b, c, d, e] => super::probe_find5(tail, *a, *b, *c, *d, *e),
        [a, b, c, d, e, f] => super::probe_find6(tail, *a, *b, *c, *d, *e, *f),
        [a, b, c, d, e, f, g] => super::probe_find7(tail, *a, *b, *c, *d, *e, *f, *g),
        [a, b, c, d, e, f, g, h] => super::probe_find8(tail, *a, *b, *c, *d, *e, *f, *g, *h),
        needles => {
          for (idx, &byte) in tail.iter().enumerate() {
            if super::holds(needles, byte) {
              core::hint::cold_path();
              return Some(idx);
            }
          }
          None
        }
      }
    }

    #[cfg(all(
      any(target_arch = "x86", target_arch = "x86_64"),
      target_feature = "sse2"
    ))]
    #[inline(always)]
    fn inline_head_probe(&self, input: &[u8], _: Seal) -> Option<usize> {
      if (2..=8).contains(&N)
        && input.len() > 64
        && let Some(head) = input.first_chunk::<8>()
      {
        crate::skip::swar::probe8_until(head, self)
      } else {
        None
      }
    }
  }
}

/// What the per-tier masks and the scalar tier's word search
/// (`skip::swar`) read from a needle set: its bytes and whether every non-ASCII
/// byte matches too. Built on every target, since the word search runs on every
/// target.
///
/// A kernel resolves it once, on entry, and hands it to the mask of every chunk.
/// For a concrete needle type the two reads inline to constants. For a `&dyn
/// Needles` they are two virtual calls per kernel call rather than per chunk.
#[derive(Clone, Copy)]
pub(crate) struct NeedleSet<'a> {
  bytes: &'a [u8],
  non_ascii: bool,
}

impl<'a> NeedleSet<'a> {
  /// Resolves `needles` once.
  #[inline(always)]
  pub(crate) fn of<Nd: Needles + ?Sized>(needles: &'a Nd) -> Self {
    Self {
      bytes: needles.bytes(sealed::SEAL),
      non_ascii: needles.non_ascii(sealed::SEAL),
    }
  }

  /// The needle bytes.
  #[inline(always)]
  pub(crate) const fn bytes(self) -> &'a [u8] {
    self.bytes
  }

  /// Whether every non-ASCII byte matches too.
  #[inline(always)]
  pub(crate) const fn non_ascii(self) -> bool {
    self.non_ascii
  }
}

/// Whether `needles`' size is fixed by its type (`Sealed::fixed_count`).
/// Used by x86_64 dispatchers to outline dynamic slice SSE2 arms and by
/// measured needle kernels to distinguish fixed-count sets from runtime slices.
#[cfg(any(
  all(target_arch = "aarch64", target_feature = "neon"),
  all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
  ),
))]
#[inline(always)]
pub(crate) fn fixed_count<Nd: Needles + ?Sized>(needles: &Nd) -> bool {
  needles.fixed_count(sealed::SEAL)
}

/// Whether the dispatcher already probed the head bytes (`Sealed::head_probed`).
#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
pub(crate) fn head_probed<Nd: Needles + ?Sized>(needles: &Nd) -> bool {
  needles.head_probed(sealed::SEAL)
}

/// Inline 8-byte head probe run by the x86 `skip_until` dispatcher.
#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
#[inline(always)]
pub(crate) fn inline_head_probe<Nd: Needles + ?Sized>(needles: &Nd, input: &[u8]) -> Option<usize> {
  needles.inline_head_probe(input, sealed::SEAL)
}

/// `needles.tail_find(tail)`, for a kernel's scalar probe: the same answer,
/// with each hit an unlikely branch (`Sealed::probe_find`).
#[cfg(any(
  all(target_arch = "aarch64", target_feature = "neon"),
  all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
  ),
  all(target_arch = "wasm32", target_feature = "simd128"),
))]
#[inline(always)]
pub(crate) fn probe_find<Nd: Needles + ?Sized>(needles: &Nd, tail: &[u8]) -> Option<usize> {
  needles.probe_find(tail, sealed::SEAL)
}

/// Whether `byte` is one of `needles`.
///
/// Eight needles at a time, as one `u64`: a needle equal to `byte` is a zero
/// byte of `word ^ splat`, and the has-zero-byte test below is exact for
/// whether one exists. A byte-at-a-time scan made sets of 52 to 63 needles up
/// to five times slower than core's `memchr`.
///
/// Not `<[u8]>::contains` itself: it reaches core's `memchr_aligned`, which is
/// not `#[inline]`, so a caller's link-time panic-freedom proof could not see
/// through it. This is inline and panic-free.
#[inline(always)]
#[allow(
  clippy::manual_contains,
  reason = "`<[u8]>::contains` reaches core's non-`#[inline]` `memchr_aligned`"
)]
fn holds(needles: &[u8], byte: u8) -> bool {
  const ONES: u64 = u64::from_ne_bytes([0x01; 8]);
  const HIGHS: u64 = u64::from_ne_bytes([0x80; 8]);
  let splat = ONES.wrapping_mul(u64::from(byte));
  let (words, rest) = needles.as_chunks::<8>();
  for word in words {
    // A zero byte of `x` is a needle equal to `byte`.
    let x = u64::from_ne_bytes(*word) ^ splat;
    if x.wrapping_sub(ONES) & !x & HIGHS != 0 {
      return true;
    }
  }
  rest.iter().any(|&needle| needle == byte)
}

macro_rules! tail_find_fixed {
  ($name:ident, $probe:ident, $($needle:ident),+) => {
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn $name(tail: &[u8], $($needle: u8),+) -> Option<usize> {
      for (idx, &byte) in tail.iter().enumerate() {
        if false $(|| byte == $needle)+ {
          return Some(idx);
        }
      }

      None
    }

    /// `$name` for a kernel's scalar probe: the same answer, with each hit an
    /// unlikely branch, so a miss falls through to the next compare whatever
    /// block order LLVM picks.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn $probe(tail: &[u8], $($needle: u8),+) -> Option<usize> {
      for (idx, &byte) in tail.iter().enumerate() {
        if false $(|| byte == $needle)+ {
          core::hint::cold_path();
          return Some(idx);
        }
      }

      None
    }
  };
}

tail_find_fixed!(tail_find1, probe_find1, a);
tail_find_fixed!(tail_find2, probe_find2, a, b);
tail_find_fixed!(tail_find3, probe_find3, a, b, c);
tail_find_fixed!(tail_find4, probe_find4, a, b, c, d);
tail_find_fixed!(tail_find5, probe_find5, a, b, c, d, e);
tail_find_fixed!(tail_find6, probe_find6, a, b, c, d, e, f);
tail_find_fixed!(tail_find7, probe_find7, a, b, c, d, e, f, g);
tail_find_fixed!(tail_find8, probe_find8, a, b, c, d, e, f, g, h);

macro_rules! prefix_len_fixed {
  ($name:ident, $($needle:ident),+) => {
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn $name(input: &[u8], $($needle: u8),+) -> usize {
      for (idx, &byte) in input.iter().enumerate() {
        if !(false $(|| byte == $needle)+) {
          return idx;
        }
      }

      input.len()
    }
  };
}

prefix_len_fixed!(prefix_len1, a);
prefix_len_fixed!(prefix_len2, a, b);
prefix_len_fixed!(prefix_len3, a, b, c);
prefix_len_fixed!(prefix_len4, a, b, c, d);
prefix_len_fixed!(prefix_len5, a, b, c, d, e);
prefix_len_fixed!(prefix_len6, a, b, c, d, e, f);
prefix_len_fixed!(prefix_len7, a, b, c, d, e, f, g);
prefix_len_fixed!(prefix_len8, a, b, c, d, e, f, g, h);

/// Needle types for SIMD-accelerated searching.
pub trait Needles: sealed::Sealed {
  /// Number of needles in this set.
  ///
  /// The dispatcher uses this to pick between the scalar path (for inputs
  /// shorter than one SIMD chunk) and the wider SIMD loop.
  fn needle_count(&self) -> usize;

  /// Whether the needles are empty (e.g., an empty slice).
  #[inline(always)]
  fn is_empty(&self) -> bool {
    self.needle_count() == 0
  }

  /// Find the first occurrence of any of the needles in `tail`, returning
  /// the index (relative to the start of `tail`) if found.
  ///
  /// This is the scalar path of [`crate::skip::skip_until`]. Calling it
  /// directly skips the tier check, and no vector kernel runs however long
  /// `tail` is. Prefer `skip_until`, unless every input is shorter than a
  /// vector.
  fn tail_find(&self, tail: &[u8]) -> Option<usize>;

  /// Returns the length of the longest prefix where every byte matches one of
  /// the needles.
  ///
  /// This is the scalar path of [`crate::skip::skip_while`]. Calling it
  /// directly skips the tier check, and no vector kernel runs however long
  /// `input` is. Prefer `skip_while`, unless every input is shorter than a
  /// vector.
  fn prefix_len(&self, input: &[u8]) -> usize;
}

impl<T> Needles for &T
where
  T: Needles + ?Sized,
{
  #[inline(always)]
  fn needle_count(&self) -> usize {
    (**self).needle_count()
  }

  #[inline(always)]
  fn tail_find(&self, tail: &[u8]) -> Option<usize> {
    (**self).tail_find(tail)
  }

  #[inline(always)]
  fn prefix_len(&self, input: &[u8]) -> usize {
    (**self).prefix_len(input)
  }
}

impl Needles for u8 {
  #[inline(always)]
  fn needle_count(&self) -> usize {
    1
  }

  #[inline(always)]
  fn tail_find(&self, tail: &[u8]) -> Option<usize> {
    tail_find1(tail, *self)
  }

  #[inline(always)]
  fn prefix_len(&self, input: &[u8]) -> usize {
    prefix_len1(input, *self)
  }
}

impl Needles for [u8] {
  #[inline(always)]
  fn needle_count(&self) -> usize {
    self.len()
  }

  #[inline(always)]
  fn tail_find(&self, tail: &[u8]) -> Option<usize> {
    match self {
      [] => None,
      [a] => tail_find1(tail, *a),
      [a, b] => tail_find2(tail, *a, *b),
      [a, b, c] => tail_find3(tail, *a, *b, *c),
      [a, b, c, d] => tail_find4(tail, *a, *b, *c, *d),
      [a, b, c, d, e] => tail_find5(tail, *a, *b, *c, *d, *e),
      [a, b, c, d, e, f] => tail_find6(tail, *a, *b, *c, *d, *e, *f),
      [a, b, c, d, e, f, g] => tail_find7(tail, *a, *b, *c, *d, *e, *f, *g),
      [a, b, c, d, e, f, g, h] => tail_find8(tail, *a, *b, *c, *d, *e, *f, *g, *h),
      _ => tail.iter().position(|&byte| holds(self, byte)),
    }
  }

  #[inline(always)]
  fn prefix_len(&self, input: &[u8]) -> usize {
    match self {
      [] => 0,
      [a] => prefix_len1(input, *a),
      [a, b] => prefix_len2(input, *a, *b),
      [a, b, c] => prefix_len3(input, *a, *b, *c),
      [a, b, c, d] => prefix_len4(input, *a, *b, *c, *d),
      [a, b, c, d, e] => prefix_len5(input, *a, *b, *c, *d, *e),
      [a, b, c, d, e, f] => prefix_len6(input, *a, *b, *c, *d, *e, *f),
      [a, b, c, d, e, f, g] => prefix_len7(input, *a, *b, *c, *d, *e, *f, *g),
      [a, b, c, d, e, f, g, h] => prefix_len8(input, *a, *b, *c, *d, *e, *f, *g, *h),
      _ => input
        .iter()
        .position(|&byte| !holds(self, byte))
        .unwrap_or(input.len()),
    }
  }
}

impl<const N: usize> Needles for [u8; N] {
  #[inline(always)]
  fn needle_count(&self) -> usize {
    N
  }

  #[inline(always)]
  fn tail_find(&self, tail: &[u8]) -> Option<usize> {
    match self.as_slice() {
      [] => None,
      [a] => tail_find1(tail, *a),
      [a, b] => tail_find2(tail, *a, *b),
      [a, b, c] => tail_find3(tail, *a, *b, *c),
      [a, b, c, d] => tail_find4(tail, *a, *b, *c, *d),
      [a, b, c, d, e] => tail_find5(tail, *a, *b, *c, *d, *e),
      [a, b, c, d, e, f] => tail_find6(tail, *a, *b, *c, *d, *e, *f),
      [a, b, c, d, e, f, g] => tail_find7(tail, *a, *b, *c, *d, *e, *f, *g),
      [a, b, c, d, e, f, g, h] => tail_find8(tail, *a, *b, *c, *d, *e, *f, *g, *h),
      _ => tail.iter().position(|&byte| holds(self, byte)),
    }
  }

  #[inline(always)]
  fn prefix_len(&self, input: &[u8]) -> usize {
    match self.as_slice() {
      [] => 0,
      [a] => prefix_len1(input, *a),
      [a, b] => prefix_len2(input, *a, *b),
      [a, b, c] => prefix_len3(input, *a, *b, *c),
      [a, b, c, d] => prefix_len4(input, *a, *b, *c, *d),
      [a, b, c, d, e] => prefix_len5(input, *a, *b, *c, *d, *e),
      [a, b, c, d, e, f] => prefix_len6(input, *a, *b, *c, *d, *e, *f),
      [a, b, c, d, e, f, g] => prefix_len7(input, *a, *b, *c, *d, *e, *f, *g),
      [a, b, c, d, e, f, g, h] => prefix_len8(input, *a, *b, *c, *d, *e, *f, *g, *h),
      _ => input
        .iter()
        .position(|&byte| !holds(self, byte))
        .unwrap_or(input.len()),
    }
  }
}

/// How much of a tail [`OrNonAscii`]'s `tail_find` hands the inner set's search
/// at a time.
const OR_NON_ASCII_WINDOW: usize = 64;

/// A needle set that also matches every non-ASCII byte (`0x80..=0xFF`).
///
/// This backs [`crate::skip::skip_until_or_non_ascii`]. Every backend's
/// `skip_until` reaches its needles only through [`Needles::tail_find`], its
/// probe's twin of it, and the per-tier mask functions in [`arch`]; the last
/// two read [`sealed::Sealed`]. So wrapping the caller's set here reuses the
/// dispatcher, the scalar probe, the vector loops and the overlap tails
/// unchanged: each mask is the inner mask OR'ed with a high-bit mask.
pub(crate) struct OrNonAscii<Nd>(pub(crate) Nd);

impl<Nd: Needles> sealed::Sealed for OrNonAscii<Nd> {
  #[inline(always)]
  fn bytes(&self, seal: sealed::Seal) -> &[u8] {
    self.0.bytes(seal)
  }

  #[inline(always)]
  fn non_ascii(&self, _: sealed::Seal) -> bool {
    true
  }

  #[inline(always)]
  fn fixed_count(&self, seal: sealed::Seal) -> bool {
    self.0.fixed_count(seal)
  }

  #[inline(always)]
  fn head_probed(&self, seal: sealed::Seal) -> bool {
    self.0.head_probed(seal)
  }

  #[inline(always)]
  fn probe_find(&self, tail: &[u8], seal: sealed::Seal) -> Option<usize> {
    // `tail_find`'s composition below for one window, over the inner set's
    // probe: a probe's head is at most one window long.
    let len = tail.len();
    let hit = self.0.probe_find(tail, seal);
    let limit = hit.unwrap_or(len);
    let end = crate::skip::prefix_len_ascii(tail.get(..limit).unwrap_or(tail));
    if end < limit { Some(end) } else { hit }
  }

  #[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
  ))]
  #[inline(always)]
  fn inline_head_probe(&self, input: &[u8], seal: sealed::Seal) -> Option<usize> {
    if !self.0.fixed_count(seal)
      && self.0.bytes(seal).len() <= 8
      && let Some(head) = input.first_chunk::<8>()
    {
      self.tail_find(head)
    } else {
      None
    }
  }
}

impl<Nd: Needles> Needles for OrNonAscii<Nd> {
  #[inline(always)]
  fn needle_count(&self) -> usize {
    // Only zero-ness changes an answer. `skip_until`, `skip_while` and
    // `find_last` in `src/skip/mod.rs` read this count (the first and last
    // return `None` at zero; `skip_while` sends a count of one or less to the
    // scalar `prefix_len`, which returns what the vector path would), and the
    // default `Needles::is_empty` compares it with zero. The `+ 1` counts the
    // non-ASCII class, so the count is never zero and an empty inner set still
    // reaches the non-ASCII search instead of returning `None` up front.
    self.0.needle_count() + 1
  }

  #[inline(always)]
  fn tail_find(&self, tail: &[u8]) -> Option<usize> {
    // Window by window, so that the work follows the distance to the answer.
    // The inner search reads on until a needle: handed all of `tail`, it walks
    // past every non-ASCII byte on the way, and a caller that resumes after
    // each one does quadratic work. Membership does not depend on position, so
    // the first window that holds a member holds the answer. A tail of at most
    // one window, such as a kernel's, is searched in one pass.
    //
    // In a window the composition is exact, inner needles first: a non-ASCII
    // byte before the first needle ends the ASCII prefix of `window[..limit]`
    // early and is the answer; otherwise nothing before that needle is
    // non-ASCII, so the answer is the needle, or nothing when there is neither.
    //
    // A hit is an index into `window`, so `limit <= window.len()` and `get`
    // always succeeds. It stands in for `&window[..limit]`, whose bounds check
    // the optimizer cannot remove when the inner set is opaque to it.
    for (index, window) in tail.chunks(OR_NON_ASCII_WINDOW).enumerate() {
      let hit = self.0.tail_find(window);
      let limit = hit.unwrap_or(window.len());
      let end = crate::skip::prefix_len_ascii(window.get(..limit).unwrap_or(window));
      let found = if end < limit { Some(end) } else { hit };
      if let Some(at) = found {
        return Some(index * OR_NON_ASCII_WINDOW + at);
      }
    }
    None
  }

  #[inline(always)]
  fn prefix_len(&self, input: &[u8]) -> usize {
    // Terminates: every iteration that does not return advances `i` by at least one.
    //
    // Each prefix length is at most what it was handed, so `i <= input.len()`
    // and `get` always succeeds. It stands in for `&input[i..]`, whose bounds
    // check the optimizer cannot remove when the inner set is opaque to it.
    let mut i = 0;
    loop {
      let a = self.0.prefix_len(input.get(i..).unwrap_or_default());
      i += a;
      let b = crate::skip::prefix_len_non_ascii(input.get(i..).unwrap_or_default());
      i += b;
      if a == 0 && b == 0 {
        return i;
      }
    }
  }
}

/// `Nd`, under a type of its own: the x86_64 needle dispatchers' cold slice
/// arm passes it, so the SSE2 kernel instance it reaches has no other caller
/// and stays inside `cold_run`. Every method forwards.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) struct ColdNeedles<Nd>(pub(crate) Nd);

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
impl<Nd: Needles> sealed::Sealed for ColdNeedles<Nd> {
  #[inline(always)]
  fn bytes(&self, seal: sealed::Seal) -> &[u8] {
    self.0.bytes(seal)
  }

  #[inline(always)]
  fn non_ascii(&self, seal: sealed::Seal) -> bool {
    self.0.non_ascii(seal)
  }

  #[inline(always)]
  fn fixed_count(&self, seal: sealed::Seal) -> bool {
    self.0.fixed_count(seal)
  }

  #[inline(always)]
  fn head_probed(&self, seal: sealed::Seal) -> bool {
    self.0.head_probed(seal)
  }

  #[inline(always)]
  fn probe_find(&self, tail: &[u8], seal: sealed::Seal) -> Option<usize> {
    self.0.probe_find(tail, seal)
  }

  #[inline(always)]
  fn inline_head_probe(&self, _: &[u8], _: sealed::Seal) -> Option<usize> {
    None
  }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
impl<Nd: Needles> Needles for ColdNeedles<Nd> {
  #[inline(always)]
  fn needle_count(&self) -> usize {
    self.0.needle_count()
  }

  #[inline(always)]
  fn tail_find(&self, tail: &[u8]) -> Option<usize> {
    self.0.tail_find(tail)
  }

  #[inline(always)]
  fn prefix_len(&self, input: &[u8]) -> usize {
    self.0.prefix_len(input)
  }
}

/// `Nd`, marked as not pre-probed by the outer dispatcher: scoped cold paths
/// pass it so the x86 kernels keep their full scalar probe.
#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
pub(crate) struct UnprobedNeedles<Nd>(pub(crate) Nd);

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
impl<Nd: Needles> sealed::Sealed for UnprobedNeedles<Nd> {
  #[inline(always)]
  fn bytes(&self, seal: sealed::Seal) -> &[u8] {
    self.0.bytes(seal)
  }

  #[inline(always)]
  fn non_ascii(&self, seal: sealed::Seal) -> bool {
    self.0.non_ascii(seal)
  }

  #[inline(always)]
  fn fixed_count(&self, seal: sealed::Seal) -> bool {
    self.0.fixed_count(seal)
  }

  #[inline(always)]
  fn head_probed(&self, _: sealed::Seal) -> bool {
    false
  }

  #[inline(always)]
  fn probe_find(&self, tail: &[u8], seal: sealed::Seal) -> Option<usize> {
    self.0.probe_find(tail, seal)
  }

  #[inline(always)]
  fn inline_head_probe(&self, _: &[u8], _: sealed::Seal) -> Option<usize> {
    None
  }
}

#[cfg(all(
  any(target_arch = "x86", target_arch = "x86_64"),
  target_feature = "sse2"
))]
impl<Nd: Needles> Needles for UnprobedNeedles<Nd> {
  #[inline(always)]
  fn needle_count(&self) -> usize {
    self.0.needle_count()
  }

  #[inline(always)]
  fn tail_find(&self, tail: &[u8]) -> Option<usize> {
    self.0.tail_find(tail)
  }

  #[inline(always)]
  fn prefix_len(&self, input: &[u8]) -> usize {
    self.0.prefix_len(input)
  }
}

#[cfg(test)]
mod tests {
  use core::cell::Cell;

  use super::*;

  /// Holds `OrNonAscii`'s scalar methods to the definition on every input of up
  /// to four bytes over one needle, one other ASCII byte and both ends of the
  /// non-ASCII range. `prefix_len` is on no public path, so nothing else checks
  /// it.
  fn check_scalar_methods<Nd: Needles>(needles: Nd, members: &[u8]) {
    const ALPHABET: [u8; 4] = [b'"', b'a', 0x80, 0xFF];
    let adapter = OrNonAscii(needles);
    let is_member = |b: &u8| *b >= 0x80 || members.contains(b);
    let mut buf = [0u8; 4];
    for len in 0..=buf.len() {
      for code in 0..ALPHABET.len().pow(len as u32) {
        let mut rest = code;
        for slot in &mut buf[..len] {
          *slot = ALPHABET[rest % ALPHABET.len()];
          rest /= ALPHABET.len();
        }
        let input = &buf[..len];
        assert_eq!(
          adapter.tail_find(input),
          input.iter().position(is_member),
          "tail_find({input:?}) with needles {members:?}"
        );
        assert_eq!(
          adapter.prefix_len(input),
          input.iter().position(|b| !is_member(b)).unwrap_or(len),
          "prefix_len({input:?}) with needles {members:?}"
        );
      }
    }
  }

  #[test]
  fn or_non_ascii_scalar_methods_match_the_definition() {
    check_scalar_methods([0u8; 0], &[]);
    check_scalar_methods(b'"', b"\"");
    check_scalar_methods(*b"\"\xC3", b"\"\xC3");
    let nine: &[u8] = b"()[]{}<>\"";
    check_scalar_methods(nine, nine);
  }

  /// A one-needle set that adds up the lengths of the tails its `tail_find` is
  /// handed.
  struct Counting<'a> {
    needle: u8,
    handed: &'a Cell<usize>,
  }

  impl sealed::Sealed for Counting<'_> {
    fn bytes(&self, _: sealed::Seal) -> &[u8] {
      core::slice::from_ref(&self.needle)
    }

    fn non_ascii(&self, _: sealed::Seal) -> bool {
      false
    }

    fn fixed_count(&self, _: sealed::Seal) -> bool {
      true
    }

    fn head_probed(&self, _: sealed::Seal) -> bool {
      true
    }

    fn probe_find(&self, tail: &[u8], _: sealed::Seal) -> Option<usize> {
      self.tail_find(tail)
    }

    #[cfg(all(
      any(target_arch = "x86", target_arch = "x86_64"),
      target_feature = "sse2"
    ))]
    fn inline_head_probe(&self, _: &[u8], _: sealed::Seal) -> Option<usize> {
      None
    }
  }

  impl Needles for Counting<'_> {
    fn needle_count(&self) -> usize {
      1
    }

    fn tail_find(&self, tail: &[u8]) -> Option<usize> {
      self.handed.set(self.handed.get() + tail.len());
      self.needle.tail_find(tail)
    }

    fn prefix_len(&self, input: &[u8]) -> usize {
      self.needle.prefix_len(input)
    }
  }

  /// A non-ASCII byte near the front of a long tail with no needle: the inner
  /// search must not be handed the rest of the tail to find that out.
  #[test]
  fn or_non_ascii_tail_find_stops_near_the_answer() {
    let handed = Cell::new(0);
    let adapter = OrNonAscii(Counting {
      needle: b'"',
      handed: &handed,
    });
    let mut input = [b'a'; 4096];
    input[2] = 0xC3;
    assert_eq!(adapter.tail_find(&input), Some(2));
    assert!(
      (1..=128).contains(&handed.get()),
      "the inner search was handed {} bytes",
      handed.get()
    );
  }

  /// `tail_find` as one pass over the whole tail: the inner search, then the
  /// ASCII check up to its hit. Right, and quadratic under a caller's loop.
  fn one_pass_tail_find<Nd: Needles>(needles: &Nd, tail: &[u8]) -> Option<usize> {
    let hit = needles.tail_find(tail);
    let limit = hit.unwrap_or(tail.len());
    let end = crate::skip::prefix_len_ascii(&tail[..limit]);
    if end < limit { Some(end) } else { hit }
  }

  /// The windowed search answers as the one pass does with a needle, a
  /// non-ASCII byte, both or neither around the first two window edges, in
  /// either order, on tails that end around those edges too.
  #[test]
  fn or_non_ascii_tail_find_agrees_across_the_window_edges() {
    const PLACES: [usize; 10] = [62, 63, 64, 65, 66, 126, 127, 128, 129, 130];
    const LENS: [usize; 7] = [63, 64, 65, 127, 128, 129, 200];
    let needles = *b"\"\\\r\n";
    let adapter = OrNonAscii(needles);
    let places = || PLACES.into_iter().map(Some).chain([None]);
    let mut checked = 0;
    for needle_at in places() {
      for non_ascii_at in places() {
        let mut input = [b'a'; 200];
        if let Some(at) = needle_at {
          input[at] = b'"';
        }
        if let Some(at) = non_ascii_at {
          input[at] = 0xC3;
        }
        for len in LENS {
          let tail = &input[..len];
          assert_eq!(
            adapter.tail_find(tail),
            one_pass_tail_find(&needles, tail),
            "needle at {needle_at:?}, non-ASCII byte at {non_ascii_at:?}, len {len}"
          );
          checked += 1;
        }
      }
    }
    assert_eq!(checked, 11 * 11 * LENS.len());
  }

  /// The needle bytes the sets below are cut from.
  const SET: [u8; 9] = *b"\n,;:|#@!?";

  /// One xorshift64 step, for the seeded inputs.
  fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
  }

  /// Holds `probe_find` to `tail_find`, and `fixed_count` to `fixed`, for
  /// `needles`. The inputs are every input of up to four bytes (two under
  /// miri) over the set's needle bytes, one other ASCII byte and both ends of
  /// the non-ASCII range; and seeded runs of 16, 32 and 64 lowercase letters,
  /// as they are and with the set's first or last needle, or `0xFF`, planted
  /// at a seeded position. Returns how many inputs it checked. It allocates
  /// nothing, so it runs without `std` and `alloc` too.
  fn check_probe<Nd: Needles + ?Sized>(needles: &Nd, what: &str, fixed: bool) -> usize {
    let seal = sealed::SEAL;
    let bytes = needles.bytes(seal);
    assert_eq!(
      needles.fixed_count(seal),
      fixed,
      "fixed_count of {what} {bytes:?}"
    );
    let mut checked = 0;

    let mut letters = [0u8; SET.len() + 3];
    let alphabet = &mut letters[..bytes.len() + 3];
    alphabet[..bytes.len()].copy_from_slice(bytes);
    alphabet[bytes.len()..].copy_from_slice(&[b'a', 0x80, 0xFF]);
    let alphabet = &*alphabet;
    let mut buf = [0u8; 4];
    for len in 0..=if cfg!(miri) { 2 } else { buf.len() } {
      for code in 0..alphabet.len().pow(len as u32) {
        let mut rest = code;
        for slot in &mut buf[..len] {
          *slot = alphabet[rest % alphabet.len()];
          rest /= alphabet.len();
        }
        let input = &buf[..len];
        assert_eq!(
          needles.probe_find(input, seal),
          needles.tail_find(input),
          "{what} {bytes:?} over {input:?}"
        );
        checked += 1;
      }
    }

    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let plants = [
      bytes.first().copied(),
      bytes.last().copied(),
      Some(0xFF),
      None,
    ];
    let mut run = [0u8; 64];
    for len in [16, 32, 64] {
      for _ in 0..if cfg!(miri) { 1 } else { 8 } {
        let input = &mut run[..len];
        for byte in input.iter_mut() {
          *byte = b'a' + (next(&mut state) % 26) as u8;
        }
        let at = (next(&mut state) % len as u64) as usize;
        for plant in plants {
          let letter = input[at];
          if let Some(byte) = plant {
            input[at] = byte;
          }
          assert_eq!(
            needles.probe_find(input, seal),
            needles.tail_find(input),
            "{what} {bytes:?} over {input:?}"
          );
          input[at] = letter;
          checked += 1;
        }
      }
    }
    checked
  }

  /// A kernel's probe answers as `tail_find` does, for every needle type: `u8`,
  /// arrays and slices of 0 to 9 needles, each also behind `&dyn Needles`,
  /// `OrNonAscii` over three of them and, on x86_64, `ColdNeedles` over a
  /// slice and an array.
  #[test]
  fn probe_find_is_tail_find() {
    let mut checked = check_probe(&SET[0], "u8", true);
    checked += check_probe(&SET[0] as &dyn Needles, "&dyn over u8", true);

    macro_rules! arrays {
      ($($n:literal)*) => {$(
        let array: [u8; $n] = SET[..$n].try_into().unwrap();
        checked += check_probe(&array, "[u8; N]", true);
        checked += check_probe(&array as &dyn Needles, "&dyn over [u8; N]", true);
      )*};
    }
    arrays!(0 1 2 3 4 5 6 7 8 9);

    for n in 0..=SET.len() {
      let slice: &[u8] = &SET[..n];
      checked += check_probe(slice, "[u8]", false);
      checked += check_probe(&slice, "&[u8]", false);
      checked += check_probe(&slice as &dyn Needles, "&dyn over &[u8]", false);
    }

    let pair: [u8; 2] = SET[..2].try_into().unwrap();
    let nine: &[u8] = &SET;
    checked += check_probe(&OrNonAscii(SET[0]), "OrNonAscii over u8", true);
    checked += check_probe(&OrNonAscii(pair), "OrNonAscii over [u8; 2]", true);
    checked += check_probe(&OrNonAscii(nine), "OrNonAscii over &[u8]", false);

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
      let five: [u8; 5] = SET[..5].try_into().unwrap();
      checked += check_probe(&ColdNeedles(nine), "ColdNeedles over &[u8]", false);
      checked += check_probe(&ColdNeedles(five), "ColdNeedles over [u8; 5]", true);
    }

    assert!(checked > 0, "the sweep checked nothing");
  }
}
