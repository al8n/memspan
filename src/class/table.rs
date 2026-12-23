//! Total nibble-table representation and 256-bit scalar bitmap for any [`Class`].
//!
//! Every [`Class`] compiles at const time into a [`ByteTable`]:
//!
//! - [`TableForm::Rectangles`] when the class has at most 8 distinct non-empty
//!   high-nibble rows (`byte >> 4`). Each distinct row pattern gets one bit
//!   `k in 0..8`; `hi[r]` holds `1 << k` (or `0` for an empty row), and `lo[c]`
//!   holds bit `k` iff column `c` belongs to row pattern `k`. Membership is
//!   `lo[b & 0x0F] & hi[b >> 4] != 0`. RFC 9110 `tchar` (6 distinct rows) and
//!   `field-content` (3 distinct rows) both fit `Rectangles`.
//! - [`TableForm::Universal`] otherwise (9 to 16 distinct non-empty rows).
//!   `lo[c]` holds the membership bits for rows `0..8` at column `c`, and
//!   `hi[c]` holds the membership bits for rows `8..16` at column `c`.
//!   Membership is `(if b < 0x80 { lo } else { hi })[b & 0x0F] & (1 << ((b >> 4) & 7)) != 0`.
//!
//! The same const pass populates `bits: [u8; 32]`, a 256-bit membership bitmap
//! used by [`class_contains`] for scalar paths (short inputs, probes, cold
//! arms, and the scalar / SSE2 tiers) when `class_cost >= SCALAR_TABLE_MIN`.

use crate::{Class, ClassSpec};

/// Which SIMD nibble-lookup form a [`ByteTable`] uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TableForm {
  /// At most 8 distinct non-empty high-nibble rows:
  /// `lo[b & 0x0F] & hi[b >> 4] != 0`.
  Rectangles,
  /// 9 to 16 distinct non-empty high-nibble rows:
  /// `(if b < 0x80 { lo } else { hi })[b & 0x0F] & (1 << ((b >> 4) & 7)) != 0`.
  Universal,
}

/// Compile-time nibble tables and 256-bit scalar bitmap for a [`Class`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ByteTable {
  /// Lookup form chosen at const time from the distinct non-empty row count.
  pub(crate) form: TableForm,
  /// Low-nibble table (`Rectangles`) or rows `0..8` column-bit table (`Universal`).
  pub(crate) lo: [u8; 16],
  /// High-nibble table (`Rectangles`) or rows `8..16` column-bit table (`Universal`).
  pub(crate) hi: [u8; 16],
  /// 256-bit scalar membership bitmap: bit `b & 7` of `bits[b >> 3]` is set iff
  /// `b` is in the class.
  pub(crate) bits: [u8; 32],
  /// True iff high-nibble rows `8..=15` (`0x80..=0xFF`) are all empty.
  ///
  /// Under `Rectangles` on x86, `pshufb(lo, x)` zeroes lanes with bit 7 set
  /// and ignores bits `4..=6`, so when `ascii_only` is true the `lo` lookup
  /// can index directly with `x` and skip `x & 0x0F`.
  pub(crate) ascii_only: bool,
}

/// Bit-select table for [`TableForm::Universal`]: entry `i` is `1 << (i & 7)`.
#[cfg(any(
  all(target_arch = "aarch64", target_feature = "neon"),
  all(target_arch = "x86_64", target_feature = "sse2"),
  all(target_arch = "wasm32", target_feature = "simd128"),
))]
pub(crate) const UNIVERSAL_BIT_MASK: [u8; 16] =
  [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

/// 256-bit replicated [`UNIVERSAL_BIT_MASK`] for AVX2 table loads.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) const UNIVERSAL_BIT_MASK_32: [u8; 32] = broadcast_32(UNIVERSAL_BIT_MASK);

/// 512-bit replicated [`UNIVERSAL_BIT_MASK`] for AVX-512 table loads.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) const UNIVERSAL_BIT_MASK_64: [u8; 64] = broadcast_64(UNIVERSAL_BIT_MASK);

/// Replicates a 16-byte nibble table across both 128-bit lanes of a 256-bit
/// AVX2 vector at compile time.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) const fn broadcast_32(t: [u8; 16]) -> [u8; 32] {
  let mut out = [0u8; 32];
  let mut i = 0;
  while i < 16 {
    out[i] = t[i];
    out[i + 16] = t[i];
    i += 1;
  }
  out
}

/// Replicates a 16-byte nibble table across all four 128-bit lanes of a
/// 512-bit AVX-512 vector at compile time.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) const fn broadcast_64(t: [u8; 16]) -> [u8; 64] {
  let mut out = [0u8; 64];
  let mut i = 0;
  while i < 16 {
    out[i] = t[i];
    out[i + 16] = t[i];
    out[i + 32] = t[i];
    out[i + 48] = t[i];
    i += 1;
  }
  out
}

impl ByteTable {
  /// Builds the total nibble table from `class`'s by-value 256-bit bitmap in
  /// fixed O(1) const-evaluation time without rereading borrowed slices.
  pub(crate) const fn new(class: &Class) -> ByteTable {
    let table = Self::from_bits(*class.bits());
    table.prove();
    table
  }

  /// Stops the build unless the nibble tables, as the kernels read them, answer
  /// as the bitmap does for each of the 256 bytes.
  ///
  /// The bitmap stands for the class here. A walk over the class's own parts
  /// for each byte would take a build with thousands of them past rustc's limit
  /// for constant evaluation.
  const fn prove(&self) {
    let mut b = 0usize;
    while b < 256 {
      let (column, row) = (b & 0x0F, b >> 4);
      let nibbles = match self.form {
        TableForm::Rectangles => self.lo[column] & self.hi[row],
        TableForm::Universal if b < 0x80 => self.lo[column] & (1 << row),
        TableForm::Universal => self.hi[column] & (1 << (row - 8)),
      };
      let member = self.contains(b as u8);
      assert!(
        (nibbles != 0) == member,
        "a class's nibble tables differ from its bitmap"
      );
      assert!(
        !(self.ascii_only && member && b >= 0x80),
        "a class marked ASCII has another byte"
      );
      b += 1;
    }
  }

  /// Derives the nibble tables from a 256-bit membership bitmap in O(1) steps.
  const fn from_bits(bits: [u8; 32]) -> ByteTable {
    let mut rows = [0u16; 16];
    let mut r = 0usize;
    while r < 16 {
      rows[r] = u16::from_le_bytes([bits[2 * r], bits[2 * r + 1]]);
      r += 1;
    }

    let ascii_only =
      (rows[8] | rows[9] | rows[10] | rows[11] | rows[12] | rows[13] | rows[14] | rows[15]) == 0;

    let mut distinct = [0u16; 8];
    let mut distinct_count = 0usize;
    let mut row_slot = [0u8; 16];
    let mut fits_rectangles = true;

    let mut r = 0usize;
    while r < 16 {
      let pat = rows[r];
      if pat != 0 {
        let mut found = 0usize;
        let mut k = 0usize;
        while k < distinct_count {
          if distinct[k] == pat {
            found = k + 1;
            break;
          }
          k += 1;
        }
        if found != 0 {
          row_slot[r] = found as u8;
        } else if distinct_count < 8 {
          distinct[distinct_count] = pat;
          distinct_count += 1;
          row_slot[r] = distinct_count as u8;
        } else {
          fits_rectangles = false;
          break;
        }
      }
      r += 1;
    }

    let mut lo = [0u8; 16];
    let mut hi = [0u8; 16];

    if fits_rectangles {
      let mut r = 0usize;
      while r < 16 {
        let slot = row_slot[r];
        if slot != 0 {
          hi[r] = 1u8 << (slot - 1);
        }
        r += 1;
      }
      let mut k = 0usize;
      while k < distinct_count {
        let pat = distinct[k];
        let bit = 1u8 << k;
        let mut c = 0usize;
        while c < 16 {
          if (pat & (1u16 << c)) != 0 {
            lo[c] |= bit;
          }
          c += 1;
        }
        k += 1;
      }
      ByteTable {
        form: TableForm::Rectangles,
        lo,
        hi,
        bits,
        ascii_only,
      }
    } else {
      let mut c = 0usize;
      while c < 16 {
        let col_bit = 1u16 << c;
        let mut lo_mask = 0u8;
        let mut r = 0usize;
        while r < 8 {
          if (rows[r] & col_bit) != 0 {
            lo_mask |= 1u8 << r;
          }
          r += 1;
        }
        let mut hi_mask = 0u8;
        let mut r = 8usize;
        while r < 16 {
          if (rows[r] & col_bit) != 0 {
            hi_mask |= 1u8 << (r - 8);
          }
          r += 1;
        }
        lo[c] = lo_mask;
        hi[c] = hi_mask;
        c += 1;
      }
      ByteTable {
        form: TableForm::Universal,
        lo,
        hi,
        bits,
        ascii_only,
      }
    }
  }

  /// Scalar membership check from the 256-bit bitmap.
  #[inline(always)]
  pub(crate) const fn contains(&self, byte: u8) -> bool {
    (self.bits[(byte >> 3) as usize] & (1u8 << (byte & 7))) != 0
  }

  /// Whether a backend with bars `(min_rect, min_univ)` selects the nibble-table
  /// path over direct compares for a class of cost `cost`. A bar of
  /// `usize::MAX` explicitly disables tables for every class regardless of cost.
  #[cfg(any(
    test,
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "wasm32", target_feature = "simd128"),
  ))]
  #[inline(always)]
  pub(crate) const fn use_table(&self, cost: usize, min_rect: usize, min_univ: usize) -> bool {
    let min = match self.form {
      TableForm::Rectangles => min_rect,
      TableForm::Universal => min_univ,
    };
    min != usize::MAX && cost >= min
  }
}

/// Cost heuristic for choosing nibble-table lookups over direct compares:
/// each single byte costs 1, each range costs 2.
#[inline(always)]
pub(crate) const fn class_cost(class: &Class) -> usize {
  class
    .bytes()
    .len()
    .saturating_add(class.ranges().len().saturating_mul(2))
}

/// Compile-time table and cost associated constants for every [`ClassSpec`].
pub(crate) trait ClassTable: ClassSpec {
  const COST: usize = class_cost(&Self::CLASS);
  const TABLE: ByteTable = ByteTable::new(&Self::CLASS);
  const TABLE_REF: &'static ByteTable = &Self::TABLE;
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  const LO_32: [u8; 32] = broadcast_32(Self::TABLE.lo);
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  const HI_32: [u8; 32] = broadcast_32(Self::TABLE.hi);
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  const LO_64: [u8; 64] = broadcast_64(Self::TABLE.lo);
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  const HI_64: [u8; 64] = broadcast_64(Self::TABLE.hi);
}

impl<C: ClassSpec> ClassTable for C {}

/// Crate-wide scalar bitmap threshold. Classes with `class_cost >= SCALAR_TABLE_MIN`
/// test membership via the 256-bit bitmap in [`class_contains`] instead of walking
/// `Class::contains`'s branch list.
///
/// The bar is 5, measured across seven CPU models (Neoverse-N2, Apple M1, EPYC
/// 7763, EPYC 9V74, EPYC 9V45, Xeon 8573C, Xeon 6975P-C;
/// `.github/workflows/exit-test.yml`): cost-3 and cost-4 classes
/// (`boundary_3b`, `boundary_4b`) lose 1.10x–1.25x on the bitmap, while cost-5
/// `FieldContent` and cost-21 `Tchar` (0.40x–0.50x at 16 B) win or hold parity.
pub(crate) const SCALAR_TABLE_MIN: usize = crate::skip::table_min(5);

const _: () = assert!(
  crate::skip::TABLE_MIN_OVERRIDE.is_some() || SCALAR_TABLE_MIN == 5,
  "SCALAR_TABLE_MIN is pinned at 5 by the measured threshold sweep (see doc comment)."
);

/// Single scalar membership function for every generic class scan (short inputs,
/// probes, cold arms, scalar tier, and SSE2 tier).
#[inline(always)]
pub(crate) fn class_contains<C: ClassSpec>(byte: u8) -> bool {
  if SCALAR_TABLE_MIN != usize::MAX && C::COST >= SCALAR_TABLE_MIN {
    C::TABLE_REF.contains(byte)
  } else {
    C::CLASS.contains(byte)
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::class::{FieldContent, Tchar};

  fn parts_contain(bytes: &[u8], ranges: &[(u8, u8)], byte: u8) -> bool {
    bytes.contains(&byte) || ranges.iter().any(|&(lo, hi)| (lo..=hi).contains(&byte))
  }

  fn eval_nibble_form(table: &ByteTable, byte: u8) -> bool {
    let lo_idx = (byte & 0x0F) as usize;
    let hi_idx = (byte >> 4) as usize;
    match table.form {
      TableForm::Rectangles => {
        // Also verify the x86 `ascii_only` shortcut when enabled.
        if table.ascii_only && byte >= 0x80 {
          assert_eq!(
            table.hi[hi_idx], 0,
            "ascii_only set with non-empty row {hi_idx}"
          );
        }
        (table.lo[lo_idx] & table.hi[hi_idx]) != 0
      }
      TableForm::Universal => {
        let col_bits = if byte < 0x80 {
          table.lo[lo_idx]
        } else {
          table.hi[lo_idx]
        };
        (col_bits & (1u8 << (hi_idx & 7))) != 0
      }
    }
  }

  fn check_spec<C: ClassSpec>(name: &str) {
    let table = ByteTable::new(&C::CLASS);
    let expected_ascii_only = (128u8..=255).all(|b| !C::CLASS.contains(b));
    assert_eq!(table.ascii_only, expected_ascii_only, "{name}: ascii_only");
    for byte in 0..=u8::MAX {
      let want = C::CLASS.contains(byte);
      assert_eq!(
        eval_nibble_form(&table, byte),
        want,
        "{name}: nibble form byte 0x{byte:02x}"
      );
      assert_eq!(
        table.contains(byte),
        want,
        "{name}: bitmap byte 0x{byte:02x}"
      );
      assert_eq!(
        class_contains::<C>(byte),
        want,
        "{name}: class_contains byte 0x{byte:02x}"
      );
    }
  }

  macro_rules! def_spec {
    ($name:ident, $bytes:expr, $ranges:expr) => {
      struct $name;
      impl ClassSpec for $name {
        const CLASS: Class = match Class::new($bytes, $ranges) {
          Some(class) => class,
          None => panic!("invalid range in test spec"),
        };
      }
    };
  }

  // The eight classes from `tests/tiers.rs`:
  def_spec!(BytesOnly, b" \t,;\"", &[]);
  def_spec!(RangesOnly, b"", &[(b'a', b'z'), (b'0', b'9')]);
  def_spec!(Mixed, b"_-", &[(b'a', b'z'), (b'A', b'Z')]);
  def_spec!(
    Overlapping,
    b"k",
    &[(b'a', b'm'), (b'h', b'z'), (b'j', b'p')]
  );
  def_spec!(LowEnd, b"", &[(0x00, 0x0F)]);
  def_spec!(HighEnd, b"", &[(0xF0, 0xFF)]);
  def_spec!(Empty, b"", &[]);
  def_spec!(Every, b"", &[(0x00, 0xFF)]);

  // Exactly 8 distinct non-empty high-nibble rows (rows 0..8, each with a
  // distinct single column `r`), and 9 distinct rows (rows 0..9).
  def_spec!(
    EightRows,
    &[0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77],
    &[]
  );
  def_spec!(
    NineRows,
    &[0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88],
    &[]
  );

  // Boundary classes: costs 3, 4, 4, 3, and the minimum-cost Universal class
  // (cost 8: 6 single bytes + 1 three-row range = 9 distinct non-empty rows;
  // any class of cost <= 7 has at most cost + 1 <= 8 distinct non-empty rows).
  def_spec!(ThreeBytes, b" \t\n", &[]);
  def_spec!(FourBytes, b" \t\r\n", &[]);
  def_spec!(TwoRanges, b"", &[(b'a', b'z'), (b'0', b'9')]);
  def_spec!(OneByteOneRange, b"_", &[(b'a', b'z')]);
  def_spec!(
    UniversalMinCost,
    &[0x00, 0x11, 0x22, 0x33, 0x44, 0x55],
    &[(0x66, 0x88)]
  );

  #[test]
  fn every_table_agrees_with_its_class() {
    check_spec::<BytesOnly>("BytesOnly");
    check_spec::<RangesOnly>("RangesOnly");
    check_spec::<Mixed>("Mixed");
    check_spec::<Overlapping>("Overlapping");
    check_spec::<LowEnd>("LowEnd");
    check_spec::<HighEnd>("HighEnd");
    check_spec::<Empty>("Empty");
    check_spec::<Every>("Every");
    check_spec::<Tchar>("Tchar");
    check_spec::<FieldContent>("FieldContent");
    check_spec::<EightRows>("EightRows");
    check_spec::<NineRows>("NineRows");
    check_spec::<ThreeBytes>("ThreeBytes");
    check_spec::<FourBytes>("FourBytes");
    check_spec::<TwoRanges>("TwoRanges");
    check_spec::<OneByteOneRange>("OneByteOneRange");
    check_spec::<UniversalMinCost>("UniversalMinCost");

    // 1000 xorshift64-seeded random classes with a fixed seed.
    let mut state: u64 = 0x5EED_CAFE_BABE_1234;
    let mut next_u64 = || {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      state
    };

    for trial in 0..1000usize {
      let n_bytes = (next_u64() as usize) % 24;
      let n_ranges = (next_u64() as usize) % 6;
      let mut bytes = [0u8; 24];
      for slot in bytes.iter_mut().take(n_bytes) {
        *slot = next_u64() as u8;
      }
      let mut ranges = [(0u8, 0u8); 6];
      for slot in ranges.iter_mut().take(n_ranges) {
        let a = next_u64() as u8;
        let b = next_u64() as u8;
        *slot = if a <= b { (a, b) } else { (b, a) };
      }
      let bits = Class::bits_from_parts(&bytes[..n_bytes], &ranges[..n_ranges]).unwrap();
      let table = ByteTable::from_bits(bits);
      let expected_ascii_only =
        (128u8..=255).all(|b| !parts_contain(&bytes[..n_bytes], &ranges[..n_ranges], b));
      assert_eq!(
        table.ascii_only, expected_ascii_only,
        "trial {trial}: ascii_only"
      );
      for byte in 0..=u8::MAX {
        let want = parts_contain(&bytes[..n_bytes], &ranges[..n_ranges], byte);
        assert_eq!(
          eval_nibble_form(&table, byte),
          want,
          "trial {trial}: nibble form byte 0x{byte:02x}"
        );
        assert_eq!(
          table.contains(byte),
          want,
          "trial {trial}: bitmap byte 0x{byte:02x}"
        );
      }
    }
  }

  #[test]
  fn the_forms_are_chosen_at_the_boundary() {
    assert_eq!(Tchar::TABLE.form, TableForm::Rectangles);
    assert_eq!(FieldContent::TABLE.form, TableForm::Rectangles);
    assert_eq!(EightRows::TABLE.form, TableForm::Rectangles);
    assert_eq!(NineRows::TABLE.form, TableForm::Universal);
    const {
      assert!(Tchar::TABLE.ascii_only);
      assert!(!FieldContent::TABLE.ascii_only);
      assert!(EightRows::TABLE.ascii_only);
      assert!(!NineRows::TABLE.ascii_only);
    }
  }

  #[test]
  fn the_costs_and_bars_choose_as_stated() {
    assert_eq!(Tchar::COST, 21);
    assert_eq!(FieldContent::COST, 5);
    assert_eq!(ThreeBytes::COST, 3);
    assert_eq!(FourBytes::COST, 4);
    assert_eq!(TwoRanges::COST, 4);
    assert_eq!(OneByteOneRange::COST, 3);
    assert_eq!(UniversalMinCost::COST, 8);
    assert_eq!(UniversalMinCost::TABLE.form, TableForm::Universal);

    // Against the bars (5 for Rectangles, 7 for Universal):
    const {
      assert!(Tchar::TABLE.use_table(Tchar::COST, 5, 7));
      assert!(FieldContent::TABLE.use_table(FieldContent::COST, 5, 7));
      assert!(!ThreeBytes::TABLE.use_table(ThreeBytes::COST, 5, 7));
      assert!(!FourBytes::TABLE.use_table(FourBytes::COST, 5, 7));
      assert!(!TwoRanges::TABLE.use_table(TwoRanges::COST, 5, 7));
      assert!(!OneByteOneRange::TABLE.use_table(OneByteOneRange::COST, 5, 7));
      assert!(UniversalMinCost::TABLE.use_table(UniversalMinCost::COST, 5, 7));
      assert!(UniversalMinCost::TABLE.use_table(7, 5, 7));
      assert!(!UniversalMinCost::TABLE.use_table(6, 5, 7));
      assert!(!Tchar::TABLE.use_table(usize::MAX, usize::MAX, usize::MAX));
      assert!(!UniversalMinCost::TABLE.use_table(usize::MAX, usize::MAX, usize::MAX));
    }
  }

  #[test]
  fn repeated_entries_build_table_in_one_pass() {
    struct Repeated65kBytes;
    impl ClassSpec for Repeated65kBytes {
      const CLASS: Class = match Class::new(&[b'a'; 65_536], &[]) {
        Some(class) => class,
        None => panic!("valid bytes"),
      };
    }

    struct RepeatedRanges;
    impl ClassSpec for RepeatedRanges {
      const CLASS: Class = match Class::new(&[], &[(b'0', b'9'); 4096]) {
        Some(class) => class,
        None => panic!("valid ranges"),
      };
    }

    assert_eq!(Repeated65kBytes::TABLE.form, TableForm::Rectangles);
    const {
      assert!(Repeated65kBytes::TABLE.ascii_only);
    }
    for b in 0..=u8::MAX {
      assert_eq!(Repeated65kBytes::TABLE.contains(b), b == b'a');
      assert_eq!(class_contains::<Repeated65kBytes>(b), b == b'a');
      assert_eq!(RepeatedRanges::TABLE.contains(b), b.is_ascii_digit());
      assert_eq!(class_contains::<RepeatedRanges>(b), b.is_ascii_digit());
    }
    assert_eq!(crate::skip_while_class::<Repeated65kBytes>(b"aaaaab"), 5);
    assert_eq!(
      crate::skip_while_class::<RepeatedRanges>(b"0123456789x"),
      10
    );
  }
}
