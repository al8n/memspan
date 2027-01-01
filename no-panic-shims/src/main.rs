//! The link-time half of memspan's panic-freedom contract.
//!
//! Each `*_with` scan is wrapped below in a `#[no_panic]` shim. A shim whose
//! body still holds a panic edge after optimization refers to a symbol nothing
//! defines, so the release build of this binary fails to link, and the error
//! names the shim. The five needle scans are crossed with seven needle shapes,
//! since a shape picks the mask code a scan runs; `contains_any_with`, which is
//! `skip_until_with` and a comparison, takes one. The two generic class scans,
//! `skip_while_class_with` and `skip_until_class_with`, take `ShimClass`, a
//! class of both single bytes and ranges declared here, and the RFC 9110
//! classes `skip_tchar_with` and `skip_field_content_with` are prefix scans
//! like the other built-in classes. `ascii_str_with`, which gives text, has a
//! shim of its own, as does `first_of_class_16`. The scan shims take their `Tier`, input and needles through
//! `black_box`, so every dispatch arm is compiled in. No shim calls `Tier::detect`
//! or `Tier::current`. `shim_rooms` covers the methods without dispatch, and the
//! `push_until_in` shims cover both writers inside a dispatched region.
//!
//! A link proves something only about the shims the linker was handed, so:
//!
//! - every shim is called, by `call_every_shim`, which the macro that declares
//!   the shims also writes, so no shim can be declared and left uncalled;
//! - every shim is `#[inline(never)]` and returns its answer through
//!   `black_box`, so it stays a function of its own that the optimizer cannot
//!   delete, and `ci/no_panic_shims.py` finds each one by name in the symbol
//!   table;
//! - the `lie` feature adds `shim_lie`, which does panic, and CI requires that
//!   build to fail to link naming it.
//!
//! In a debug build the attribute is off, because unoptimized code keeps panic
//! edges the optimizer removes, and the binary only runs the shims. Run as CI
//! does, once per LTO shape:
//!
//! ```text
//! python3 ci/no_panic_shims.py
//! CARGO_PROFILE_RELEASE_LTO=fat python3 ci/no_panic_shims.py
//! ```

use std::{hint::black_box, mem::MaybeUninit, process::ExitCode};

use memspan::{ByteWriter, Class, ClassSpec, Room, Scanner, StrWriter, Tier, WithTier};

/// One shim: `#[no_panic]` in a release build, never inlined, and its answer
/// through `black_box`, so the call to it cannot be deleted.
macro_rules! shim {
  ($(#[$meta:meta])* fn $name:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
    $(#[$meta])*
    #[cfg_attr(not(debug_assertions), no_panic::no_panic)]
    #[inline(never)]
    fn $name($($arg: $ty),*) -> $ret {
      // The shim's own name, through `black_box`: no two shims compile to the
      // same code, so LLVM merges none of them away and each keeps its symbol.
      ::std::hint::black_box(::core::stringify!($name));
      ::std::hint::black_box($body)
    }
  };
}

/// Declares a shim per needle scan and needle shape, one per prefix scan and
/// one per class scan, then `SHIMS`, their names, and `call_every_shim`, which
/// calls each of them.
macro_rules! shims {
  (
    needles {
      $(
        $scan:ident -> $ret:ty {
          $($needle_shim:ident: $needles:ty = $value:expr),* $(,)?
        }
      )*
    }
    prefixes {
      $($prefix_shim:ident: $prefix_scan:ident),* $(,)?
    }
    classes {
      $($class_shim:ident: $class_scan:ident::<$class:ty> -> $class_ret:ty),* $(,)?
    }
  ) => {
    $($(
      shim! {
        fn $needle_shim(tier: Tier, input: &[u8], needles: $needles) -> $ret {
          memspan::$scan(tier, input, needles)
        }
      }
    )*)*

    $(
      shim! {
        fn $prefix_shim(tier: Tier, input: &[u8]) -> usize {
          memspan::$prefix_scan(tier, input)
        }
      }
    )*

    $(
      shim! {
        fn $class_shim(tier: Tier, input: &[u8]) -> $class_ret {
          memspan::$class_scan::<$class>(tier, input)
        }
      }
    )*

    /// Every shim's name, in declaration order.
    const SHIMS: &[&str] = &[
      $($(stringify!($needle_shim),)*)*
      $(stringify!($prefix_shim),)*
      $(stringify!($class_shim),)*
      "shim_skip_until_pair",
      "shim_ascii_str",
      "shim_rooms",
      "shim_first_of_class_16",
      "shim_dispatch_skip_until_pair",
      "shim_dispatch_http_header_loop",
      "shim_dispatch_skip_ascii",
      "shim_dispatch_skip_tchar",
      "shim_dispatch_skip_field_content",
      "shim_dispatch_skip_while_class_shim",
      "shim_dispatch_skip_until_class_shim",
      "shim_dispatch_skip_while_class_univ",
      "shim_dispatch_skip_until_class_univ",
      "shim_dispatch_needles_fixed",
      "shim_dispatch_needles_slice",
      "shim_dispatch_classes_custom",
      "shim_dispatch_classes_num_ws",
      "shim_dispatch_classes_ident",
      "shim_dispatch_classes_ascii_ext",
      "shim_dispatch_class_masks",
      "shim_dispatch_positions",
      "shim_dispatch_ascii_str",
      "shim_dispatch_room_push_until_in",
      "shim_dispatch_str_room_push_until_in",
    ];

    /// Calls every shim once, each argument through `black_box`, and returns
    /// their answers in `SHIMS`'s order.
    fn call_every_shim(tier: Tier, input: &[u8]) -> Vec<usize> {
      let mut buf = [MaybeUninit::uninit(); 130];
      let text = std::str::from_utf8(input).unwrap_or("ab\\cdé€🦀");
      let block = std::array::from_fn(|i| input.get(i).copied().unwrap_or(0));
      vec![
        $($(
          Answer::code($needle_shim(
            ::std::hint::black_box(tier),
            ::std::hint::black_box(input),
            ::std::hint::black_box($value),
          )),
        )*)*
        $(
          Answer::code($prefix_shim(
            ::std::hint::black_box(tier),
            ::std::hint::black_box(input),
          )),
        )*
        $(
          Answer::code($class_shim(
            ::std::hint::black_box(tier),
            ::std::hint::black_box(input),
          )),
        )*
        Answer::code(shim_skip_until_pair(
          ::std::hint::black_box(tier),
          ::std::hint::black_box(input),
          ::std::hint::black_box(b'0'),
          ::std::hint::black_box(b'1'),
        )),
        Answer::code(shim_ascii_str(
          ::std::hint::black_box(tier),
          ::std::hint::black_box(input),
        )),
        shim_rooms(
          black_box(&mut buf),
          black_box(input),
          black_box(text),
          black_box(input.len() / 2),
        ),
        shim_first_of_class_16(black_box(&block)),
        Answer::code(shim_dispatch_skip_until_pair(
          ::std::hint::black_box(tier),
          ::std::hint::black_box(input),
          ::std::hint::black_box(b'0'),
          ::std::hint::black_box(b'1'),
        )),
        Answer::code(shim_dispatch_http_header_loop(
          ::std::hint::black_box(tier),
          ::std::hint::black_box(input),
        )),
        Answer::code(shim_dispatch_skip_ascii(
          ::std::hint::black_box(tier),
          ::std::hint::black_box(input),
        )),
        Answer::code(shim_dispatch_skip_tchar(
          ::std::hint::black_box(tier),
          ::std::hint::black_box(input),
        )),
        Answer::code(shim_dispatch_skip_field_content(
          ::std::hint::black_box(tier),
          ::std::hint::black_box(input),
        )),
        Answer::code(shim_dispatch_skip_while_class_shim(
          ::std::hint::black_box(tier),
          ::std::hint::black_box(input),
        )),
        Answer::code(shim_dispatch_skip_until_class_shim(
          ::std::hint::black_box(tier),
          ::std::hint::black_box(input),
        )),
        Answer::code(shim_dispatch_skip_while_class_univ(
          ::std::hint::black_box(tier),
          ::std::hint::black_box(input),
        )),
        Answer::code(shim_dispatch_skip_until_class_univ(
          ::std::hint::black_box(tier),
          ::std::hint::black_box(input),
        )),
        Answer::code(shim_dispatch_needles_fixed(
          ::std::hint::black_box(tier),
          ::std::hint::black_box(input),
        )),
        Answer::code(shim_dispatch_needles_slice(
          ::std::hint::black_box(tier),
          ::std::hint::black_box(input),
          ::std::hint::black_box(SLICE),
        )),
        Answer::code(shim_dispatch_classes_custom(
          ::std::hint::black_box(tier),
          ::std::hint::black_box(input),
        )),
        Answer::code(shim_dispatch_classes_num_ws(
          ::std::hint::black_box(tier),
          ::std::hint::black_box(input),
        )),
        Answer::code(shim_dispatch_classes_ident(
          ::std::hint::black_box(tier),
          ::std::hint::black_box(input),
        )),
        Answer::code(shim_dispatch_classes_ascii_ext(
          ::std::hint::black_box(tier),
          ::std::hint::black_box(input),
        )),
        Answer::code(shim_dispatch_class_masks(
          ::std::hint::black_box(tier),
          ::std::hint::black_box(input),
        )),
        Answer::code(shim_dispatch_positions(
          ::std::hint::black_box(tier),
          ::std::hint::black_box(input),
        )),
        Answer::code(shim_dispatch_ascii_str(
          ::std::hint::black_box(tier),
          ::std::hint::black_box(input),
        )),
        Answer::code(shim_dispatch_room_push_until_in(
          ::std::hint::black_box(tier),
          black_box(&mut buf),
          ::std::hint::black_box(input),
        )),
        Answer::code(shim_dispatch_str_room_push_until_in(
          ::std::hint::black_box(tier),
          black_box(&mut buf),
          ::std::hint::black_box(text),
        )),
      ]
    }
  };
}

// The needle sets, one per shape. A set's length picks the mask code its scans
// run; its bytes do not, since they reach a shim through `black_box`.
const ARR1: [u8; 1] = *b"\"";
const ARR8: [u8; 8] = *b"\"\\{}[]()";
const ARR9: [u8; 9] = *b"\"\\{}[]()<";
const ARR15: [u8; 15] = *b"\"\\{}[]()<>;:,=+";
const ARR16: [u8; 16] = *b"\"\\{}[]()<>;:,=+-";
const SLICE: &[u8] = b"\"\\{";

/// The class the generic class scans take: single bytes and ranges both, so
/// each kernel runs both kinds of compare.
struct ShimClass;

impl ClassSpec for ShimClass {
  const CLASS: Class = match Class::new(b"_-", &[(b'a', b'z'), (b'0', b'9')]) {
    Some(class) => class,
    None => panic!("a range of `ShimClass` has lo > hi"),
  };
}

/// Nine distinct high-nibble rows (including bit 7 set), so `ByteTable::new`
/// selects `TableForm::Universal` and links both generic Universal class paths
/// under `#[no_panic]`.
struct UniversalClass;

impl ClassSpec for UniversalClass {
  const CLASS: Class = match Class::new(b"\x00\x11\x22\x33\x44\x55\x66\x77\x88", &[]) {
    Some(class) => class,
    None => panic!("UniversalClass has no ranges"),
  };
}

/// A single-octet class, for checking `push_until_in` codegen and panic freedom.
struct Backslash;

impl ClassSpec for Backslash {
  const CLASS: Class = match Class::new(b"\\", &[]) {
    Some(class) => class,
    None => panic!("Backslash has no ranges"),
  };
}

shims! {
  needles {
    skip_until_with -> Option<usize> {
      shim_skip_until_u8: u8 = b'"',
      shim_skip_until_arr1: [u8; 1] = ARR1,
      shim_skip_until_arr8: [u8; 8] = ARR8,
      shim_skip_until_arr9: [u8; 9] = ARR9,
      shim_skip_until_arr15: [u8; 15] = ARR15,
      shim_skip_until_arr16: [u8; 16] = ARR16,
      shim_skip_until_slice: &[u8] = SLICE,
    }
    skip_until_or_non_ascii_with -> Option<usize> {
      shim_skip_until_or_non_ascii_u8: u8 = b'"',
      shim_skip_until_or_non_ascii_arr1: [u8; 1] = ARR1,
      shim_skip_until_or_non_ascii_arr8: [u8; 8] = ARR8,
      shim_skip_until_or_non_ascii_arr9: [u8; 9] = ARR9,
      shim_skip_until_or_non_ascii_arr15: [u8; 15] = ARR15,
      shim_skip_until_or_non_ascii_arr16: [u8; 16] = ARR16,
      shim_skip_until_or_non_ascii_slice: &[u8] = SLICE,
    }
    skip_while_with -> usize {
      shim_skip_while_u8: u8 = b'"',
      shim_skip_while_arr1: [u8; 1] = ARR1,
      shim_skip_while_arr8: [u8; 8] = ARR8,
      shim_skip_while_arr9: [u8; 9] = ARR9,
      shim_skip_while_arr15: [u8; 15] = ARR15,
      shim_skip_while_arr16: [u8; 16] = ARR16,
      shim_skip_while_slice: &[u8] = SLICE,
    }
    count_matches_with -> usize {
      shim_count_matches_u8: u8 = b'"',
      shim_count_matches_arr1: [u8; 1] = ARR1,
      shim_count_matches_arr8: [u8; 8] = ARR8,
      shim_count_matches_arr9: [u8; 9] = ARR9,
      shim_count_matches_arr15: [u8; 15] = ARR15,
      shim_count_matches_arr16: [u8; 16] = ARR16,
      shim_count_matches_slice: &[u8] = SLICE,
    }
    find_last_with -> Option<usize> {
      shim_find_last_u8: u8 = b'"',
      shim_find_last_arr1: [u8; 1] = ARR1,
      shim_find_last_arr8: [u8; 8] = ARR8,
      shim_find_last_arr9: [u8; 9] = ARR9,
      shim_find_last_arr15: [u8; 15] = ARR15,
      shim_find_last_arr16: [u8; 16] = ARR16,
      shim_find_last_slice: &[u8] = SLICE,
    }
    contains_any_with -> bool {
      shim_contains_any_slice: &[u8] = SLICE,
    }
  }
  prefixes {
    shim_skip_binary: skip_binary_with,
    shim_skip_digits: skip_digits_with,
    shim_skip_hex_digits: skip_hex_digits_with,
    shim_skip_octal_digits: skip_octal_digits_with,
    shim_skip_whitespace: skip_whitespace_with,
    shim_skip_alpha: skip_alpha_with,
    shim_skip_alphanumeric: skip_alphanumeric_with,
    shim_skip_ident_start: skip_ident_start_with,
    shim_skip_ident: skip_ident_with,
    shim_skip_lower: skip_lower_with,
    shim_skip_upper: skip_upper_with,
    shim_skip_ascii: skip_ascii_with,
    shim_skip_non_ascii: skip_non_ascii_with,
    shim_skip_ascii_graphic: skip_ascii_graphic_with,
    shim_skip_ascii_control: skip_ascii_control_with,
    shim_skip_until_newline: skip_until_newline_with,
    shim_skip_tchar: skip_tchar_with,
    shim_skip_field_content: skip_field_content_with,
  }
  classes {
    shim_skip_while_class: skip_while_class_with::<ShimClass> -> usize,
    shim_skip_until_class: skip_until_class_with::<ShimClass> -> Option<usize>,
    shim_skip_while_class_universal: skip_while_class_with::<UniversalClass> -> usize,
    shim_skip_until_class_universal: skip_until_class_with::<UniversalClass> -> Option<usize>,
  }
}

struct DispatchHttpHeaderLoop<'a>(&'a [u8]);

impl WithTier for DispatchHttpHeaderLoop<'_> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    let mut acc = 0usize;
    let mut rest = self.0;
    let mut steps = 0usize;
    while !rest.is_empty() && steps < 32 {
      steps = steps.wrapping_add(1);
      let tchar = scan.skip_tchar(rest);
      let ws = scan.skip_while(rest, *b" \t");
      let fc = scan.skip_field_content(rest);
      let nl = scan.skip_until_newline(rest);
      acc = acc
        .wrapping_add(tchar)
        .wrapping_add(ws)
        .wrapping_add(fc)
        .wrapping_add(nl);
      let adv = nl.saturating_add(1);
      let Some(next) = rest.get(adv..) else {
        break;
      };
      rest = next;
    }
    acc
  }
}

struct DispatchSkipAscii<'a>(&'a [u8]);

impl WithTier for DispatchSkipAscii<'_> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    scan.skip_ascii(self.0)
  }
}

struct DispatchSkipTchar<'a>(&'a [u8]);

impl WithTier for DispatchSkipTchar<'_> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    scan.skip_tchar(self.0)
  }
}

struct DispatchSkipFieldContent<'a>(&'a [u8]);

impl WithTier for DispatchSkipFieldContent<'_> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    scan.skip_field_content(self.0)
  }
}

struct DispatchSkipWhileClassShim<'a>(&'a [u8]);

impl WithTier for DispatchSkipWhileClassShim<'_> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    scan.skip_while_class::<ShimClass>(self.0)
  }
}

struct DispatchSkipUntilClassShim<'a>(&'a [u8]);

impl WithTier for DispatchSkipUntilClassShim<'_> {
  type Output = Option<usize>;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> Option<usize> {
    scan.skip_until_class::<ShimClass>(self.0)
  }
}

struct DispatchSkipWhileClassUniv<'a>(&'a [u8]);

impl WithTier for DispatchSkipWhileClassUniv<'_> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    scan.skip_while_class::<UniversalClass>(self.0)
  }
}

struct DispatchSkipUntilClassUniv<'a>(&'a [u8]);

impl WithTier for DispatchSkipUntilClassUniv<'_> {
  type Output = Option<usize>;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> Option<usize> {
    scan.skip_until_class::<UniversalClass>(self.0)
  }
}

struct DispatchNeedlesFixed<'a>(&'a [u8]);

impl WithTier for DispatchNeedlesFixed<'_> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    let i = self.0;
    scan
      .skip_until(i, b':')
      .unwrap_or(i.len())
      .wrapping_add(scan.skip_until(i, *b"\r\n:;").unwrap_or(i.len()))
      .wrapping_add(scan.skip_while(i, *b" \t"))
      .wrapping_add(scan.skip_until_or_non_ascii(i, *b"\"\\").unwrap_or(i.len()))
      .wrapping_add(scan.skip_until_or_non_ascii(i, []).unwrap_or(i.len()))
  }
}

struct DispatchNeedlesSlice<'a> {
  input: &'a [u8],
  slice_needles: &'a [u8],
}

impl WithTier for DispatchNeedlesSlice<'_> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    let i = self.input;
    scan
      .skip_until(i, self.slice_needles)
      .unwrap_or(i.len())
      .wrapping_add(scan.skip_while(i, self.slice_needles))
      .wrapping_add(scan.count_matches(i, *b"\"\\"))
      .wrapping_add(scan.find_last(i, self.slice_needles).unwrap_or(0))
      .wrapping_add(usize::from(scan.contains_any(i, self.slice_needles)))
  }
}

struct DispatchClassesCustom<'a>(&'a [u8]);

impl WithTier for DispatchClassesCustom<'_> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    let i = self.0;
    scan
      .skip_ascii(i)
      .wrapping_add(scan.skip_while_class::<ShimClass>(i))
      .wrapping_add(scan.skip_until_class::<ShimClass>(i).unwrap_or(i.len()))
      .wrapping_add(scan.skip_while_class::<UniversalClass>(i))
      .wrapping_add(
        scan
          .skip_until_class::<UniversalClass>(i)
          .unwrap_or(usize::MAX),
      )
  }
}

struct DispatchClassesNumWs<'a>(&'a [u8]);

impl WithTier for DispatchClassesNumWs<'_> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    let i = self.0;
    scan
      .skip_binary(i)
      .wrapping_add(scan.skip_digits(i))
      .wrapping_add(scan.skip_hex_digits(i))
      .wrapping_add(scan.skip_octal_digits(i))
      .wrapping_add(scan.skip_whitespace(i))
  }
}

struct DispatchClassesIdent<'a>(&'a [u8]);

impl WithTier for DispatchClassesIdent<'_> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    let i = self.0;
    scan
      .skip_alpha(i)
      .wrapping_add(scan.skip_alphanumeric(i))
      .wrapping_add(scan.skip_ident_start(i))
      .wrapping_add(scan.skip_ident(i))
      .wrapping_add(scan.skip_lower(i))
      .wrapping_add(scan.skip_upper(i))
  }
}

struct DispatchClassesAsciiExt<'a>(&'a [u8]);

impl WithTier for DispatchClassesAsciiExt<'_> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    let i = self.0;
    scan
      .skip_non_ascii(i)
      .wrapping_add(scan.skip_ascii_graphic(i))
      .wrapping_add(scan.skip_ascii_control(i))
      .wrapping_add(usize::from(scan.tier().kind() == scan.kind()))
  }
}

/// The masks of every whole block, for a class with nibble tables of each form.
struct DispatchClassMasks<'a>(&'a [u8]);

impl WithTier for DispatchClassMasks<'_> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    let mut sum = 0u64;
    for block in self.0.as_chunks::<64>().0 {
      let masks = [
        scan.class_mask::<ShimClass>(block),
        scan.class_mask::<UniversalClass>(block),
      ];
      sum = sum.rotate_left(7) ^ masks[0] ^ masks[1].rotate_left(1);
    }
    for block in self.0.as_chunks::<32>().0 {
      sum = sum.rotate_left(7) ^ u64::from(scan.class_mask_32::<ShimClass>(block));
    }
    sum as usize
  }
}

/// The positions of the bits of every eight bytes.
struct DispatchPositions<'a>(&'a [u8]);

impl WithTier for DispatchPositions<'_> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    let mut out = [0u16; 64];
    let mut base = 0u16;
    let mut sum = 0usize;
    for &mask in self.0.as_chunks::<8>().0 {
      let count = scan.positions(u64::from_le_bytes(mask), base, &mut out);
      // No mask has more bits than `out` has slots, and LLVM knows it.
      for &position in &out[..count] {
        sum = sum.wrapping_mul(31).wrapping_add(usize::from(position));
      }
      sum = sum.wrapping_add(count);
      base = base.wrapping_add(64);
    }
    sum
  }
}

struct DispatchAsciiStr<'a>(&'a [u8]);

impl WithTier for DispatchAsciiStr<'_> {
  type Output = Option<usize>;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> Option<usize> {
    scan.ascii_str(self.0).map(str::len)
  }
}

struct DispatchRoomPushUntilIn<'a> {
  room: &'a mut Room,
  bytes: &'a [u8],
}

impl WithTier for DispatchRoomPushUntilIn<'_> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    let mut writer = ByteWriter::new(self.room);
    writer.push_until_in::<Backslash, _>(scan, self.bytes)
  }
}

struct DispatchStrRoomPushUntilIn<'a> {
  room: &'a mut Room,
  text: &'a str,
}

impl WithTier for DispatchStrRoomPushUntilIn<'_> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    let mut writer = StrWriter::new(self.room);
    writer.push_until_in::<Backslash, _>(scan, self.text)
  }
}

struct DispatchSkipUntilPair<'a> {
  input: &'a [u8],
  first: u8,
  second: u8,
}

impl WithTier for DispatchSkipUntilPair<'_> {
  type Output = Option<usize>;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> Option<usize> {
    scan.skip_until_pair(self.input, self.first, self.second)
  }
}

shim! {
  fn shim_skip_until_pair(tier: Tier, input: &[u8], first: u8, second: u8) -> Option<usize> {
    memspan::skip_until_pair_with(tier, input, first, second)
  }
}

shim! {
  fn shim_ascii_str(tier: Tier, input: &[u8]) -> Option<usize> {
    memspan::ascii_str_with(tier, input).map(str::len)
  }
}

shim! {
  fn shim_rooms(buf: &mut [MaybeUninit<u8>], bytes: &[u8], text: &str, len: usize) -> usize {
    let mut raw = ByteWriter::new(Room::uninit(buf));
    black_box(raw.push(bytes));
    let room = raw.into_room();
    let mut raw = ByteWriter::new(room);
    black_box(raw.push(bytes));
    black_box(raw.truncate(len));
    black_box((raw.len(), raw.is_empty(), raw.spare(), raw.as_bytes()));
    let (first, spare) = raw.into_parts();
    let mut utf8 = StrWriter::new(spare);
    black_box(utf8.push(text));
    let spare = utf8.into_room();
    let mut utf8 = StrWriter::new(spare);
    black_box(utf8.push(text));
    black_box(utf8.truncate(len));
    black_box((utf8.len(), utf8.is_empty(), utf8.spare(), utf8.as_str()));
    let (second, spare) = utf8.into_parts();
    black_box(Room::new(first).is_empty());
    black_box((first, second));
    spare.len()
  }
}

shim! {
  fn shim_first_of_class_16(block: &[u8; 16]) -> usize {
    memspan::first_of_class_16::<ShimClass>(block)
  }
}

shim! {
  fn shim_dispatch_skip_until_pair(
    tier: Tier,
    input: &[u8],
    first: u8,
    second: u8,
  ) -> Option<usize> {
    tier.dispatch(DispatchSkipUntilPair {
      input,
      first,
      second,
    })
  }
}

shim! {
  fn shim_dispatch_http_header_loop(tier: Tier, input: &[u8]) -> usize {
    tier.dispatch(DispatchHttpHeaderLoop(input))
  }
}

shim! {
  fn shim_dispatch_skip_ascii(tier: Tier, input: &[u8]) -> usize {
    tier.dispatch(DispatchSkipAscii(input))
  }
}

shim! {
  fn shim_dispatch_skip_tchar(tier: Tier, input: &[u8]) -> usize {
    tier.dispatch(DispatchSkipTchar(input))
  }
}

shim! {
  fn shim_dispatch_skip_field_content(tier: Tier, input: &[u8]) -> usize {
    tier.dispatch(DispatchSkipFieldContent(input))
  }
}

shim! {
  fn shim_dispatch_skip_while_class_shim(tier: Tier, input: &[u8]) -> usize {
    tier.dispatch(DispatchSkipWhileClassShim(input))
  }
}

shim! {
  fn shim_dispatch_skip_until_class_shim(tier: Tier, input: &[u8]) -> Option<usize> {
    tier.dispatch(DispatchSkipUntilClassShim(input))
  }
}

shim! {
  fn shim_dispatch_skip_while_class_univ(tier: Tier, input: &[u8]) -> usize {
    tier.dispatch(DispatchSkipWhileClassUniv(input))
  }
}

shim! {
  fn shim_dispatch_skip_until_class_univ(tier: Tier, input: &[u8]) -> Option<usize> {
    tier.dispatch(DispatchSkipUntilClassUniv(input))
  }
}

shim! {
  fn shim_dispatch_needles_fixed(tier: Tier, input: &[u8]) -> usize {
    tier.dispatch(DispatchNeedlesFixed(input))
  }
}

shim! {
  fn shim_dispatch_needles_slice(tier: Tier, input: &[u8], slice_needles: &[u8]) -> usize {
    tier.dispatch(DispatchNeedlesSlice {
      input,
      slice_needles,
    })
  }
}

shim! {
  fn shim_dispatch_classes_custom(tier: Tier, input: &[u8]) -> usize {
    tier.dispatch(DispatchClassesCustom(input))
  }
}

shim! {
  fn shim_dispatch_classes_num_ws(tier: Tier, input: &[u8]) -> usize {
    tier.dispatch(DispatchClassesNumWs(input))
  }
}

shim! {
  fn shim_dispatch_classes_ident(tier: Tier, input: &[u8]) -> usize {
    tier.dispatch(DispatchClassesIdent(input))
  }
}

shim! {
  fn shim_dispatch_classes_ascii_ext(tier: Tier, input: &[u8]) -> usize {
    tier.dispatch(DispatchClassesAsciiExt(input))
  }
}

shim! {
  fn shim_dispatch_class_masks(tier: Tier, input: &[u8]) -> usize {
    tier.dispatch(DispatchClassMasks(input))
  }
}

shim! {
  fn shim_dispatch_positions(tier: Tier, input: &[u8]) -> usize {
    tier.dispatch(DispatchPositions(input))
  }
}

shim! {
  fn shim_dispatch_ascii_str(tier: Tier, input: &[u8]) -> Option<usize> {
    tier.dispatch(DispatchAsciiStr(input))
  }
}

shim! {
  fn shim_dispatch_room_push_until_in(
    tier: Tier,
    buf: &mut [MaybeUninit<u8>],
    bytes: &[u8],
  ) -> usize {
    tier.dispatch(DispatchRoomPushUntilIn { room: Room::uninit(buf), bytes })
  }
}

shim! {
  fn shim_dispatch_str_room_push_until_in(
    tier: Tier,
    buf: &mut [MaybeUninit<u8>],
    text: &str,
  ) -> usize {
    tier.dispatch(DispatchStrRoomPushUntilIn { room: Room::uninit(buf), text })
  }
}

#[cfg(feature = "lie")]
shim! {
  /// MUST NOT LINK in a release build: indexing a slice whose length the
  /// optimizer cannot see keeps the bounds check's panic edge. It is fed like
  /// every real shim, so a build that lets it link proves nothing about them.
  fn shim_lie(input: &[u8]) -> u8 {
    input[0]
  }
}

/// A shim's answer as one number, so every shim's answers fit in one list.
trait Answer {
  fn code(self) -> usize;
}

impl Answer for usize {
  fn code(self) -> usize {
    self
  }
}

impl Answer for Option<usize> {
  fn code(self) -> usize {
    self.unwrap_or(usize::MAX)
  }
}

impl Answer for bool {
  fn code(self) -> usize {
    usize::from(self)
  }
}

/// Every needle above, letters, digits, whitespace, a newline and non-ASCII
/// bytes. 37 bytes, so a step of 7 visits each of them in turn.
const MIX: &[u8] = b"ab\"cd\\ef{} 0123\t[]()<>;:,=+-\nXYZ_\x80\xc3\xa9\xff";

/// `len` bytes of `MIX`, where every scan stops early.
fn mixed(len: usize) -> Vec<u8> {
  (0..len).map(|i| MIX[(i * 7) % MIX.len()]).collect()
}

/// With `--list`, prints every shim's name and exits. Otherwise calls every
/// shim at the scalar, baseline and current tiers over mixed inputs and over
/// runs of `a`, which no needle set holds, so the searches walk to the end; and
/// fails if a tier answers differently from `Tier::scalar()`.
fn main() -> ExitCode {
  if std::env::args().nth(1).as_deref() == Some("--list") {
    for name in SHIMS {
      println!("{name}");
    }
    return ExitCode::SUCCESS;
  }

  #[cfg(feature = "lie")]
  std::hint::black_box(shim_lie(std::hint::black_box(b"x")));

  let tiers = [Tier::scalar(), Tier::baseline(), Tier::current()];
  let (mut calls, mut disagreements) = (0usize, 0usize);
  for len in (0..=130).chain([1000, 4096]) {
    for input in [mixed(len), vec![b'a'; len]] {
      let scalar = call_every_shim(Tier::scalar(), &input);
      for tier in tiers {
        let answers = call_every_shim(tier, &input);
        calls += answers.len();
        for ((name, got), want) in SHIMS.iter().zip(&answers).zip(&scalar) {
          if got != want {
            eprintln!("{name} at {tier:?}, len {len}: {got}, but {want} at Tier::scalar()");
            disagreements += 1;
          }
        }
      }
    }
  }

  println!(
    "{} shims, {calls} calls at {tiers:?}: {disagreements} answer(s) differ from Tier::scalar()",
    SHIMS.len()
  );
  if disagreements == 0 {
    ExitCode::SUCCESS
  } else {
    ExitCode::FAILURE
  }
}
