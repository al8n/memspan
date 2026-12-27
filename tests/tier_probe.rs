//! Which dispatch tier a build runs: the assertion each dynamic CI leg makes
//! before it runs anything else.
//!
//! Under `--cfg memspan_tier_probe`, memspan counts every kernel its dispatchers
//! enter, per tier (`memspan::__tier_probe`). This test runs a fixed set of
//! scans, through every public scan and one `skip_class!` class, on inputs short
//! enough for every tier's scalar arm and long enough for every tier's vector
//! loop. It reads `MEMSPAN_EXPECT_TIER`, the tier the leg's flags select, and
//! passes only if that tier's counter moved and no tier the expectation does not
//! admit did.
//!
//! That turns a misspelt flag into a failure. A `--cfg` name is defined by being
//! passed, so `--cfg memspan_disable_avx22` disables nothing and compiles clean:
//! a leg meant to pin SSE2 would run AVX2 and pass. Here AVX2's counter moves
//! and the leg fails. A runner without the tier a leg names fails the other way,
//! with that tier's counter at zero.
//!
//! Without the cfg there is nothing to count, so a build without it must not be
//! handed an expectation: a leg whose `--cfg memspan_tier_probe` is missing or
//! misspelt fails here, rather than passing over a test that never looked.
//!
//! Every input is a heap allocation of exactly its own length, and the first
//! scan is a `skip_until` over one. So under `--cfg memspan_canary_overread`
//! this test's first scan reads one byte past the end of a heap block, and the
//! canary steps in `.github/workflows/ci.yml` run it to prove each memory gate
//! reports that read. MemorySanitizer looks for something else, a branch on a
//! byte that nobody wrote. Under `--cfg memspan_canary_uninit` the last byte of
//! every long haystack is one. The short haystacks come first and are whole, so
//! the first to look at such a byte is a vector kernel of the leg's tier.

#[cfg(not(memspan_tier_probe))]
#[test]
fn an_expectation_needs_the_probe() {
  if let Some(expected) = std::env::var_os("MEMSPAN_EXPECT_TIER") {
    panic!(
      "MEMSPAN_EXPECT_TIER={expected:?}, but this build lacks `--cfg memspan_tier_probe`, \
       so it counts nothing and could only pass without checking the tier. Is the cfg \
       missing from RUSTFLAGS, or misspelt there?"
    );
  }
}

#[cfg(memspan_tier_probe)]
mod probe {
  use memspan::{
    __tier_probe::{self, TIERS, Tier},
    Class, ClassSpec, Scanner, TierKind, WithTier,
  };

  /// Under the narrowest vector gate of every tier (16 bytes), so each scan
  /// answers it from a scalar arm.
  const SHORT: usize = 8;

  /// Past the widest 2x-unrolled stride (AVX-512's, 128 bytes) with a partial
  /// tail after it, so each tier's vector loop and overlap tail both run.
  const LONG: usize = 200;

  memspan::skip_class! {
    /// Lowercase letters, digits and `_`, as a caller would define them.
    fn skip_word(bytes = [b'_'], ranges = [b'a'..=b'z', b'0'..=b'9']);
  }

  /// `skip_word`'s class as a `ClassSpec`, for the generic class scans.
  struct Word;

  impl ClassSpec for Word {
    const CLASS: Class = match Class::new(b"_", &[(b'a', b'z'), (b'0', b'9')]) {
      Some(class) => class,
      None => panic!("a range of `Word` has lo > hi"),
    };
  }

  struct Bang;
  impl ClassSpec for Bang {
    const CLASS: Class = Class::new(b"!", &[]).unwrap();
  }

  struct High;
  impl ClassSpec for High {
    const CLASS: Class = Class::new(b"\xff", &[]).unwrap();
  }

  struct Triple<'a>(&'a [u8; 64]);
  impl WithTier for Triple<'_> {
    type Output = [u64; 3];

    #[inline(always)]
    fn call<S: Scanner>(self, scan: S) -> Self::Output {
      scan.class_masks::<(Word, Bang, High)>(self.0)
    }
  }

  struct Prefix(u64);
  impl WithTier for Prefix {
    type Output = u64;

    #[inline(always)]
    fn call<S: Scanner>(self, scan: S) -> Self::Output {
      scan.prefix_xor(self.0)
    }
  }

  /// `len` copies of `byte`, in a heap allocation of exactly `len` bytes.
  #[cfg(not(memspan_canary_uninit))]
  fn run_of(byte: u8, len: usize) -> Box<[u8]> {
    vec![byte; len].into_boxed_slice()
  }

  /// The same with the canary: the last byte of a long run stays unwritten.
  #[cfg(memspan_canary_uninit)]
  fn run_of(byte: u8, len: usize) -> Box<[u8]> {
    let mut run = Vec::with_capacity(len);
    run.resize(if len == LONG { len - 1 } else { len }, byte);
    // SAFETY: none. This is the deliberate defect: the vector has room for `len`
    // bytes, and the last of a long run was never written.
    unsafe { run.set_len(len) };
    run.into_boxed_slice()
  }

  /// A public scan, and a body that runs it over `len` bytes it has to walk end
  /// to end and checks the answer.
  struct Scan {
    name: &'static str,
    run: fn(usize),
  }

  const SCANS: &[Scan] = &[
    Scan {
      name: "skip_until, u8",
      run: |len| {
        assert_eq!(memspan::skip_until(&run_of(b'a', len), b'z'), None);
      },
    },
    Scan {
      name: "skip_until, [u8; 4]",
      run: |len| {
        assert_eq!(memspan::skip_until(&run_of(b'a', len), *b"wxyz"), None);
      },
    },
    Scan {
      name: "skip_until, &[u8]",
      run: |len| {
        let needles: &[u8] = b"xyz";
        assert_eq!(memspan::skip_until(&run_of(b'a', len), needles), None);
      },
    },
    Scan {
      name: "skip_until_pair",
      run: |len| {
        assert_eq!(
          memspan::skip_until_pair(&run_of(b'a', len), b'\r', b'\n'),
          None
        );
      },
    },
    Scan {
      name: "skip_until_or_non_ascii",
      run: |len| {
        assert_eq!(
          memspan::skip_until_or_non_ascii(&run_of(b'a', len), b'"'),
          None
        );
      },
    },
    Scan {
      name: "skip_until_newline",
      run: |len| {
        assert_eq!(memspan::skip_until_newline(&run_of(b'a', len)), len);
      },
    },
    Scan {
      name: "contains_any",
      run: |len| {
        assert!(!memspan::contains_any(&run_of(b'a', len), b'z'));
      },
    },
    Scan {
      name: "skip_while",
      run: |len| {
        assert_eq!(memspan::skip_while(&run_of(b'a', len), *b"ab"), len);
      },
    },
    Scan {
      name: "count_matches",
      run: |len| {
        assert_eq!(memspan::count_matches(&run_of(b'a', len), b'a'), len);
      },
    },
    Scan {
      name: "find_last",
      run: |len| {
        assert_eq!(
          memspan::find_last(&run_of(b'a', len), b'a'),
          len.checked_sub(1)
        );
      },
    },
    Scan {
      name: "skip_binary",
      run: |len| {
        assert_eq!(memspan::skip_binary(&run_of(b'1', len)), len);
      },
    },
    Scan {
      name: "skip_digits",
      run: |len| {
        assert_eq!(memspan::skip_digits(&run_of(b'7', len)), len);
      },
    },
    Scan {
      name: "skip_hex_digits",
      run: |len| {
        assert_eq!(memspan::skip_hex_digits(&run_of(b'f', len)), len);
      },
    },
    Scan {
      name: "skip_octal_digits",
      run: |len| {
        assert_eq!(memspan::skip_octal_digits(&run_of(b'7', len)), len);
      },
    },
    Scan {
      name: "skip_whitespace",
      run: |len| {
        assert_eq!(memspan::skip_whitespace(&run_of(b' ', len)), len);
      },
    },
    Scan {
      name: "skip_alpha",
      run: |len| {
        assert_eq!(memspan::skip_alpha(&run_of(b'q', len)), len);
      },
    },
    Scan {
      name: "skip_alphanumeric",
      run: |len| {
        assert_eq!(memspan::skip_alphanumeric(&run_of(b'q', len)), len);
      },
    },
    Scan {
      name: "skip_ident_start",
      run: |len| {
        assert_eq!(memspan::skip_ident_start(&run_of(b'_', len)), len);
      },
    },
    Scan {
      name: "skip_ident",
      run: |len| {
        assert_eq!(memspan::skip_ident(&run_of(b'_', len)), len);
      },
    },
    Scan {
      name: "skip_lower",
      run: |len| {
        assert_eq!(memspan::skip_lower(&run_of(b'q', len)), len);
      },
    },
    Scan {
      name: "skip_upper",
      run: |len| {
        assert_eq!(memspan::skip_upper(&run_of(b'Q', len)), len);
      },
    },
    Scan {
      name: "skip_ascii",
      run: |len| {
        assert_eq!(memspan::skip_ascii(&run_of(b'~', len)), len);
      },
    },
    Scan {
      name: "ascii_str",
      run: |len| {
        assert_eq!(
          memspan::ascii_str(&run_of(b'~', len)).map(str::len),
          Some(len)
        );
      },
    },
    Scan {
      name: "skip_non_ascii",
      run: |len| {
        assert_eq!(memspan::skip_non_ascii(&run_of(0xFF, len)), len);
      },
    },
    Scan {
      name: "skip_ascii_graphic",
      run: |len| {
        assert_eq!(memspan::skip_ascii_graphic(&run_of(b'!', len)), len);
      },
    },
    Scan {
      name: "skip_ascii_control",
      run: |len| {
        assert_eq!(memspan::skip_ascii_control(&run_of(0x7F, len)), len);
      },
    },
    Scan {
      name: "skip_while_class",
      run: |len| {
        assert_eq!(memspan::skip_while_class::<Word>(&run_of(b'a', len)), len);
      },
    },
    Scan {
      name: "skip_until_class",
      run: |len| {
        assert_eq!(memspan::skip_until_class::<Word>(&run_of(b'.', len)), None);
      },
    },
    Scan {
      name: "skip_tchar",
      run: |len| {
        assert_eq!(memspan::skip_tchar(&run_of(b'a', len)), len);
      },
    },
    Scan {
      name: "skip_field_content",
      run: |len| {
        assert_eq!(memspan::skip_field_content(&run_of(b' ', len)), len);
      },
    },
    Scan {
      name: "skip_class!",
      run: |len| {
        assert_eq!(skip_word(&run_of(b'a', len)), len);
      },
    },
  ];

  /// The tiers an expectation admits: itself, and the tiers below it on its
  /// architecture. Every tier answers short inputs from a scalar arm, and the
  /// AVX2 and AVX-512 tiers hand inputs too short for their own chunk to SSE2
  /// (or to the 128-bit x86-64-v3 kernel, counted under `Tier::Avx2`, for
  /// generic class scans at 16..32 bytes), except under `memspan_disable_sse2`,
  /// where no SSE2 kernel runs at all.
  fn admitted(expected: Tier) -> &'static [Tier] {
    let no_sse2 = cfg!(memspan_disable_sse2);
    match expected {
      Tier::Scalar => &[Tier::Scalar],
      Tier::Sse2 if no_sse2 => &[Tier::Scalar],
      Tier::Sse2 => &[Tier::Scalar, Tier::Sse2],
      Tier::Avx2 if no_sse2 => &[Tier::Scalar, Tier::Avx2],
      Tier::Avx2 => &[Tier::Scalar, Tier::Sse2, Tier::Avx2],
      Tier::Avx512 if no_sse2 => &[Tier::Scalar, Tier::Avx2, Tier::Avx512],
      Tier::Avx512 => &[Tier::Scalar, Tier::Sse2, Tier::Avx2, Tier::Avx512],
      Tier::Neon => &[Tier::Scalar, Tier::Neon],
      Tier::Simd128 => &[Tier::Scalar, Tier::Simd128],
    }
  }

  fn names() -> String {
    Tier::ALL.map(Tier::name).join(", ")
  }

  /// The compile-time 16-byte search does not use the current dispatch tier.
  fn short_baseline() -> Tier {
    if cfg!(memspan_force_scalar) {
      Tier::Scalar
    } else if cfg!(all(
      any(target_arch = "x86", target_arch = "x86_64"),
      target_feature = "sse2",
      not(memspan_disable_sse2)
    )) {
      Tier::Sse2
    } else if cfg!(all(
      target_arch = "aarch64",
      target_feature = "neon",
      target_endian = "little"
    )) {
      Tier::Neon
    } else if cfg!(all(
      target_arch = "wasm32",
      target_feature = "simd128",
      not(memspan_disable_simd128)
    )) {
      Tier::Simd128
    } else {
      Tier::Scalar
    }
  }

  fn exact_hit(expected: Tier, what: &str) {
    let hits = __tier_probe::snapshot();
    for tier in Tier::ALL {
      assert_eq!(
        hits[tier as usize],
        usize::from(tier == expected),
        "{what}: expected {}, counted {}",
        expected.name(),
        tier.name()
      );
    }
  }

  fn triple_tier(kind: TierKind) -> Tier {
    match kind {
      TierKind::Scalar => Tier::Scalar,
      TierKind::Sse2 if cfg!(memspan_disable_sse2) => Tier::Scalar,
      TierKind::Sse2 => Tier::Sse2,
      TierKind::Avx2 => Tier::Avx2,
      TierKind::Avx512 => Tier::Avx512,
      TierKind::Neon => Tier::Neon,
      TierKind::Simd128 => Tier::Simd128,
      _ => unreachable!("unknown tier"),
    }
  }

  fn prefix_tier(kind: TierKind) -> Tier {
    match kind {
      TierKind::Avx512 => Tier::Avx512,
      TierKind::Avx2 if cfg!(all(target_arch = "x86_64", target_feature = "pclmulqdq")) => {
        Tier::Avx2
      }
      TierKind::Sse2
        if cfg!(all(
          target_arch = "x86_64",
          target_feature = "pclmulqdq",
          not(memspan_disable_sse2)
        )) =>
      {
        Tier::Sse2
      }
      TierKind::Neon if cfg!(all(target_arch = "aarch64", target_feature = "aes")) => Tier::Neon,
      _ => Tier::Scalar,
    }
  }

  /// The tier `MEMSPAN_EXPECT_TIER` names.
  fn expected() -> Tier {
    let Some(value) = std::env::var_os("MEMSPAN_EXPECT_TIER") else {
      panic!(
        "this build has `--cfg memspan_tier_probe` but no MEMSPAN_EXPECT_TIER; set it to \
         the tier the build's flags select, one of: {}",
        names()
      );
    };
    let value = value.to_string_lossy();
    Tier::ALL
      .into_iter()
      .find(|tier| tier.name() == value)
      .unwrap_or_else(|| {
        panic!(
          "MEMSPAN_EXPECT_TIER={value:?} names no tier; expected one of: {}",
          names()
        )
      })
  }

  #[test]
  fn every_scan_runs_at_the_expected_tier() {
    let expected = expected();
    let admits = admitted(expected);
    let mut total = [0usize; TIERS];
    let mut outside = Vec::new();

    let baseline = short_baseline();
    __tier_probe::reset();
    assert_eq!(memspan::first_of_class_16::<Word>(&[b'.'; 16]), 16);
    let hits = __tier_probe::snapshot();
    for tier in Tier::ALL {
      assert_eq!(
        hits[tier as usize],
        usize::from(tier == baseline),
        "16-byte search at {}",
        tier.name()
      );
    }

    for len in [15, 16, 17, 31, 32, 63] {
      let mut buf = [std::mem::MaybeUninit::uninit(); 63];
      let mut room = memspan::ByteRoom::new(&mut buf);
      __tier_probe::reset();
      assert_eq!(room.push_until::<Word>(&[b'.'; 63][..len]), len);
      let hits = __tier_probe::snapshot();
      for tier in Tier::ALL {
        let want = usize::from(tier == Tier::Scalar) + usize::from(tier == baseline) * (len / 16);
        assert_eq!(
          hits[tier as usize],
          want,
          "room len {len} at {}",
          tier.name()
        );
      }
    }

    let mut block = [b'.'; 64];
    block[0] = b'a';
    block[16] = b'!';
    block[63] = 0xff;
    let kinds = [
      TierKind::Scalar,
      TierKind::Sse2,
      TierKind::Avx2,
      TierKind::Avx512,
      TierKind::Neon,
      TierKind::Simd128,
    ];
    let mut tiers = Vec::new();
    for root in [
      memspan::Tier::scalar(),
      memspan::Tier::baseline(),
      memspan::Tier::current(),
    ] {
      for kind in kinds {
        let tier = root.at_most(kind);
        if !tiers.contains(&tier) {
          tiers.push(tier);
        }
      }
    }
    for tier in tiers {
      __tier_probe::reset();
      assert_eq!(tier.dispatch(Triple(&block)), [1, 1 << 16, 1 << 63]);
      exact_hit(triple_tier(tier.kind()), "three class masks");
      __tier_probe::reset();
      assert_eq!(tier.dispatch(Prefix(5)), 3);
      exact_hit(prefix_tier(tier.kind()), "prefix XOR");
    }

    for len in [SHORT, LONG] {
      for &Scan { name, run } in SCANS {
        __tier_probe::reset();
        run(len);
        let hits = __tier_probe::snapshot();
        for (sum, count) in total.iter_mut().zip(hits) {
          *sum += count;
        }
        for tier in Tier::ALL {
          let count = hits[tier as usize];
          if count > 0 && !admits.contains(&tier) {
            outside.push(format!(
              "  {name}, len {len}: ran {} {count} time(s)",
              tier.name()
            ));
          }
        }
      }
    }

    struct DispatchAll(usize);

    impl WithTier for DispatchAll {
      type Output = ();

      #[inline(always)]
      fn call<S: Scanner>(self, scan: S) {
        let len = self.0;
        let needles: &[u8] = b"xyz";
        assert_eq!(scan.skip_until(&run_of(b'a', len), b'z'), None);
        assert_eq!(scan.skip_until(&run_of(b'a', len), *b"wxyz"), None);
        assert_eq!(scan.skip_until(&run_of(b'a', len), needles), None);
        assert_eq!(scan.skip_until_pair(&run_of(b'a', len), b'\r', b'\n'), None);
        assert_eq!(scan.skip_until_or_non_ascii(&run_of(b'a', len), b'"'), None);
        assert_eq!(scan.skip_until_newline(&run_of(b'a', len)), len);
        assert!(!scan.contains_any(&run_of(b'a', len), b'z'));
        assert_eq!(scan.skip_while(&run_of(b'a', len), *b"ab"), len);
        assert_eq!(scan.count_matches(&run_of(b'a', len), b'a'), len);
        assert_eq!(scan.find_last(&run_of(b'a', len), b'a'), len.checked_sub(1));
        assert_eq!(scan.skip_binary(&run_of(b'1', len)), len);
        assert_eq!(scan.skip_digits(&run_of(b'7', len)), len);
        assert_eq!(scan.skip_hex_digits(&run_of(b'f', len)), len);
        assert_eq!(scan.skip_octal_digits(&run_of(b'7', len)), len);
        assert_eq!(scan.skip_whitespace(&run_of(b' ', len)), len);
        assert_eq!(scan.skip_alpha(&run_of(b'q', len)), len);
        assert_eq!(scan.skip_alphanumeric(&run_of(b'q', len)), len);
        assert_eq!(scan.skip_ident_start(&run_of(b'_', len)), len);
        assert_eq!(scan.skip_ident(&run_of(b'_', len)), len);
        assert_eq!(scan.skip_lower(&run_of(b'q', len)), len);
        assert_eq!(scan.skip_upper(&run_of(b'Q', len)), len);
        assert_eq!(scan.skip_ascii(&run_of(b'~', len)), len);
        assert_eq!(scan.ascii_str(&run_of(b'~', len)).map(str::len), Some(len));
        assert_eq!(scan.skip_non_ascii(&run_of(0xFF, len)), len);
        assert_eq!(scan.skip_ascii_graphic(&run_of(b'!', len)), len);
        assert_eq!(scan.skip_ascii_control(&run_of(0x7F, len)), len);
        assert_eq!(scan.skip_while_class::<Word>(&run_of(b'a', len)), len);
        assert_eq!(scan.skip_until_class::<Word>(&run_of(b'.', len)), None);
        assert_eq!(scan.skip_tchar(&run_of(b'a', len)), len);
        assert_eq!(scan.skip_field_content(&run_of(b' ', len)), len);
      }
    }

    let mut dispatch_total = [0usize; TIERS];
    for len in [SHORT, LONG] {
      __tier_probe::reset();
      memspan::dispatch(DispatchAll(len));
      let hits = __tier_probe::snapshot();
      for (sum, count) in dispatch_total.iter_mut().zip(hits) {
        *sum += count;
      }
      for tier in Tier::ALL {
        let count = hits[tier as usize];
        if count > 0 && !admits.contains(&tier) {
          outside.push(format!(
            "  dispatch, len {len}: ran {} {count} time(s)",
            tier.name()
          ));
        }
      }
    }

    __tier_probe::reset();
    memspan::Tier::scalar().dispatch(DispatchAll(LONG));
    let scalar_dispatch_hits = __tier_probe::snapshot();
    for tier in Tier::ALL {
      if tier != Tier::Scalar && scalar_dispatch_hits[tier as usize] > 0 {
        outside.push(format!(
          "  Tier::scalar().dispatch, len {LONG}: ran {} {} time(s)",
          tier.name(),
          scalar_dispatch_hits[tier as usize]
        ));
      }
    }

    println!("kernels entered per tier, expecting {}:", expected.name());
    for tier in Tier::ALL {
      println!(
        "  {:>7}  {} (dispatch: {})",
        tier.name(),
        total[tier as usize],
        dispatch_total[tier as usize]
      );
    }

    // A tier above the leg's is the more telling failure, so it is checked
    // first: the weaker tiers may still have run alongside it.
    assert!(
      outside.is_empty(),
      "MEMSPAN_EXPECT_TIER={} does not admit the tiers these scans ran, so the build's \
       flags select a tier above the one the leg is named for:\n{}",
      expected.name(),
      outside.join("\n")
    );
    assert!(
      total[expected as usize] > 0,
      "no scan entered a {} kernel, so this build or this runner does not run the tier \
       MEMSPAN_EXPECT_TIER names",
      expected.name()
    );
    assert!(
      dispatch_total[expected as usize] > 0,
      "no dispatched scan entered a {} kernel, so `memspan::dispatch` did not run the tier \
       MEMSPAN_EXPECT_TIER names",
      expected.name()
    );
    assert!(
      scalar_dispatch_hits[Tier::Scalar as usize] > 0,
      "Tier::scalar().dispatch entered no scalar kernel"
    );
  }
}
