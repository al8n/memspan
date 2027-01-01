# 0.3.0 (January 2nd, 2027)

BREAKING

1. Rename `ByteRoom` to `ByteWriter` and `StrRoom` to `StrWriter`: a `Room` is now the memory, and
   these two write into it
2. `ByteWriter::new` and `StrWriter::new` take a `&mut Room`, and `into_parts` gives the spare part as
   one, where both were a `&mut [MaybeUninit<u8>]`
   - Write `ByteWriter::new(Room::uninit(&mut buf))` for `ByteRoom::new(&mut buf)`.
   - Through the slice that `into_parts` gave, safe code could store `MaybeUninit::uninit()`. So
     initialized bytes could be lent only by an `unsafe` cast, and only to code that never did so.

FEATURES

1. Add `Room`: memory of a caller for `ByteWriter` and `StrWriter` to fill
   - `Room::new` lends a `&mut [u8]` and `Room::uninit` a `&mut [MaybeUninit<u8>]`, both safe and
     `const`.
   - Nothing uninitialized can be stored in it, so the owner of a `&mut [u8]` can read all of it
     afterwards, with what a scan wrote behind the text.

# 0.2.2 (January 1st, 2027)

FEATURES

1. Add `ByteRoom` and `StrRoom`: append directly into a caller's `&mut [MaybeUninit<u8>]`
   - `push` appends a whole slice or leaves the room unchanged if it does not fit.
   - `push_until` copies up to the first byte in a `ClassSpec` or the available capacity,
     splitting out the initialized prefix and remaining spare slice via `into_parts`.
   - `push_until_in` does the same inside a `WithTier` region using the active `Scanner`,
     with fixed-width stores and 16-byte SIMD classification for short runs.
   - `StrRoom` rejects non-ASCII classes at compile time and keeps whole UTF-8 characters on
     `push_until`, `push_until_in`, and `truncate`.
2. Add `first_of_class_16`: find the first byte in a 16-byte block belonging to a `ClassSpec`
   - Runs at the build's baseline (SSE2, NEON, WASM SIMD128, or scalar) without runtime
     dispatch, for fixed-width short-token scanners.

# 0.2.1 (December 24th, 2026)

FEATURES

1. Add `Scanner::class_mask`, `Scanner::class_mask_32` and `Scanner::positions`: one bit for each
   of 64 or 32 bytes, set where the byte is in a class, and the set bits as positions
   - For text whose matches stand close together. Every byte is read once, and no search waits
     for the one before it.
   - `positions` takes a table with a slot for each bit, so its answer is always how many
     positions it wrote.
   - Kernels at every tier. A class picks compares or nibble tables as in `skip_while_class`.
2. Add `ascii_str`, `ascii_str_with` and `Scanner::ascii_str`: a slice as a `&str`, if every
   byte of it is ASCII
   - For the short pieces that a parser cuts out. `core::str::from_utf8` walks the bytes
     around a slice's aligned words one by one; here a few loads that overlap see all of up
     to 64 bytes, without a loop.

INTERNAL

1. Prove at compile time, for every class, that its nibble tables hold what its bitmap holds
2. Check in CI the machine code of the new functions, which no test can: hardware bit counts,
   single stores, and no call out of the region but for a mask with more than 16 bits

# 0.2.0 (December 23rd, 2026)

BREAKING

1. Remove `Needles::eq_any_mask_neon`, `eq_any_mask_sse2`, `eq_any_mask_avx2`,
   `eq_any_mask_avx512` and `eq_any_mask_simd128`; this fixes a soundness bug
   - They were safe methods that ran SIMD instructions without checking the CPU: AVX2 and
     AVX-512BW on any x86\_64, and SSE2 on i586. Safe code could reach undefined behaviour,
     so 0.1.0 through 0.1.3 are affected. Those releases stay published (not yanked);
     users should upgrade to 0.2.0.
2. The AVX2 tier needs x86-64-v3 and the AVX-512 tier the Ice Lake set; their unsafe
   constructors are `Tier::assume_x86_64_v3` and `Tier::assume_ice_lake`
   - x86\_64 CPUs lacking any `x86-64-v3` feature (pre-Haswell, or CPUs without BMI1/BMI2/LZCNT/POPCNT/FMA/MOVBE) now run the SSE2 tier.
   - Earlier AVX-512 CPUs (Skylake-SP, Cascade Lake) now run the AVX2 tier.
   - A `no_std` build with `-C target-feature=+avx2` alone now gets the SSE2 baseline unless the full `x86-64-v3` set is enabled at compile time.
3. The 128-bit x86 tier targets SSE2, not SSE4.2
   - The cfg `memspan_disable_sse42` becomes `memspan_disable_sse2`. Under that cfg no SSE2
     kernel runs at any tier.
4. `skip_class!` byte expressions must be constant expressions
   - The class is built at compile time so every tier compiles its kernels for it, and the
     expansion holds no `unsafe`. A range written high-to-low now fails where the function is
     defined, whether or not it is called.
5. Remove the `utils` module
   - Its `*_available` functions each asked for one CPU feature, which is not what selects a
     kernel now. `Tier::current().kind()` says which kernels run.

PLATFORMS

1. Gate the SIMD backends on the compile-time target features
   - x86 SIMD now needs `target_feature = "sse2"` and NEON needs `target_feature = "neon"`.
     `x86_64-unknown-none`, `i586` and `aarch64-unknown-none-softfloat` build and use the
     scalar paths.
   - `i586` builds no longer dispatch to SSE4.2 at runtime.
2. The NEON tier runs on little-endian aarch64 only; `aarch64_be` runs the scalar tier

FEATURES

1. Add `Tier` and `TierKind`: a dispatch tier proves the CPU features of its kernels
   - Safe constructors: `scalar`, `baseline` (compile time), `detect` (`std`) and `current`;
     `unsafe` constructors: `assume_x86_64_v3` and `assume_ice_lake`. `at_most` lowers a tier.
   - Every scan gains a `*_with(tier, ...)` twin; the original runs at `Tier::current()`.
2. Add byte classes as types: `Class`, `ClassSpec`, `skip_while_class` and `skip_until_class`,
   with SIMD kernels on every backend
   - Two `Class` values are equal when they hold the same bytes, however they were written.
3. Add `skip_tchar` and `skip_field_content`, for RFC 9110's `tchar` and field-content
4. Add `Tier::dispatch`, `dispatch`, `WithTier` and `Scanner`: a loop of several scans enters a
   tier's `#[target_feature]` region once, with no `unsafe` in the caller
5. Add `skip_until_pair`, the first place where two given bytes stand side by side

BUG FIXES

1. Fix a quadratic walk in `skip_until_or_non_ascii`, present since 0.1.3, on targets with no
   SIMD tier (wasm32 without `simd128`, riscv64, thumb and others)
   - It searched the whole rest of the input for a needle before it looked for a non-ASCII
     byte in front of it, so a caller that stops at each non-ASCII run and resumes read the
     rest of the text again every time. It now searches 64 bytes at a time, with the same
     answers.
2. A debug build for aarch64 or wasm32 no longer puts a whole kernel in its caller's stack
   frame at every scan call, which took tens of KiB each

PERFORMANCE

1. Test large needle sets (more than 8) a word at a time in the scalar paths
2. At the scalar tier, `skip_until` and its family search a word at a time for one to three
   needles on inputs of 16 bytes or more
3. `Tier::current()` is a compile-time constant off x86\_64, and the plain scans defer it past
   their early exits (including 16–31 byte baseline SSE2 inputs on x86\_64)
4. Compile-time nibble-table class kernels (`Rectangles` and `Universal` forms) across AVX-512
   (`_mm512_test_epi8_mask`), AVX2 (including 128-bit `x86-64-v3` on 16–31 byte inputs), NEON
   (`vtstq_u8`), and WASM SIMD128, plus 256-bit scalar bitmaps; shipped cost thresholds are
   `(5, 7, 5)` and nibble-table probe width is `0` on x86 and NEON
5. Narrow needle scalar probes to `0` for fixed-count `skip_until` up to 8 bytes (`u8`,
   `[u8; N]`) and `8` for small runtime slices (`&[u8]`) and `skip_while` on SSE2, AVX2,
   AVX-512, and NEON, while keeping the full-chunk word-at-a-time probe and chunk-by-chunk
   scan for sets above 8 underlying needle bytes; AVX-512 `CLASS_PROBE` stays at `64` where
   Zen 4/Intel (32) and Zen 5 (16) disagree
6. Sign-bit ASCII masks and 4× OR-combined `skip_ascii`: direct `movemask`/`vpmovb2m`, NEON
   `vmaxvq_u8`, inline SSE2 for `<= 64` bytes on x86\_64 (avoiding `vzeroupper`), an 8-byte SWAR
   early exit on long runs, and direct chunk OR for `skip_until_or_non_ascii` on SSE2, AVX2,
   and SIMD128
7. Aligned 4× unrolled vector loops without live offset induction variables, branchless 2- and
   4-chunk overlap paths, and long-input tails moved out of line
8. `x86-64-v3` and Ice Lake level sets enable `POPCNT`, `BMI1`/`BMI2`, and `LZCNT` in the
   AVX2- and AVX-512-tier kernels (default `x86-64` tuning carries neither false-dependency
   flag in LLVM 22 `X86_64V1Tuning`), and dynamic `&[u8]` slice SSE2 arms stay out of line via
   `ColdNeedles`

INTERNAL

1. The kernels are safe `#[target_feature]` functions with bounds-checked loads, and the crate
   carries lints for unsafe hygiene
2. Add CI gates: Miri per x86 tier, fuzzing per tier, valgrind, ASan per tier, Intel SDE
   chips, bare-metal and i586 builds, an MSRV build, and a `&dyn Needles` test
3. Add link-time no-panic proofs for every `*_with` scan, on x86_64 and aarch64, with and
   without fat LTO

# 0.1.3 (October 30th, 2026)

FEATURES

1. Add `skip_until_or_non_ascii`, a `skip_until` that also stops at the first non-ASCII
   byte ([#20])
   - Returns the index of the first byte that matches any of the needles or is
     `0x80..=0xFF`. It takes every `Needles` type; an empty set finds the first non-ASCII
     byte, and a non-ASCII needle is redundant.
   - For a lexer whose input must be UTF-8: it scans for its delimiters and validates the
     non-ASCII run where the scan stops, for example by measuring it with `skip_non_ascii`
     and checking it with `core::str::from_utf8`. memspan itself does no UTF-8 validation.
   - Built as a crate-private `Needles` adapter, so it runs `skip_until`'s dispatcher,
     scalar probe, loops and overlap tails unchanged. Each SIMD chunk adds one compare and
     one OR, or one mask extract (`vpmovb2m`) and one OR on AVX-512BW; the scalar path
     runs the needle search, then an ASCII check of the bytes before the needle it found.
   - `tests/skip_until_or_non_ascii.rs` holds it against an independent scalar oracle for
     every needle type, every length up to 200 with every first-hit position, every
     alignment, pseudo-random inputs and cursor walks, and all 256 byte values at the
     offsets each backend's vector mask classifies, with a reduced schedule under Miri.
   - `benches/skip_until.rs` gains a group comparing it with `skip_until` on the same
     needles.

[#20]: https://github.com/al8n/memspan/pull/20

INTERNAL

1. Drop the build script and the `cfg(tarpaulin)` gates ([#21])
   - `build.rs` existed only to detect cargo-tarpaulin, so dependents no longer compile and run a
     build script.
   - Coverage has run on cargo-llvm-cov, whose source-based counters are unaffected by inlining, so
     the `#[inline]` and `#[inline(always)]` attributes are unconditional now.

[#21]: https://github.com/al8n/memspan/pull/21

# 0.1.2 (August 10th, 2026)

PERFORMANCE

1. Narrow the SSE4.2 and AVX2 ASCII-class scalar probes from a full chunk to 8 bytes
   - Affects **x86/x86_64 only**, and only the `skip_ascii_class!` kernels. SSE4.2 goes
     16 -> 8 and AVX2 32 -> 8. NEON already shipped 8. **AVX-512 and wasm `simd128` are
     deliberately unchanged** — see below.
   - Same defect as the NEON fix in 0.1.1, carried to the backends the maintainer's host
     cannot run: the probe scans a compile-time-constant length, LLVM unrolls it into one
     short-circuit branch tree per byte, and a caller whose run lengths vary mispredicts
     in a different copy on every call. The cost tracks the number of predicate *terms*,
     so it fell on `skip_ident` and `skip_ident_start` and left the single-range classes
     alone.
   - Two classes were **slower than the plain scalar `position` loop they replace**.
     Measured by `.github/workflows/probe-sweep.yml` (run `31298019336`) on an AMD EPYC
     7763, two interleaved rounds per width, as a ratio to that scalar loop measured in
     the same run; round-to-round spread on these four cells was 0-2%:

     | class | AVX2 32 -> 8 | SSE4.2 16 -> 8 |
     |---|---|---|
     | `skip_ident`       | 1.59 -> **0.96** | 1.41 -> 1.18 |
     | `skip_ident_start` | 1.24 -> 1.11     | 1.27 -> **0.68** |

     8 is the only width measured that puts `skip_ident` back under scalar on AVX2, and
     the only one that does so for `skip_ident_start` on SSE4.2. That crossing is the
     whole justification.
   - **What this does not fix.** `skip_ident` on SSE4.2 does not reach parity at any width
     tested: 8 improves it from 1.41 to 1.18, and 4 is nominally better again at 1.16, but
     both still lose to the scalar loop. `skip_ident_start` on AVX2 likewise stays above
     1.00 at every width tested.
   - **What it costs.** The probe is one constant per backend, so all fifteen classes move.
     On SSE4.2 two classes that were already winning get worse while staying wins:
     `skip_octal_digits` 0.68 -> 0.84 and `skip_whitespace` 0.65 -> 0.70. The remaining
     rows improve or hold on both tiers.
   - **Read the sweep's own caveat before extending this.** Every row came from one shared
     synthetic run-length schedule derived from two classes and reused for all fifteen, the
     rows must not be summed, and an equal-weight version of that schedule reversed the
     direction on fourteen of fifteen of them. Only the two rows above are acted on here,
     because losing to your own fallback is an absolute failure rather than a weighted
     preference.
   - AVX-512 keeps its 64-byte probe and wasm `simd128` keeps its chunk-width probe: the
     sweep's AVX-512 leg has never run, because GitHub's hosted pool does not offer the
     feature, and no wasm leg exists. Both would be guesses. `--cfg memspan_class_probe="N"`
     remains the hook for measuring them on a host that can.
   - No API change. Every width was held against the independent scalar oracle in
     `tests/short_run_differential.rs`, which the sweep runs per-width on real x86 hardware.
   - **A revert fails the build, not a script.** No test in this repository can fail if
     this constant is widened again — the differential suite is a correctness oracle and
     passes at every width by design — so each backend asserts the width it ships, beside
     the declaration, and rustc evaluates it:

     ```rust
     const _: () = assert!(super::CLASS_PROBE_OVERRIDE != 0 || CLASS_PROBE == 8);
     ```

     That covers NEON and wasm `simd128` as well as the three x86 tiers, on every build
     that compiles the module rather than only when a workflow runs a script, and it holds
     the *whole* computation — the cfg-selected override, `class_probe`'s clamp, the chunk
     width and the default argument — rather than a literal in one declaration. The two
     backends that abstain assert `CLASS_PROBE == CHUNK`, so adopting an unmeasured
     narrowing there fails until that line says otherwise. No hardware, no runner and no
     threshold are involved.
   - **What the assertions cannot see, `ci/check_probe_override.py` observes.** They stand
     down when `--cfg memspan_class_probe="N"` is set, because a sweep leg sets it on
     purpose — so an ambient override would move the width and disable the assertion that
     would have noticed, in one stroke. The `probe-override` job runs a build and reads the
     `--cfg` arguments rustc was actually handed, which catches that cfg whether it came
     from `RUSTFLAGS`, `.cargo/config.toml` or a `cargo:rustc-cfg` line in `build.rs`,
     without enumerating any of them; both of the last two were measured arriving that way
     before the check was written. It refuses a verdict from a build that compiled nothing,
     and it parses the invocation's arguments rather than searching its text, because every
     clean build already carries the cfg name inside the `--check-cfg` declaration
     `Cargo.toml` makes.
   - **The timing is evidence, not the gate.** `probe-timing` in the same workflow still
     times the shipped width on both x86 tiers of every pull request, prints each round,
     the median and a reference line derived from the sweep's own shipped and chunk-width
     measurements, and annotates a row that goes over — but it does not fail on one.
     It did until the third review round, when the band turned out to depend on which CPU
     model the hosted runner happened to be: the lines were calibrated on an AMD EPYC
     7763, `ubuntu-latest` pins no model, and a model shift moves every round together.
     Absence still fails: a missing series, round or result set is an error, because a
     report that measures nothing and exits 0 is a defect this repository already shipped
     once. It is **not** a scalar-parity check either — SSE4.2 `skip_ident` legitimately
     measures 1.18 and AVX2 `skip_ident_start` 1.11, so a line at 1.00 would flag correct
     code. `ci/report_probe_timing.py` derives both reference lines, and its selftest
     rederives every number in its documentation from the recorded observations.
   - A red check does not stop a merge in either case: this repository has no branch
     protection rule or ruleset, so a failing leg is visible on the pull request and a
     maintainer can still merge or push past it.

INTERNAL

1. Make the probe-sweep workflow's claims enforceable
   - `.github/workflows/probe-sweep.yml` said it "does not gate anything" and nothing
     else did either. It still passes no judgement on a *timing* — a sweep has no before
     or after — but the shipped width is now gated from the source on every pull request
     by the job above, and the workflow says where instead of leaving the reader to infer
     that nothing does.
   - **A leg that measures nothing no longer reports success.** When the CPU flag was
     missing, every step of that tier — build, differential, sweep, render and upload —
     was skipped by one shared `available == 'true'` condition and the leg exited green.
     For the life of the workflow a green tick had been reporting absence as success,
     which is why no AVX-512 data has ever existed. SSE4.2 and AVX2 now carry
     `required_measurement: true` and fail if they render no table; AVX-512 is the one
     optional leg, says so in its job name, and is excluded from the new
     `require-measurements` job that holds the run's artifacts against the tiers the
     matrix says must produce one.
   - **`default_probe` is checked against the source.** The matrix hard-coded the width
     each backend ships, and `ci/probe_sweep.py` uses that number three ways at once —
     the "(shipped)" label, the gain baseline and the reach threshold — so drift
     publishes a table wrong in three places that looks entirely convincing. It had
     already drifted once. `ci/check_probe_matrix.py` now parses `class_probe(...)` out
     of each `src/skip/<tier>.rs`, applies the same clamp the function applies, and
     fails on any disagreement. It reads only what the compiler reads — comments and
     string literals are blanked first, so a stale `// const CLASS_PROBE: usize =
     super::class_probe(8, CHUNK);` cannot supply a width — and it counts declarations by
     name rather than by shape, so a declaration written as something it cannot parse is
     reported as unreadable instead of being counted as absent and stood in for. It also
     holds the sweep's dispatcher-isolation flags against `probe-timing`'s, and is the
     single source for which tiers must measure. This is the one question the compiler
     cannot answer — whether a *workflow* still restates the shipped width correctly — so
     the parser survives here and nowhere else.
   - Render the sweep table under `shell: bash`. Without `pipefail`, `probe_sweep.py |
     tee` took `tee`'s exit code, so every structural refusal that reporter makes was
     unreachable — a refusal was written into the summary and the step passed.

# 0.1.1 (August 9th, 2026)

PERFORMANCE

1. Narrow the NEON ASCII-class scalar probe from 16 bytes to 8 ([#13])
   - Affects **aarch64 only**. No other backend's probe width changes.
   - The probe scans a slice of compile-time-constant length, so LLVM unrolls it and
     rebuilds each copy as a short-circuit branch tree. Run lengths that vary from token
     to token then enter a different copy on every call and mispredict in all of them.
     The cost tracked the number of predicate terms rather than the number of bytes, so
     it hit `skip_ident` hardest and left single-term classes alone. Halving the probe
     halves the trees.
   - Measured with `cargo bench --bench short_run`, group **`realistic_sweep`** — a 1 MiB
     PromQL fragment with the cursor swept over the first 64 KiB, so every call asks about
     a short run while the slice it is handed stays ~960 KiB long. Host: Apple M4 Pro,
     aarch64-apple-darwin, **not an idle machine**; figures are the mean of two rounds
     run alternately before/after so both share conditions, and the round-to-round
     spread on that host was 1-5%.

     These numbers were originally taken under the group name `lexer_sweep`. That name was
     later repurposed to a synthetic wide-run schedule, and the PromQL corpus moved to
     `realistic_sweep`, which carries exactly the classes named below so each row can still
     be re-derived by name. Running `lexer_sweep` reproduces a different corpus.

     | `realistic_sweep` group | before | after | vs. plain scalar loop | distinguishing calls |
     |---|---|---|---|---|
     | `skip_ident` | 47.45 us | 25.83 us | 1.92x -> 1.03x | 950 of 22793 (4.2%) |
     | `skip_alpha` | 24.59 us | 25.64 us | 1.04x -> 1.10x | 950 of 32287 (2.9%) |
     | ~~`skip_hex_digits`~~ | 35.94 us | 36.56 us | ~~1.16x -> 1.20x~~ | **0** of 49391 |
     | ~~`skip_digits`~~ | 34.63 us | 35.95 us | ~~1.04x -> 1.07x~~ | **0** of 58891 |
     | ~~`skip_whitespace`~~ | 34.95 us | 35.25 us | ~~0.99x -> 1.00x~~ | **0** of 57941 |

     **The three struck rows are not evidence about probe width and are retained only so
     the record is not silently trimmed.** A probe width only changes behaviour for runs at
     least that long; on this corpus those classes never produce a run of 8 bytes, so
     probe 8 and probe 16 execute identical code on every one of their calls and the
     timing difference shown is unrelated variation. The counts come from
     `corpus-profile-realistic.json`, which the bench writes beside the results.

     The two surviving rows rest on few calls — 4.2% and 2.9% — and that is not a defect:
     the calls that reach a width are the ones that do the extra work, which is how 4.2%
     of calls move `skip_ident` by 46%. The narrowing was decided on `skip_ident`.

     The `long_run` group — one run covering a whole 64 KiB slice, the shape the dispatch
     threshold was tuned for — moved between -0.2% and +3.4% across its five scanners,
     i.e. within that spread. That group is unchanged and still reproduces by name.

     Every ratio above is a same-run comparison against the scalar loop the bench
     measures alongside each scanner, so none of it depends on machine state being
     comparable between runs. Re-run the bench to reproduce; the numbers describe this
     host and this corpus and should not be read as portable.
   - Adds `benches/short_run.rs`, which covers that call shape, and
     `tests/short_run_differential.rs`, which holds every class against an independent
     scalar oracle across lengths, alignments, pseudo-random corpora, and all 256 byte
     values at offsets the vector loop classifies.

2. Add `.github/workflows/probe-sweep.yml`, which times each x86 backend's scalar-probe
   width against a plain scalar loop and reports a table ([#15])
   - The SSE4.2, AVX2 and AVX-512 kernels probe 16, 32 and 64 bytes and have the same
     unrolled-branch-tree exposure the NEON sweep found, but no maintainer host can time
     them. The workflow produces those numbers so the constants can be tuned from
     measurement in a follow-up rather than guessed now.
   - `--cfg memspan_class_probe="N"` is the measurement hook the sweep drives. It is not a
     tuning API: with the cfg unset every backend keeps the width it ships with, verified
     byte-identical in the generated code on x86_64 and aarch64.
   - Correction to the table in entry 1: three of its five rows are struck there, with the
     counts that retract them. This bullet deliberately does not restate which — an earlier
     revision did, said two of the struck rows "were genuinely exercised and stand", and
     contradicted the table it was correcting. The table is the record; read it. What is
     safe to add here is only what the table does not say: re-measured on the same corpus,
     `skip_ident` reads 1.96x -> 1.08x against the 1.92x -> 1.03x reported, and the
     narrowing was decided on that class.
   - The sweep bench builds a corpus per class and profiles it. The reporter **renders**
     those measurements and makes no pass/fail judgement about them: it prints each width's
     ratio, its per-round values, its gain against the shipped width and the spread of that
     pair, and how many calls could distinguish the widths at all. Choosing a width is left
     to whoever reads it.
   - It still refuses to publish a row it can prove is empty: a class whose corpus produces
     **zero** calls reaching a compared width cannot distinguish those widths, because both
     execute identical code on every call. That is a deduction from a count of zero, not a
     threshold.
   - The sweep reports **pairwise** results under one shared synthetic schedule. It does not
     rank widths and its rows must not be added up across classes: the schedule's shape was
     derived from two classes and reused for all fifteen, and it is decision-sensitive
     enough that an equal-weight version of it reversed the outcome on fourteen rows.

[#13]: https://github.com/al8n/memspan/issues/13
[#15]: https://github.com/al8n/memspan/pull/15

# 0.1.0 (April 22nd, 2026)

FEATURES

1. SIMD-accelerated byte-class scanning for lexers and parsers ([#1])
   - Built-in ASCII class functions: `skip_binary`, `skip_octal_digits`, `skip_digits`,
     `skip_hex_digits`, `skip_alpha`, `skip_alphanumeric`, `skip_ident_start`, `skip_ident`,
     `skip_whitespace`, `skip_lower`, `skip_upper`, `skip_ascii`, `skip_non_ascii`,
     `skip_ascii_graphic`, `skip_ascii_control`
   - Generic multi-needle operations: `skip_while`, `skip_until`, `count_matches`, `find_last`
   - `skip_class!` macro for defining custom byte classes with the same SIMD dispatch as built-ins
   - `Needles` trait accepting `u8`, `[u8; N]`, and `&[u8]`
   - Runtime dispatch across AVX-512BW → AVX2 → SSE4.2 → scalar on x86/x86\_64,
     NEON → scalar on aarch64, SIMD128 → scalar on wasm32
   - Zero-allocation, `no_std`-compatible

[#1]: https://github.com/al8n/memspan/pull/1
