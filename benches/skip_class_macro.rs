//! Quick perf check: macro-generated skip fn vs the equivalent
//! `skip::skip_while` call with a needle array. The macro generates a
//! per-class specialization, so it should match (or beat) the generic path
//! at every size.
//!
//! It is also the gate on the macro itself: the `ab` job in
//! `.github/workflows/benchmark.yml` runs it on the head and on the head's
//! merge-base with the base branch, both pinned to the AVX2 tier, so a change
//! to `skip_class!` is measured against the macro it replaces.

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use memspan::skip;
use std::hint::black_box;

memspan::skip_class! {
  /// Whitespace plus a comma separator — a small (5-byte) class that
  /// exemplifies the macro-vs-`skip_while` comparison.
  pub fn skip_ws_and_comma(bytes = [b' ', b'\t', b'\r', b'\n', b',']);
}

const NEEDLES: [u8; 5] = *b" \t\r\n,";

fn input_with_miss_at_end(len: usize, fill: u8, miss: u8) -> Vec<u8> {
  let mut input = vec![fill; len];
  if let Some(last) = input.last_mut() {
    *last = miss;
  }
  input
}

fn bench_macro_vs_skip_while(c: &mut Criterion) {
  let mut group = c.benchmark_group("macro_vs_skip_while/full_match");

  for len in [16usize, 32, 64, 256, 4096, 65536] {
    let input = input_with_miss_at_end(len, b' ', b'a');
    group.throughput(Throughput::Bytes(len as u64));

    group.bench_with_input(
      BenchmarkId::new("macro_skip_class", len),
      &input,
      |b, input| b.iter(|| black_box(skip_ws_and_comma(black_box(input.as_slice())))),
    );

    group.bench_with_input(
      BenchmarkId::new("skip_while_arr", len),
      &input,
      |b, input| {
        b.iter(|| {
          black_box(skip::skip_while(
            black_box(input.as_slice()),
            black_box(NEEDLES),
          ))
        })
      },
    );
  }

  group.finish();
}

memspan::skip_class! {
  /// Cost 3 (3 single bytes) — below the default table bar.
  pub fn skip_boundary_3b(bytes = [b' ', b'\t', b'\r']);
}

memspan::skip_class! {
  /// Cost 4 (4 single bytes) — near the compare/table crossover.
  pub fn skip_boundary_4b(bytes = [b' ', b'\t', b'\r', b'\n']);
}

memspan::skip_class! {
  /// Cost 4 (2 ranges) — near the compare/table crossover.
  pub fn skip_boundary_2r(ranges = [b'a'..=b'z', b'0'..=b'9']);
}

memspan::skip_class! {
  /// Cost 3 (1 byte + 1 range) — below the default table bar.
  pub fn skip_boundary_1b1r(bytes = [b'_'], ranges = [b'a'..=b'z']);
}

memspan::skip_class! {
  /// Nine distinct high-nibble rows (cost 9, `TableForm::Universal`).
  pub fn skip_universal_9(bytes = [0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]);
}

fn bench_nibble_table_classes(c: &mut Criterion) {
  let mut group = c.benchmark_group("nibble_table_classes");

  for len in [16usize, 24, 32, 64, 256, 4096] {
    group.throughput(Throughput::Bytes(len as u64));

    let tchar_in = input_with_miss_at_end(len, b'a', b':');
    group.bench_with_input(BenchmarkId::new("tchar", len), &tchar_in, |b, input| {
      b.iter(|| black_box(skip::skip_tchar(black_box(input.as_slice()))))
    });

    let fc_in = input_with_miss_at_end(len, b'x', b'\r');
    group.bench_with_input(
      BenchmarkId::new("field_content", len),
      &fc_in,
      |b, input| b.iter(|| black_box(skip::skip_field_content(black_box(input.as_slice())))),
    );

    let ws_in = input_with_miss_at_end(len, b' ', b'a');
    group.bench_with_input(BenchmarkId::new("boundary_3b", len), &ws_in, |b, input| {
      b.iter(|| black_box(skip_boundary_3b(black_box(input.as_slice()))))
    });
    group.bench_with_input(BenchmarkId::new("boundary_4b", len), &ws_in, |b, input| {
      b.iter(|| black_box(skip_boundary_4b(black_box(input.as_slice()))))
    });

    let alnum_in = input_with_miss_at_end(len, b'a', b'!');
    group.bench_with_input(
      BenchmarkId::new("boundary_2r", len),
      &alnum_in,
      |b, input| b.iter(|| black_box(skip_boundary_2r(black_box(input.as_slice())))),
    );
    group.bench_with_input(
      BenchmarkId::new("boundary_1b1r", len),
      &alnum_in,
      |b, input| b.iter(|| black_box(skip_boundary_1b1r(black_box(input.as_slice())))),
    );

    let univ_in = input_with_miss_at_end(len, 0x11, 0x89);
    group.bench_with_input(
      BenchmarkId::new("universal_9", len),
      &univ_in,
      |b, input| b.iter(|| black_box(skip_universal_9(black_box(input.as_slice())))),
    );
  }

  group.finish();
}

criterion_group!(
  benches,
  bench_macro_vs_skip_while,
  bench_nibble_table_classes
);
criterion_main!(benches);
