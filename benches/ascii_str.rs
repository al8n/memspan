//! `ascii_str` against `core::str::from_utf8`, which walks the bytes around a
//! slice's aligned words one by one.

use std::{hint::black_box, str::from_utf8};

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use memspan::{Scanner, WithTier, ascii_str};

const HEAD: &[u8] = b"GET /index.html HTTP/1.1\r\n\
Host: www.example.com\r\n\
Connection: keep-alive\r\n\
sec-ch-ua-platform: \"macOS\"\r\n\
Upgrade-Insecure-Requests: 1\r\n\
User-Agent: Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)\r\n\
Accept: text/html,application/xhtml+xml\r\n\
Sec-Fetch-Site: none\r\n\
Sec-Fetch-Mode: navigate\r\n\
Accept-Encoding: gzip, deflate, br\r\n\
Accept-Language: en-US,en;q=0.9\r\n\
Cookie: session=0123456789abcdef\r\n\
\r\n";

struct InRegion<'a, 'b>(&'b [&'a [u8]]);

impl WithTier for InRegion<'_, '_> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    length_of_texts(self.0, |bytes| scan.ascii_str(bytes))
  }
}

/// Asks for the text of each slice, and adds up what is there.
#[inline(always)]
fn length_of_texts<'a>(slices: &[&'a [u8]], text: impl Fn(&'a [u8]) -> Option<&'a str>) -> usize {
  let texts = slices.iter().map(|&bytes| text(bytes));
  texts.map(|text| text.map_or(0, str::len)).sum()
}

fn bench_slices(c: &mut Criterion, group: &str, parameter: &str, slices: &[&[u8]]) {
  let bytes: usize = slices.iter().map(|slice| slice.len()).sum();
  let mut group = c.benchmark_group(format!("ascii_str/{group}"));
  group.throughput(Throughput::Bytes(bytes as u64));

  let id = BenchmarkId::new("from_utf8", parameter);
  group.bench_with_input(id, slices, |b, slices| {
    b.iter(|| length_of_texts(black_box(slices), |bytes| from_utf8(bytes).ok()));
  });
  let id = BenchmarkId::new("ascii_str", parameter);
  group.bench_with_input(id, slices, |b, slices| {
    b.iter(|| length_of_texts(black_box(slices), ascii_str));
  });
  let id = BenchmarkId::new("region_ascii_str", parameter);
  group.bench_with_input(id, slices, |b, slices| {
    b.iter(|| memspan::dispatch(InRegion(black_box(slices))));
  });
  group.finish();
}

/// One slice of each length, at an odd address.
fn bench_lengths(c: &mut Criterion) {
  let text = vec![b'a'; 1025];
  for len in [3, 6, 12, 15, 24, 33, 48, 64, 100, 200, 1024] {
    bench_slices(c, "one_slice", &len.to_string(), &[&text[1..][..len]]);
  }
}

/// All the field names of a head, where they stand in it.
fn bench_field_names(c: &mut Criterion) {
  let lines = HEAD.split(|&byte| byte == b'\n').skip(1);
  let names: Vec<&[u8]> = lines
    .filter_map(|line| {
      line
        .iter()
        .position(|&byte| byte == b':')
        .map(|at| &line[..at])
    })
    .collect();
  assert_eq!(names.len(), 11);
  bench_slices(c, "workload", "field_names", &names);
}

criterion_group!(ascii_str_benches, bench_lengths, bench_field_names);
criterion_main!(ascii_str_benches);
