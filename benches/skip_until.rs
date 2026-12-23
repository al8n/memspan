use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use memspan::{Class, ClassSpec, Needles, Scanner, WithTier, skip};
use std::hint::black_box;

/// Sizes for the per-call micro benches. Includes points around the SIMD
/// dispatch threshold (`NEON_CHUNK_SIZE = 16`) so the boundary cost is visible.
const MICRO_LENGTHS: [usize; 8] = [15, 16, 17, 32, 64, 256, 4 * 1024, 64 * 1024];

/// Sizes for the workload benches. Two pages-ish targets, one well past LLC.
const WORKLOAD_LENGTHS: [usize; 2] = [8 * 1024, 128 * 1024];

/// Gap between consecutive needle hits used by the density-sweep bench. Smaller
/// values flip the SIMD-vs-scalar verdict in favor of the scalar path because
/// the per-call constant dominates.
const DENSITY_GAPS: [usize; 5] = [4, 16, 64, 256, 1024];

/// Sizes for the pair benches, each with its one CRLF at the end.
const PAIR_LENGTHS: [usize; 5] = [16, 64, 256, 4 * 1024, 64 * 1024];

/// Twenty header lines, each ended by a CRLF.
const HEADER_BLOCK: &[u8] = b"Host: example.com\r\n\
User-Agent: Mozilla/5.0 (X11; Linux x86_64; rv:140.0) Gecko/20100101 Firefox/140.0\r\n\
Accept: text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8\r\n\
Accept-Language: en-US,en;q=0.5\r\n\
Accept-Encoding: gzip, deflate, br, zstd\r\n\
Connection: keep-alive\r\n\
Cookie: session=0123456789abcdef0123456789abcdef; theme=dark; consent=yes\r\n\
Upgrade-Insecure-Requests: 1\r\n\
Sec-Fetch-Dest: document\r\n\
Sec-Fetch-Mode: navigate\r\n\
Sec-Fetch-Site: same-origin\r\n\
Sec-Fetch-User: ?1\r\n\
Cache-Control: max-age=0\r\n\
Referer: https://example.com/catalogue/index.html?page=2\r\n\
Origin: https://example.com\r\n\
If-None-Match: \"33a64df551425fcc55e4d42a148795d9f25f89d4\"\r\n\
If-Modified-Since: Wed, 21 Oct 2026 07:28:00 GMT\r\n\
DNT: 1\r\n\
Priority: u=0, i\r\n\
TE: trailers\r\n";

fn input_with_match_at_end(len: usize, fill: u8, needle: u8) -> Vec<u8> {
  let mut input = vec![fill; len];

  if let Some(last) = input.last_mut() {
    *last = needle;
  }

  input
}

/// Build a `len`-byte buffer where `needle` appears at every `gap` bytes.
fn input_with_periodic_match(len: usize, fill: u8, needle: u8, gap: usize) -> Vec<u8> {
  assert!(gap >= 1, "gap must be at least 1");
  let mut input = vec![fill; len];
  let mut pos = gap.saturating_sub(1);
  while pos < len {
    input[pos] = needle;
    pos += gap;
  }
  input
}

fn repeat_to_len(fragment: &[u8], target_len: usize) -> Vec<u8> {
  let mut input = Vec::with_capacity(target_len + fragment.len());

  while input.len() < target_len {
    input.extend_from_slice(fragment);
  }

  input.truncate(target_len);
  input
}

fn scalar_tail_find<Nd>(input: &[u8], needles: Nd) -> Option<usize>
where
  Nd: Needles,
{
  if needles.is_empty() {
    return None;
  }

  needles.tail_find(input)
}

fn scan_all_dispatch<Nd>(input: &[u8], needles: Nd) -> usize
where
  Nd: Needles + Copy,
{
  let mut pos = 0;
  let mut checksum = 0usize;

  while pos < input.len() {
    let Some(hit) = skip::skip_until(&input[pos..], needles) else {
      break;
    };

    pos += hit;
    checksum = checksum.wrapping_add(pos);
    pos += 1;
  }

  checksum
}

fn scan_all_scalar<Nd>(input: &[u8], needles: Nd) -> usize
where
  Nd: Needles + Copy,
{
  let mut pos = 0;
  let mut checksum = 0usize;

  while pos < input.len() {
    let Some(hit) = scalar_tail_find(&input[pos..], needles) else {
      break;
    };

    pos += hit;
    checksum = checksum.wrapping_add(pos);
    pos += 1;
  }

  checksum
}

/// [`scan_all_dispatch`] inside one dispatched region.
struct ScanAllInRegion<'a, Nd>(&'a [u8], Nd);

impl<Nd: Needles + Copy> WithTier for ScanAllInRegion<'_, Nd> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    let Self(input, needles) = self;
    let mut pos = 0;
    let mut checksum = 0usize;

    while let Some(hit) = input
      .get(pos..)
      .and_then(|rest| scan.skip_until(rest, needles))
    {
      pos += hit;
      checksum = checksum.wrapping_add(pos);
      pos += 1;
    }

    checksum
  }
}

/// The needles of the density sweep, as a class.
struct Ignored;

impl ClassSpec for Ignored {
  const CLASS: Class = match Class::new(b" \t\r\n,", &[]) {
    Some(class) => class,
    None => panic!("no range, so none has lo > hi"),
  };
}

/// The checksum of [`scan_all_dispatch`], from a mask of each block of 64 bytes
/// and the positions of its bits, in 64 KiB at most.
struct ScanAllByMasks<'a>(&'a [u8]);

impl WithTier for ScanAllByMasks<'_> {
  type Output = usize;

  #[inline(always)]
  fn call<S: Scanner>(self, scan: S) -> usize {
    let mut positions = [0u16; 64];
    let mut base = 0u16;
    let mut checksum = 0usize;

    for block in self.0.as_chunks::<64>().0 {
      let mask = scan.class_mask::<Ignored>(block);
      let count = scan.positions(mask, base, &mut positions);
      for &position in &positions[..count] {
        checksum = checksum.wrapping_add(usize::from(position));
      }
      base = base.wrapping_add(64);
    }

    checksum
  }
}

/// Per-call micro: full-length scan, only one match at the very end. Measures
/// raw throughput of a single `skip_until` call across a range of sizes that
/// straddle the SIMD dispatch threshold.
fn bench_micro_end_match(c: &mut Criterion) {
  const NEEDLES: [u8; 5] = *b" \t\r\n,";

  let mut group = c.benchmark_group("skip_until/micro/end_match");

  for len in MICRO_LENGTHS {
    let input = input_with_match_at_end(len, b'a', b'\n');
    group.throughput(Throughput::Bytes(len as u64));

    group.bench_with_input(
      BenchmarkId::new("dispatch_fixed", len),
      &input,
      |b, input| {
        b.iter(|| {
          black_box(skip::skip_until(
            black_box(input.as_slice()),
            black_box(NEEDLES),
          ))
        })
      },
    );

    group.bench_with_input(
      BenchmarkId::new("scalar_tail_find", len),
      &input,
      |b, input| {
        b.iter(|| {
          black_box(scalar_tail_find(
            black_box(input.as_slice()),
            black_box(NEEDLES),
          ))
        })
      },
    );
  }

  group.finish();
}

/// Density sweep on a fixed buffer: same input length, varying gap between
/// needle hits. This isolates the variable that flips the SIMD-vs-scalar
/// verdict and exposes where the crossover lives.
fn bench_density_sweep(c: &mut Criterion) {
  const NEEDLES: [u8; 5] = *b" \t\r\n,";
  const LEN: usize = 64 * 1024;

  let mut group = c.benchmark_group("skip_until/density_sweep");

  for gap in DENSITY_GAPS {
    let input = input_with_periodic_match(LEN, b'a', b'\n', gap);
    group.throughput(Throughput::Bytes(LEN as u64));

    group.bench_with_input(
      BenchmarkId::new("dispatch_fixed", gap),
      &input,
      |b, input| {
        b.iter(|| {
          black_box(scan_all_dispatch(
            black_box(input.as_slice()),
            black_box(NEEDLES),
          ))
        })
      },
    );

    group.bench_with_input(
      BenchmarkId::new("region_skip_until", gap),
      &input,
      |b, input| {
        b.iter(|| {
          black_box(memspan::dispatch(ScanAllInRegion(
            black_box(input.as_slice()),
            black_box(NEEDLES),
          )))
        })
      },
    );

    assert_eq!(
      memspan::dispatch(ScanAllByMasks(&input)),
      scan_all_scalar(&input, NEEDLES)
    );
    group.bench_with_input(
      BenchmarkId::new("region_class_mask_positions", gap),
      &input,
      |b, input| {
        b.iter(|| {
          black_box(memspan::dispatch(ScanAllByMasks(black_box(
            input.as_slice(),
          ))))
        })
      },
    );

    group.bench_with_input(
      BenchmarkId::new("scalar_tail_find", gap),
      &input,
      |b, input| {
        b.iter(|| {
          black_box(scan_all_scalar(
            black_box(input.as_slice()),
            black_box(NEEDLES),
          ))
        })
      },
    );
  }

  group.finish();
}

fn bench_graphql_ignored_workload(c: &mut Criterion) {
  const NEEDLES: [u8; 5] = *b" \t\r\n,";
  const FRAGMENT: &[u8] = br#"
query GetUser($id: ID!, $limit: Int = 10) {
  user(id: $id) {
    id
    name
    friends(first: $limit, after: null) {
      nodes {
        id
        name
        profile { avatarUrl(size: 64), bio }
      }
    }
  }
}

fragment UserFields on User {
  id
  name
  email
}
"#;

  let mut group = c.benchmark_group("skip_until/workload/graphql_ignored_scan_all");

  for len in WORKLOAD_LENGTHS {
    let input = repeat_to_len(FRAGMENT, len);
    let dynamic_needles: &[u8] = &NEEDLES;
    group.throughput(Throughput::Bytes(len as u64));

    group.bench_with_input(
      BenchmarkId::new("dispatch_fixed", len),
      &input,
      |b, input| {
        b.iter(|| {
          black_box(scan_all_dispatch(
            black_box(input.as_slice()),
            black_box(NEEDLES),
          ))
        })
      },
    );

    group.bench_with_input(
      BenchmarkId::new("dispatch_dynamic", len),
      &input,
      |b, input| {
        b.iter(|| {
          black_box(scan_all_dispatch(
            black_box(input.as_slice()),
            black_box(dynamic_needles),
          ))
        })
      },
    );

    group.bench_with_input(
      BenchmarkId::new("scalar_tail_find", len),
      &input,
      |b, input| {
        b.iter(|| {
          black_box(scan_all_scalar(
            black_box(input.as_slice()),
            black_box(NEEDLES),
          ))
        })
      },
    );
  }

  group.finish();
}

fn bench_quote_or_escape_workload(c: &mut Criterion) {
  const NEEDLES: [u8; 2] = *b"\"\\";
  const FRAGMENT: &[u8] =
    br#"name: "Ada Lovelace", bio: "first programmer \"notes\" \\ archive", city: "London"
"#;

  let mut group = c.benchmark_group("skip_until/workload/quote_or_escape_scan_all");

  for len in WORKLOAD_LENGTHS {
    let input = repeat_to_len(FRAGMENT, len);
    let dynamic_needles: &[u8] = &NEEDLES;
    group.throughput(Throughput::Bytes(len as u64));

    group.bench_with_input(
      BenchmarkId::new("dispatch_fixed", len),
      &input,
      |b, input| {
        b.iter(|| {
          black_box(scan_all_dispatch(
            black_box(input.as_slice()),
            black_box(NEEDLES),
          ))
        })
      },
    );

    group.bench_with_input(
      BenchmarkId::new("dispatch_dynamic", len),
      &input,
      |b, input| {
        b.iter(|| {
          black_box(scan_all_dispatch(
            black_box(input.as_slice()),
            black_box(dynamic_needles),
          ))
        })
      },
    );

    group.bench_with_input(
      BenchmarkId::new("scalar_tail_find", len),
      &input,
      |b, input| {
        b.iter(|| {
          black_box(scan_all_scalar(
            black_box(input.as_slice()),
            black_box(NEEDLES),
          ))
        })
      },
    );

    // Direct memchr2 baseline: bypasses the Needles trait entirely so any
    // wrapper overhead shows up as the gap between this row and
    // `dispatch_fixed`.
    group.bench_with_input(
      BenchmarkId::new("memchr2_direct", len),
      &input,
      |b, input| {
        b.iter(|| {
          let buf: &[u8] = black_box(input.as_slice());
          let mut pos = 0;
          let mut checksum = 0usize;
          while pos < buf.len() {
            let Some(hit) = memchr::memchr2(b'"', b'\\', &buf[pos..]) else {
              break;
            };
            pos += hit;
            checksum = checksum.wrapping_add(pos);
            pos += 1;
          }
          black_box(checksum)
        })
      },
    );
  }

  group.finish();
}

fn bench_comment_newline_workload(c: &mut Criterion) {
  const FRAGMENT: &[u8] = br#"# warm cache comment with enough text to scan before newline
# another GraphQL comment that ends at the next line terminator
# short
"#;

  let mut group = c.benchmark_group("skip_until/workload/comment_newline_scan_all");

  for len in WORKLOAD_LENGTHS {
    let input = repeat_to_len(FRAGMENT, len);
    let dynamic_needle: &[u8] = b"\n";
    group.throughput(Throughput::Bytes(len as u64));

    group.bench_with_input(BenchmarkId::new("dispatch_u8", len), &input, |b, input| {
      b.iter(|| {
        black_box(scan_all_dispatch(
          black_box(input.as_slice()),
          black_box(b'\n'),
        ))
      })
    });

    group.bench_with_input(
      BenchmarkId::new("dispatch_dynamic", len),
      &input,
      |b, input| {
        b.iter(|| {
          black_box(scan_all_dispatch(
            black_box(input.as_slice()),
            black_box(dynamic_needle),
          ))
        })
      },
    );

    group.bench_with_input(
      BenchmarkId::new("scalar_tail_find", len),
      &input,
      |b, input| {
        b.iter(|| {
          black_box(scan_all_scalar(
            black_box(input.as_slice()),
            black_box(b'\n'),
          ))
        })
      },
    );

    // Direct memchr baseline.
    group.bench_with_input(
      BenchmarkId::new("memchr_direct", len),
      &input,
      |b, input| {
        b.iter(|| {
          let buf: &[u8] = black_box(input.as_slice());
          let mut pos = 0;
          let mut checksum = 0usize;
          while pos < buf.len() {
            let Some(hit) = memchr::memchr(b'\n', &buf[pos..]) else {
              break;
            };
            pos += hit;
            checksum = checksum.wrapping_add(pos);
            pos += 1;
          }
          black_box(checksum)
        })
      },
    );
  }

  group.finish();
}

/// `skip_until_or_non_ascii` against `skip_until` with the same needles, the
/// four bytes a GraphQL lexer stops on inside a string. On all-ASCII input with
/// the only hit at the end, the gap between the two rows is the cost of the
/// non-ASCII check. The early case puts a non-ASCII byte past the first 16- and
/// 32-byte chunks, where `skip_until_or_non_ascii` stops and `skip_until` runs
/// on to the needle at the end.
fn bench_or_non_ascii(c: &mut Criterion) {
  const NEEDLES: [u8; 4] = *b"\"\\\r\n";
  const LENGTHS: [usize; 4] = [16, 64, 256, 4 * 1024];
  const EARLY_LEN: usize = 4 * 1024;
  const EARLY_AT: usize = 40;

  let mut group = c.benchmark_group("skip_until/or_non_ascii/end_match");

  for len in LENGTHS {
    let input = input_with_match_at_end(len, b'a', b'"');
    group.throughput(Throughput::Bytes(len as u64));

    group.bench_with_input(BenchmarkId::new("skip_until", len), &input, |b, input| {
      b.iter(|| {
        black_box(skip::skip_until(
          black_box(input.as_slice()),
          black_box(NEEDLES),
        ))
      })
    });

    group.bench_with_input(
      BenchmarkId::new("skip_until_or_non_ascii", len),
      &input,
      |b, input| {
        b.iter(|| {
          black_box(skip::skip_until_or_non_ascii(
            black_box(input.as_slice()),
            black_box(NEEDLES),
          ))
        })
      },
    );
  }

  group.finish();

  let mut input = input_with_match_at_end(EARLY_LEN, b'a', b'"');
  input[EARLY_AT] = 0xC3;

  let mut group = c.benchmark_group("skip_until/or_non_ascii/early_non_ascii");

  group.bench_with_input(
    BenchmarkId::new("skip_until", EARLY_LEN),
    &input,
    |b, input| {
      b.iter(|| {
        black_box(skip::skip_until(
          black_box(input.as_slice()),
          black_box(NEEDLES),
        ))
      })
    },
  );

  group.bench_with_input(
    BenchmarkId::new("skip_until_or_non_ascii", EARLY_LEN),
    &input,
    |b, input| {
      b.iter(|| {
        black_box(skip::skip_until_or_non_ascii(
          black_box(input.as_slice()),
          black_box(NEEDLES),
        ))
      })
    },
  );

  group.finish();
}

/// `skip_until_pair`'s answer without it: `skip_until` on the first byte, then
/// a look at the byte after each hit.
fn pair_by_first_byte(input: &[u8], first: u8, second: u8) -> Option<usize> {
  let mut pos = 0;
  while let Some(hit) = skip::skip_until(&input[pos..], first) {
    let at = pos + hit;
    if input.get(at + 1) == Some(&second) {
      return Some(at);
    }
    pos = at + 1;
  }
  None
}

/// Walks `block` a line at a time, with `find` giving the next CRLF, and sums
/// where the lines end.
fn walk_lines(block: &[u8], find: impl Fn(&[u8]) -> Option<usize>) -> usize {
  let mut pos = 0;
  let mut checksum = 0usize;
  while let Some(hit) = find(&block[pos..]) {
    pos += hit + 2;
    checksum = checksum.wrapping_add(pos);
  }
  checksum
}

/// `skip_until_pair` for a CRLF, against `skip_until` on the CR and a look at
/// the next byte, and against `memchr::memmem` with its finder built once: one
/// search to a CRLF at the end of the buffer, and a walk over a header block.
fn bench_pair(c: &mut Criterion) {
  let finder = memchr::memmem::Finder::new(b"\r\n");

  let mut group = c.benchmark_group("skip_until/pair/end_match");

  for len in PAIR_LENGTHS {
    let mut input = vec![b'a'; len];
    input[len - 2..].copy_from_slice(b"\r\n");
    group.throughput(Throughput::Bytes(len as u64));

    group.bench_with_input(
      BenchmarkId::new("skip_until_pair", len),
      &input,
      |b, input| {
        b.iter(|| {
          black_box(skip::skip_until_pair(
            black_box(input.as_slice()),
            black_box(b'\r'),
            black_box(b'\n'),
          ))
        })
      },
    );

    group.bench_with_input(
      BenchmarkId::new("skip_until_then_next", len),
      &input,
      |b, input| {
        b.iter(|| {
          black_box(pair_by_first_byte(
            black_box(input.as_slice()),
            black_box(b'\r'),
            black_box(b'\n'),
          ))
        })
      },
    );

    group.bench_with_input(BenchmarkId::new("memmem", len), &input, |b, input| {
      b.iter(|| black_box(finder.find(black_box(input.as_slice()))))
    });
  }

  group.finish();

  let mut group = c.benchmark_group("skip_until/pair/header_block");
  group.throughput(Throughput::Bytes(HEADER_BLOCK.len() as u64));

  group.bench_function("skip_until_pair", |b| {
    b.iter(|| {
      black_box(walk_lines(black_box(HEADER_BLOCK), |rest| {
        skip::skip_until_pair(rest, black_box(b'\r'), black_box(b'\n'))
      }))
    })
  });

  group.bench_function("skip_until_then_next", |b| {
    b.iter(|| {
      black_box(walk_lines(black_box(HEADER_BLOCK), |rest| {
        pair_by_first_byte(rest, black_box(b'\r'), black_box(b'\n'))
      }))
    })
  });

  group.bench_function("memmem", |b| {
    b.iter(|| {
      black_box(walk_lines(black_box(HEADER_BLOCK), |rest| {
        finder.find(rest)
      }))
    })
  });

  group.finish();
}

criterion_group!(
  benches,
  bench_micro_end_match,
  bench_density_sweep,
  bench_graphql_ignored_workload,
  bench_quote_or_escape_workload,
  bench_comment_newline_workload,
  bench_or_non_ascii,
  bench_pair
);
criterion_main!(benches);
