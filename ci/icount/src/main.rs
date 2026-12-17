//! Instruction and branch counting binary for the five F3 8 KiB slice
//! workloads and their fixed-array or `u8` twins.
//!
//! Uses only `memspan::{Needles, skip::{skip_until, skip_while}}` (and
//! `memspan::Tier` under the `tier` feature), so the same crate builds against
//! pre-Tier revisions as well as `HEAD`.

use std::hint::black_box;
use std::process;

use memspan::{Needles, skip};

const WORKLOAD_LEN: usize = 8 * 1024;

// Copied from `benches/skip_until.rs:39-48`.
fn repeat_to_len(fragment: &[u8], target_len: usize) -> Vec<u8> {
  let mut input = Vec::with_capacity(target_len + fragment.len());
  while input.len() < target_len {
    input.extend_from_slice(fragment);
  }
  input.truncate(target_len);
  input
}

// Copied from `benches/skip_until.rs:61-79`.
fn scan_all_until<Nd>(input: &[u8], needles: Nd) -> usize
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

// Copied from `benches/skip_while.rs:60-74`.
fn scan_all_while<Nd>(input: &[u8], needles: Nd) -> usize
where
  Nd: Needles + Copy,
{
  let mut pos = 0;
  let mut checksum = 0usize;
  while pos < input.len() {
    let advanced = skip::skip_while(&input[pos..], needles);
    pos += advanced;
    checksum = checksum.wrapping_add(pos);
    pos += 1;
  }
  checksum
}

// Copied from `benches/skip_until.rs:187-208`.
const GRAPHQL_NEEDLES: [u8; 5] = *b" \t\r\n,";
const GRAPHQL_FRAGMENT: &[u8] = br#"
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

// Copied from `benches/skip_until.rs:230-241`.
#[inline(never)]
fn row_graphql_ignored_dynamic(input: &[u8]) -> usize {
  let dynamic_needles: &[u8] = &GRAPHQL_NEEDLES;
  black_box(scan_all_until(black_box(input), black_box(dynamic_needles)))
}

// Copied from `benches/skip_until.rs:217-228`.
#[inline(never)]
fn row_graphql_ignored_fixed(input: &[u8]) -> usize {
  black_box(scan_all_until(black_box(input), black_box(GRAPHQL_NEEDLES)))
}

// Copied from `benches/skip_until.rs:261-264`.
const QUOTE_NEEDLES: [u8; 2] = *b"\"\\";
const QUOTE_FRAGMENT: &[u8] =
  br#"name: "Ada Lovelace", bio: "first programmer \"notes\" \\ archive", city: "London"
"#;

// Copied from `benches/skip_until.rs:286-297`.
#[inline(never)]
fn row_quote_or_escape_dynamic(input: &[u8]) -> usize {
  let dynamic_needles: &[u8] = &QUOTE_NEEDLES;
  black_box(scan_all_until(black_box(input), black_box(dynamic_needles)))
}

// Copied from `benches/skip_until.rs:273-284`.
#[inline(never)]
fn row_quote_or_escape_fixed(input: &[u8]) -> usize {
  black_box(scan_all_until(black_box(input), black_box(QUOTE_NEEDLES)))
}

// Copied from `benches/skip_until.rs:341-344, 350`.
const COMMENT_FRAGMENT: &[u8] = br#"# warm cache comment with enough text to scan before newline
# another GraphQL comment that ends at the next line terminator
# short
"#;

// Copied from `benches/skip_until.rs:362-373`.
#[inline(never)]
fn row_comment_newline_dynamic(input: &[u8]) -> usize {
  let dynamic_needle: &[u8] = b"\n";
  black_box(scan_all_until(black_box(input), black_box(dynamic_needle)))
}

// Copied from `benches/skip_until.rs:353-360`.
#[inline(never)]
fn row_comment_newline_u8(input: &[u8]) -> usize {
  black_box(scan_all_until(black_box(input), black_box(b'\n')))
}

// Copied from `benches/skip_while.rs:176-187`.
const JSON_NEEDLES: [u8; 4] = *b" \t\r\n";
const JSON_FRAGMENT: &[u8] = br#"{
    "id": 42,
    "name": "Ada Lovelace",
    "tags": ["math", "engine", "first"],
    "address": {
        "city": "London",
        "zip":  "NW1"
    },
    "notes": "x"
}
"#;

// Copied from `benches/skip_while.rs:209-220`.
#[inline(never)]
fn row_pretty_json_dynamic(input: &[u8]) -> usize {
  let dynamic_needles: &[u8] = &JSON_NEEDLES;
  black_box(scan_all_while(black_box(input), black_box(dynamic_needles)))
}

// Copied from `benches/skip_while.rs:196-207`.
#[inline(never)]
fn row_pretty_json_fixed(input: &[u8]) -> usize {
  black_box(scan_all_while(black_box(input), black_box(JSON_NEEDLES)))
}

// Copied from `benches/skip_while.rs:241, 247`.
const SPACES_FRAGMENT: &[u8] = b"      key=value     # trailing comment with words           \n";

// Copied from `benches/skip_while.rs:259-270`.
#[inline(never)]
fn row_spaces_dynamic(input: &[u8]) -> usize {
  let dynamic_needle: &[u8] = b" ";
  black_box(scan_all_while(black_box(input), black_box(dynamic_needle)))
}

// Copied from `benches/skip_while.rs:250-257`.
#[inline(never)]
fn row_spaces_u8(input: &[u8]) -> usize {
  black_box(scan_all_while(black_box(input), black_box(b' ')))
}

struct Row {
  name: &'static str,
  fragment: &'static [u8],
  func: fn(&[u8]) -> usize,
}

const ROWS: &[Row] = &[
  Row {
    name: "graphql_ignored/dispatch_dynamic",
    fragment: GRAPHQL_FRAGMENT,
    func: row_graphql_ignored_dynamic,
  },
  Row {
    name: "graphql_ignored/dispatch_fixed",
    fragment: GRAPHQL_FRAGMENT,
    func: row_graphql_ignored_fixed,
  },
  Row {
    name: "quote_or_escape/dispatch_dynamic",
    fragment: QUOTE_FRAGMENT,
    func: row_quote_or_escape_dynamic,
  },
  Row {
    name: "quote_or_escape/dispatch_fixed",
    fragment: QUOTE_FRAGMENT,
    func: row_quote_or_escape_fixed,
  },
  Row {
    name: "comment_newline/dispatch_dynamic",
    fragment: COMMENT_FRAGMENT,
    func: row_comment_newline_dynamic,
  },
  Row {
    name: "comment_newline/dispatch_u8",
    fragment: COMMENT_FRAGMENT,
    func: row_comment_newline_u8,
  },
  Row {
    name: "pretty_json/dispatch_dynamic",
    fragment: JSON_FRAGMENT,
    func: row_pretty_json_dynamic,
  },
  Row {
    name: "pretty_json/dispatch_fixed",
    fragment: JSON_FRAGMENT,
    func: row_pretty_json_fixed,
  },
  Row {
    name: "spaces/dispatch_dynamic",
    fragment: SPACES_FRAGMENT,
    func: row_spaces_dynamic,
  },
  Row {
    name: "spaces/dispatch_u8",
    fragment: SPACES_FRAGMENT,
    func: row_spaces_u8,
  },
];

#[cfg(feature = "tier")]
fn print_tier() {
  println!("{:?}", memspan::Tier::current().kind());
  process::exit(0);
}

#[cfg(not(feature = "tier"))]
fn print_tier() -> ! {
  eprintln!("memspan-icount was built without the `tier` feature");
  process::exit(2);
}

fn usage() -> ! {
  eprintln!("usage: memspan-icount --list | --tier | --only <row> --iterations <n>");
  process::exit(2);
}

fn main() {
  let args: Vec<String> = std::env::args().skip(1).collect();
  if args.is_empty() {
    usage();
  }

  let mut list = false;
  let mut tier = false;
  let mut only: Option<String> = None;
  let mut iterations: Option<u64> = None;

  let mut i = 0;
  while i < args.len() {
    match args[i].as_str() {
      "--list" => {
        list = true;
        i += 1;
      }
      "--tier" => {
        tier = true;
        i += 1;
      }
      "--only" => {
        i += 1;
        if i >= args.len() {
          usage();
        }
        only = Some(args[i].clone());
        i += 1;
      }
      "--iterations" => {
        i += 1;
        if i >= args.len() {
          usage();
        }
        iterations = Some(args[i].parse().unwrap_or_else(|_| usage()));
        i += 1;
      }
      _ => usage(),
    }
  }

  if list as u8 + tier as u8 + only.is_some() as u8 != 1 {
    usage();
  }

  if list {
    if iterations.is_some() {
      usage();
    }
    for row in ROWS {
      println!("{}", row.name);
    }
    return;
  }

  if tier {
    if iterations.is_some() {
      usage();
    }
    print_tier();
  }

  let row_name = only.unwrap_or_else(|| usage());
  let iters = iterations.unwrap_or_else(|| usage());
  if iters == 0 {
    usage();
  }

  let Some(row) = ROWS.iter().find(|r| r.name == row_name) else {
    eprintln!("unknown row `{row_name}`");
    process::exit(1);
  };

  let input = repeat_to_len(row.fragment, WORKLOAD_LEN);
  let mut checksum = 0usize;
  for _ in 0..iters {
    checksum = checksum.wrapping_add(black_box((row.func)(black_box(input.as_slice()))));
  }
  black_box(checksum);
  println!("{row_name} {iters} {checksum}");
}
