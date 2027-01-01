<div align="center">
<h1>memspan</h1>
</div>
<div align="center">

SIMD-accelerated byte-class scanning for lexers and parsers.

[<img alt="github" src="https://img.shields.io/badge/github-al8n/memspan-8da0cb?style=for-the-badge&logo=Github" height="22">][Github-url]
<img alt="LoC" src="https://img.shields.io/endpoint?url=https%3A%2F%2Fgist.githubusercontent.com%2Fal8n%2F327b2a8aef9003246e45c6e47fe63937%2Fraw%2Fmemspan" height="22">
[<img alt="Build" src="https://img.shields.io/github/actions/workflow/status/al8n/memspan/ci.yml?logo=Github-Actions&style=for-the-badge" height="22">][CI-url]
[<img alt="codecov" src="https://img.shields.io/codecov/c/gh/al8n/memspan?style=for-the-badge&token=6R3QFWRWHL&logo=codecov" height="22">][codecov-url]

[<img alt="docs.rs" src="https://img.shields.io/badge/docs.rs-memspan-66c2a5?style=for-the-badge&labelColor=555555&logo=data:image/svg+xml;base64,PHN2ZyByb2xlPSJpbWciIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyIgdmlld0JveD0iMCAwIDUxMiA1MTIiPjxwYXRoIGZpbGw9IiNmNWY1ZjUiIGQ9Ik00ODguNiAyNTAuMkwzOTIgMjE0VjEwNS41YzAtMTUtOS4zLTI4LjQtMjMuNC0zMy43bC0xMDAtMzcuNWMtOC4xLTMuMS0xNy4xLTMuMS0yNS4zIDBsLTEwMCAzNy41Yy0xNC4xIDUuMy0yMy40IDE4LjctMjMuNCAzMy43VjIxNGwtOTYuNiAzNi4yQzkuMyAyNTUuNSAwIDI2OC45IDAgMjgzLjlWMzk0YzAgMTMuNiA3LjcgMjYuMSAxOS45IDMyLjJsMTAwIDUwYzEwLjEgNS4xIDIyLjEgNS4xIDMyLjIgMGwxMDMuOS01MiAxMDMuOSA1MmMxMC4xIDUuMSAyMi4xIDUuMSAzMi4yIDBsMTAwLTUwYzEyLjItNi4xIDE5LjktMTguNiAxOS45LTMyLjJWMjgzLjljMC0xNS05LjMtMjguNC0yMy40LTMzLjd6TTM1OCAyMTQuOGwtODUgMzEuOXYtNjguMmw4NS0zN3Y3My4zek0xNTQgMTA0LjFsMTAyLTM4LjIgMTAyIDM4LjJ2LjZsLTEwMiA0MS40LTEwMiA0MS40di0uNnptODQgMjkxLjFsLTg1IDQyLjV2LTc5LjFsODUtMzguOHY3NS40em0wLTExMmwtMTAyIDQxLjQtMTAyLTQxLjR2LS42bDEwMiAzOC4yIDEwMiAzOC4ydi42em0yNDAgMTEybC04NSA0Mi41di03OS4xbDg1LTM4Ljh2NzUuNHptMC0xMTJsLTEwMiA0MS40LTEwMiA0MS40di0uNmwxMDIgMzguMiAxMDIgMzguMnYuNnoiPjwvcGF0aD48L3N2Zz4K" height="20">][doc-url]
[<img alt="crates.io" src="https://img.shields.io/crates/v/memspan?style=for-the-badge&logo=data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0iaXNvLTg4NTktMSI/Pg0KPCEtLSBHZW5lcmF0b3I6IEFkb2JlIElsbHVzdHJhdG9yIDE5LjAuMCwgU1ZHIEV4cG9ydCBQbHVnLUluIC4gU1ZHIFZlcnNpb246IDYuMDAgQnVpbGQgMCkgIC0tPg0KPHN2ZyB2ZXJzaW9uPSIxLjEiIGlkPSJMYXllcl8xIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHhtbG5zOnhsaW5rPSJodHRwOi8vd3d3LnczLm9yZy8xOTk5L3hsaW5rIiB4PSIwcHgiIHk9IjBweCINCgkgdmlld0JveD0iMCAwIDUxMiA1MTIiIHhtbDpzcGFjZT0icHJlc2VydmUiPg0KPGc+DQoJPGc+DQoJCTxwYXRoIGQ9Ik0yNTYsMEwzMS41MjgsMTEyLjIzNnYyODcuNTI4TDI1Niw1MTJsMjI0LjQ3Mi0xMTIuMjM2VjExMi4yMzZMMjU2LDB6IE0yMzQuMjc3LDQ1Mi41NjRMNzQuOTc0LDM3Mi45MTNWMTYwLjgxDQoJCQlsMTU5LjMwMyw3OS42NTFWNDUyLjU2NHogTTEwMS44MjYsMTI1LjY2MkwyNTYsNDguNTc2bDE1NC4xNzQsNzcuMDg3TDI1NiwyMDIuNzQ5TDEwMS44MjYsMTI1LjY2MnogTTQzNy4wMjYsMzcyLjkxMw0KCQkJbC0xNTkuMzAzLDc5LjY1MVYyNDAuNDYxbDE1OS4zMDMtNzkuNjUxVjM3Mi45MTN6IiBmaWxsPSIjRkZGIi8+DQoJPC9nPg0KPC9nPg0KPGc+DQo8L2c+DQo8Zz4NCjwvZz4NCjxnPg0KPC9nPg0KPGc+DQo8L2c+DQo8Zz4NCjwvZz4NCjxnPg0KPC9nPg0KPGc+DQo8L2c+DQo8Zz4NCjwvZz4NCjxnPg0KPC9nPg0KPGc+DQo8L2c+DQo8Zz4NCjwvZz4NCjxnPg0KPC9nPg0KPGc+DQo8L2c+DQo8Zz4NCjwvZz4NCjxnPg0KPC9nPg0KPC9zdmc+DQo=" height="22">][crates-url]
[<img alt="crates.io" src="https://img.shields.io/crates/d/memspan?color=critical&logo=data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBzdGFuZGFsb25lPSJubyI/PjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIgImh0dHA6Ly93d3cudzMub3JnL0dyYXBoaWNzL1NWRy8xLjEvRFREL3N2ZzExLmR0ZCI+PHN2ZyB0PSIxNjQ1MTE3MzMyOTU5IiBjbGFzcz0iaWNvbiIgdmlld0JveD0iMCAwIDEwMjQgMTAyNCIgdmVyc2lvbj0iMS4xIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHAtaWQ9IjM0MjEiIGRhdGEtc3BtLWFuY2hvci1pZD0iYTMxM3guNzc4MTA2OS4wLmkzIiB3aWR0aD0iNDgiIGhlaWdodD0iNDgiIHhtbG5zOnhsaW5rPSJodHRwOi8vd3d3LnczLm9yZy8xOTk5L3hsaW5rIj48ZGVmcz48c3R5bGUgdHlwZT0idGV4dC9jc3MiPjwvc3R5bGU+PC9kZWZzPjxwYXRoIGQ9Ik00NjkuMzEyIDU3MC4yNHYtMjU2aDg1LjM3NnYyNTZoMTI4TDUxMiA3NTYuMjg4IDM0MS4zMTIgNTcwLjI0aDEyOHpNMTAyNCA2NDAuMTI4QzEwMjQgNzgyLjkxMiA5MTkuODcyIDg5NiA3ODcuNjQ4IDg5NmgtNTEyQzEyMy45MDQgODk2IDAgNzYxLjYgMCA1OTcuNTA0IDAgNDUxLjk2OCA5NC42NTYgMzMxLjUyIDIyNi40MzIgMzAyLjk3NiAyODQuMTYgMTk1LjQ1NiAzOTEuODA4IDEyOCA1MTIgMTI4YzE1Mi4zMiAwIDI4Mi4xMTIgMTA4LjQxNiAzMjMuMzkyIDI2MS4xMkM5NDEuODg4IDQxMy40NCAxMDI0IDUxOS4wNCAxMDI0IDY0MC4xOTJ6IG0tMjU5LjItMjA1LjMxMmMtMjQuNDQ4LTEyOS4wMjQtMTI4Ljg5Ni0yMjIuNzItMjUyLjgtMjIyLjcyLTk3LjI4IDAtMTgzLjA0IDU3LjM0NC0yMjQuNjQgMTQ3LjQ1NmwtOS4yOCAyMC4yMjQtMjAuOTI4IDIuOTQ0Yy0xMDMuMzYgMTQuNC0xNzguMzY4IDEwNC4zMi0xNzguMzY4IDIxNC43MiAwIDExNy45NTIgODguODMyIDIxNC40IDE5Ni45MjggMjE0LjRoNTEyYzg4LjMyIDAgMTU3LjUwNC03NS4xMzYgMTU3LjUwNC0xNzEuNzEyIDAtODguMDY0LTY1LjkyLTE2NC45MjgtMTQ0Ljk2LTE3MS43NzZsLTI5LjUwNC0yLjU2LTUuODg4LTMwLjk3NnoiIGZpbGw9IiNmZmZmZmYiIHAtaWQ9IjM0MjIiIGRhdGEtc3BtLWFuY2hvci1pZD0iYTMxM3guNzc4MTA2OS4wLmkwIiBjbGFzcz0iIj48L3BhdGg+PC9zdmc+&style=for-the-badge" height="22">][crates-url]
<img alt="license" src="https://img.shields.io/badge/License-Apache%202.0/MIT-blue.svg?style=for-the-badge&fontColor=white&logoColor=f5c076&logo=data:image/svg+xml;base64,PCFET0NUWVBFIHN2ZyBQVUJMSUMgIi0vL1czQy8vRFREIFNWRyAxLjEvL0VOIiAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KDTwhLS0gVXBsb2FkZWQgdG86IFNWRyBSZXBvLCB3d3cuc3ZncmVwby5jb20sIFRyYW5zZm9ybWVkIGJ5OiBTVkcgUmVwbyBNaXhlciBUb29scyAtLT4KPHN2ZyBmaWxsPSIjZmZmZmZmIiBoZWlnaHQ9IjgwMHB4IiB3aWR0aD0iODAwcHgiIHZlcnNpb249IjEuMSIgaWQ9IkNhcGFfMSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIiB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgdmlld0JveD0iMCAwIDI3Ni43MTUgMjc2LjcxNSIgeG1sOnNwYWNlPSJwcmVzZXJ2ZSIgc3Ryb2tlPSIjZmZmZmZmIj4KDTxnIGlkPSJTVkdSZXBvX2JnQ2FycmllciIgc3Ryb2tlLXdpZHRoPSIwIi8+Cg08ZyBpZD0iU1ZHUmVwb190cmFjZXJDYXJyaWVyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiLz4KDTxnIGlkPSJTVkdSZXBvX2ljb25DYXJyaWVyIj4gPGc+IDxwYXRoIGQ9Ik0xMzguMzU3LDBDNjIuMDY2LDAsMCw2Mi4wNjYsMCwxMzguMzU3czYyLjA2NiwxMzguMzU3LDEzOC4zNTcsMTM4LjM1N3MxMzguMzU3LTYyLjA2NiwxMzguMzU3LTEzOC4zNTcgUzIxNC42NDgsMCwxMzguMzU3LDB6IE0xMzguMzU3LDI1OC43MTVDNzEuOTkyLDI1OC43MTUsMTgsMjA0LjcyMywxOCwxMzguMzU3UzcxLjk5MiwxOCwxMzguMzU3LDE4IHMxMjAuMzU3LDUzLjk5MiwxMjAuMzU3LDEyMC4zNTdTMjA0LjcyMywyNTguNzE1LDEzOC4zNTcsMjU4LjcxNXoiLz4gPHBhdGggZD0iTTE5NC43OTgsMTYwLjkwM2MtNC4xODgtMi42NzctOS43NTMtMS40NTQtMTIuNDMyLDIuNzMyYy04LjY5NCwxMy41OTMtMjMuNTAzLDIxLjcwOC0zOS42MTQsMjEuNzA4IGMtMjUuOTA4LDAtNDYuOTg1LTIxLjA3OC00Ni45ODUtNDYuOTg2czIxLjA3Ny00Ni45ODYsNDYuOTg1LTQ2Ljk4NmMxNS42MzMsMCwzMC4yLDcuNzQ3LDM4Ljk2OCwyMC43MjMgYzIuNzgyLDQuMTE3LDguMzc1LDUuMjAxLDEyLjQ5NiwyLjQxOGM0LjExOC0yLjc4Miw1LjIwMS04LjM3NywyLjQxOC0xMi40OTZjLTEyLjExOC0xNy45MzctMzIuMjYyLTI4LjY0NS01My44ODItMjguNjQ1IGMtMzUuODMzLDAtNjQuOTg1LDI5LjE1Mi02NC45ODUsNjQuOTg2czI5LjE1Miw2NC45ODYsNjQuOTg1LDY0Ljk4NmMyMi4yODEsMCw0Mi43NTktMTEuMjE4LDU0Ljc3OC0zMC4wMDkgQzIwMC4yMDgsMTY5LjE0NywxOTguOTg1LDE2My41ODIsMTk0Ljc5OCwxNjAuOTAzeiIvPiA8L2c+IDwvZz4KDTwvc3ZnPg==" height="22">

[<img alt="Discord" src="https://img.shields.io/discord/835936528140206122?style=for-the-badge&logo=discord&logoColor=white&label=Discord&color=7289da" height="22">][discord]

</div>

## Quick start

```rust
let src = b"   hello, world";

// Skip leading whitespace — dispatches to AVX2 / NEON / SIMD128 at runtime.
let n = memspan::skip_whitespace(src);
assert_eq!(n, 3);

// Find the first comma.
let comma = memspan::skip_until(src, b',');
assert_eq!(comma, Some(8));
```

## Overview

`memspan` provides zero-allocation, `no_std`-compatible functions to skip,
count, and locate bytes in ASCII character classes, dispatching to the best
available SIMD backend at runtime:

| Architecture | Dispatch order |
|---|---|
| x86\_64 | AVX-512 (Ice Lake set) → AVX2 (x86-64-v3) → SSE2 → scalar (see `Tier::assume_ice_lake` / `Tier::assume_x86_64_v3` for the feature lists; scalar only without `sse2`, e.g. `x86_64-unknown-none`) |
| x86 | SSE2 → scalar (scalar only without `sse2` at compile time, e.g. i586) |
| aarch64 | NEON → scalar (scalar only without `neon` at compile time, e.g. `aarch64-unknown-none-softfloat`) |
| wasm32 | SIMD128 → scalar |
| other | scalar |

## Installation

```toml
[dependencies]
memspan = "0.3"
```

For `no_std` without an allocator:

```toml
[dependencies]
memspan = { version = "0.3", default-features = false }
```

## Built-in classes

All class functions return the byte length of the longest matching prefix.

| Function | Matches |
|---|---|
| `skip_whitespace` | ` `, `\t`, `\r`, `\n` |
| `skip_digits` | `0`–`9` |
| `skip_hex_digits` | `0`–`9`, `a`–`f`, `A`–`F` |
| `skip_octal_digits` | `0`–`7` |
| `skip_binary` | `0`, `1` |
| `skip_alpha` | `a`–`z`, `A`–`Z` |
| `skip_alphanumeric` | `a`–`z`, `A`–`Z`, `0`–`9` |
| `skip_ident_start` | `a`–`z`, `A`–`Z`, `_` |
| `skip_ident` | `a`–`z`, `A`–`Z`, `0`–`9`, `_` |
| `skip_lower` | `a`–`z` |
| `skip_upper` | `A`–`Z` |
| `skip_ascii` | `0x00`–`0x7F` |
| `skip_non_ascii` | `0x80`–`0xFF` |
| `skip_ascii_graphic` | `0x21`–`0x7E` (printable non-space) |
| `skip_ascii_control` | `0x00`–`0x1F`, `0x7F` |
| `skip_tchar` | RFC 9110 `tchar`, the bytes of a token |
| `skip_field_content` | RFC 9110 field-content: `\t`, `0x20`–`0x7E`, `0x80`–`0xFF` |

## Generic operations

`skip_while`, `skip_until`, `skip_until_or_non_ascii`, `count_matches`, and
`find_last` accept any [`Needles`] value — a single `u8`, a fixed-size array
`[u8; N]`, or a `&[u8]` slice. `skip_until_or_non_ascii` also stops at the
first non-ASCII byte, for a lexer that validates UTF-8 where the scan stops.
`skip_until_pair` finds the first place where two given bytes stand side by
side, such as a CRLF:

```rust
// Skip while any of several bytes match.
let n = memspan::skip_while(b"  ,\t ok", [b' ', b',', b'\t']);
assert_eq!(n, 5);

// Find the first occurrence of any needle — like memchr but multi-byte.
let pos = memspan::skip_until(b"hello\nworld", b'\n');
assert_eq!(pos, Some(5));

// Stop at a needle or at the first non-ASCII byte, whichever comes first.
let stop = memspan::skip_until_or_non_ascii("ab\u{e9}\"".as_bytes(), *b"\"\\");
assert_eq!(stop, Some(2));

// Find the first CRLF.
let crlf = memspan::skip_until_pair(b"Host: a\r\n\r\n", b'\r', b'\n');
assert_eq!(crlf, Some(7));

// Count every newline in a buffer.
let lines = memspan::count_matches(b"a\nb\nc\n", b'\n');
assert_eq!(lines, 3);

// Find the rightmost match.
let last = memspan::find_last(b"\"hello\"", b'"');
assert_eq!(last, Some(6));
```

`ascii_str` gives a slice as a `&str`, if every byte of it is ASCII. For the short
pieces that a parser cuts out, such as a field's name, it costs less than
`core::str::from_utf8`:

```rust
assert_eq!(memspan::ascii_str(b"content-type"), Some("content-type"));
assert_eq!(memspan::ascii_str("caf\u{e9}".as_bytes()), None);
```

## Writing into spare capacity

`ByteWriter` and `StrWriter` write into a `Room`, which a caller lends with
`Room::new` out of a `&mut [u8]`, or with `Room::uninit` out of a
`&mut [MaybeUninit<u8>]`.
`push` appends the whole input or leaves the room unchanged. `push_until`
and `push_until_in` copy as much as fits before the first byte of a class,
either standalone or inside an entered region. For `StrWriter`
the class must be ASCII and only whole characters count. The scan may
overwrite spare bytes, but it never makes one uninitialized, so whoever lent a
`&mut [u8]` can read all of it again. Of bytes lent with `Room::uninit`, only
the written part is initialized for sure.

```rust
use memspan::{ByteWriter, Room};

let mut buf = [0; 4];
let mut writer = ByteWriter::new(Room::new(&mut buf));
assert!(writer.push(b"\xff\x00"));
assert!(!writer.push(b"abc"));
let (bytes, spare) = writer.into_parts();
assert_eq!(bytes, b"\xff\x00");
assert_eq!(spare.len(), 2);
```

## Tiers

The scans above run at `Tier::current()`. Under `std` that is the highest tier
the CPU supports, detected on first use and then cached; without `std` it is
the highest tier the build's target features prove. Every scan has a `*_with`
twin that takes the `Tier` as its first argument, so a hot loop can take the
tier once and pass it to every scan:

```rust
use memspan::{Tier, TierKind, skip_until_with, skip_whitespace_with};

// Once, outside the loop. Capping is optional: this one rules out the
// AVX-512 kernels, and changes nothing where they would not run anyway.
let tier = Tier::current().at_most(TierKind::Avx2);

let fields: [&[u8]; 2] = [b"Host: example.com", b"Accept:  */*"];
let values: [&[u8]; 2] = [b"example.com", b"*/*"];
for (field, value) in fields.into_iter().zip(values) {
    let colon = skip_until_with(tier, field, b':').unwrap();
    let rest = &field[colon + 1..];
    assert_eq!(&rest[skip_whitespace_with(tier, rest)..], value);
}

// A tier changes which kernels run, never the answer.
assert_eq!(skip_until_with(Tier::scalar(), b"Host: example.com", b':'), Some(4));
```

The other safe constructors are `Tier::scalar()`, which runs on every target,
`Tier::baseline()`, the highest tier the compile-time target features prove,
and, under `std`, `Tier::detect()`, which asks the CPU on every call. On
x86\_64 the `unsafe` `Tier::assume_x86_64_v3()` and `Tier::assume_ice_lake()` skip the
check: the caller promises that the tier's features are there on every CPU that
runs a scan at that tier, a `Tier::dispatch` on it, or a `Scanner` it handed out.

The AVX2 tier requires the `x86-64-v3` feature set and the AVX-512 tier requires
the full Ice Lake feature set; see `Tier::assume_x86_64_v3` and
`Tier::assume_ice_lake` for the exact lists. Older x86\_64 CPUs lacking any
`x86-64-v3` feature run the SSE2 tier, and earlier AVX-512 CPUs (Skylake-SP,
Cascade Lake) run the AVX2 tier.

### Enter-once SIMD dispatch

Multi-call parser loops (such as scanning every header line in an HTTP request)
can enter the active tier's `#[target_feature]` region **once** through
`Tier::dispatch` (or `memspan::dispatch`) and `WithTier`, without any `unsafe`
in caller code. Mark `WithTier::call` (and hot inner scan helpers)
`#[inline(always)]` so LLVM compiles the entire loop inside one SIMD region,
with one tier check. The common scans then run without a call, which the docs of
`Scanner` list, and LLVM can keep constant tables in registers across them:

```rust
use memspan::{Scanner, Tier, WithTier};

struct HeaderCounter<'a>(&'a [u8]);

impl WithTier for HeaderCounter<'_> {
    type Output = usize;

    #[inline(always)]
    fn call<S: Scanner>(self, scan: S) -> usize {
        let mut rest = self.0;
        let mut lines = 0;
        while !rest.is_empty() {
            let name = scan.skip_tchar(rest);
            let Some(after_name) = rest.get(name..) else { break };
            let Some(after_colon) = after_name.strip_prefix(b":") else { break };
            let val = scan.skip_field_content(after_colon);
            lines += 1;
            let Some(tail) = after_colon.get(val..) else { break };
            let nl = scan.skip_until_newline(tail);
            rest = tail.get(nl.saturating_add(1)..).unwrap_or(&[]);
        }
        lines
    }
}

let head = b"Host: example.com\r\nAccept: */*\r\n";
assert_eq!(Tier::current().dispatch(HeaderCounter(head)), 2);
```

Where matches stand close together, a search for each of them reads the same
bytes again and waits for the search before it. There, `Scanner::class_mask`
answers for 64 bytes at once, one bit for each byte that is in a class, and
`Scanner::positions` turns the bits into positions.

## Byte classes

A class is a type that implements `ClassSpec`. Its `CLASS` is a `Class`: some
single bytes and some inclusive ranges, built by `Class::new`, which returns
`None` for a range whose low end is above its high end, so the `match` below
fails the build on one. Because the class is a type, each scan's kernels are
compiled for it: small classes compile into constant-folded compares and range
checks, while larger classes (such as `tchar` and `field_content`) compile into
nibble-table lookup kernels on AVX-512, AVX2 (including 16–31 byte inputs via
128-bit `x86-64-v3`), NEON, and WASM SIMD128, and a 256-bit bitmap in scalar
and SSE2 paths.

`skip_while_class::<C>` returns the length of the leading run of bytes in `C`,
`skip_until_class::<C>` returns the index of the first byte in `C`, and
`first_of_class_16::<C>` does the same over a fixed 16-byte block at the
build's baseline without runtime dispatch:

```rust
use memspan::{Class, ClassSpec, first_of_class_16, skip_until_class, skip_while_class};

struct Ident;

impl ClassSpec for Ident {
    const CLASS: Class = match Class::new(b"_", &[(b'a', b'z'), (b'A', b'Z'), (b'0', b'9')]) {
        Some(class) => class,
        None => panic!("a range has its low end above its high end"),
    };
}

assert_eq!(skip_while_class::<Ident>(b"snake_case = 1"), 10);
assert_eq!(skip_until_class::<Ident>(b"  = x1"), Some(4));
assert_eq!(skip_until_class::<Ident>(b" = "), None);
assert_eq!(first_of_class_16::<Ident>(b"  = x1          "), 4);
assert_eq!(first_of_class_16::<Ident>(b"                "), 16);
```

`skip_tchar` and `skip_field_content` are two classes an HTTP parser needs:
RFC 9110's `tchar`, the bytes of a token such as a field name or a method, and
the bytes of field-content (HTAB, SP, VCHAR and obs-text), where a field value
ends at the first other byte, CR and LF among them:

```rust
use memspan::{skip_field_content, skip_tchar};

let line = b"Content-Type: text/html; charset=utf-8\r\n";
let name = skip_tchar(line);
assert_eq!(&line[..name], b"Content-Type");
assert_eq!(line[name], b':');

let rest = &line[name + 1..];
let value = skip_field_content(rest);
assert_eq!(&rest[..value], b" text/html; charset=utf-8");
assert_eq!(&rest[value..], b"\r\n");
```

Each of the four has a `*_with` twin that takes a `Tier`.

`skip_class!` is the shorthand: it writes the `ClassSpec` for you, and a
function that runs `skip_while_class` with it.

```rust
memspan::skip_class! {
    /// Skip whitespace and commas.
    pub fn skip_ws_and_comma(bytes = [b' ', b'\t', b'\r', b'\n', b',']);
}

memspan::skip_class! {
    /// Skip lowercase ASCII letters.
    pub fn skip_lowercase(ranges = [b'a'..=b'z']);
}

memspan::skip_class! {
    /// Skip alphanumeric plus common punctuation.
    pub fn skip_punct_ident(
        bytes  = [b'_', b'-', b'!', b'?'],
        ranges = [b'a'..=b'z', b'A'..=b'Z', b'0'..=b'9'],
    );
}

assert_eq!(skip_ws_and_comma(b"  , ok"), 4);
assert_eq!(skip_lowercase(b"abcXYZ"), 3);
assert_eq!(skip_punct_ident(b"hello-world! 42"), 12);
```

## Benchmarks

Throughput in GiB/s across input sizes, measured on GitHub Actions runners (2026-04-22, `--quick` Criterion runs).
Environments: aarch64 — macOS-latest (ARM64, NEON); x86\_64 — ubuntu-latest (X64, runtime AVX2 detection).

### aarch64 — NEON

| Function | 16 B | 32 B | 64 B | 256 B | 4 KiB | 64 KiB |
|---|---:|---:|---:|---:|---:|---:|
| `skip_binary` | 1.9 | 7.0 | 10.9 | 23.1 | 39.5 | 34.9 |
| `skip_octal_digits` | 2.2 | 7.3 | 12.3 | 27.5 | 41.0 | 45.9 |
| `skip_digits` | 2.2 | 7.3 | 10.6 | 26.7 | 39.9 | 44.8 |
| `skip_hex_digits` | 1.8 | 4.1 | 6.4 | 14.8 | 21.8 | 23.5 |
| `skip_alpha` | 2.3 | 5.8 | 10.4 | 23.1 | 32.6 | 37.6 |
| `skip_alphanumeric` | 1.8 | 4.3 | 6.8 | 14.9 | 19.7 | 23.1 |
| `skip_ident_start` | 1.5 | 3.4 | 6.1 | 12.5 | 24.4 | 23.3 |
| `skip_ident` | 1.3 | 3.8 | 5.6 | 13.2 | 16.6 | 17.8 |
| `skip_whitespace` | 1.9 | 4.5 | 7.0 | 15.2 | 20.2 | 19.0 |

### aarch64 — scalar fallback

| Function | 16 B | 32 B | 64 B | 256 B | 4 KiB | 64 KiB |
|---|---:|---:|---:|---:|---:|---:|
| `skip_binary` | 2.3 | 2.1 | 1.9 | 1.8 | 2.0 | 2.0 |
| `skip_octal_digits` | 1.7 | 2.2 | 2.0 | 1.9 | 2.1 | 2.1 |
| `skip_digits` | 1.9 | 2.3 | 2.2 | 2.3 | 2.4 | 2.2 |
| `skip_hex_digits` | 1.7 | 1.4 | 1.5 | 1.5 | 1.2 | 1.3 |
| `skip_alpha` | 2.3 | 2.5 | 2.2 | 1.9 | 1.9 | 1.9 |
| `skip_alphanumeric` | 1.8 | 1.8 | 1.7 | 1.5 | 1.6 | 1.6 |
| `skip_ident_start` | 1.9 | 1.9 | 1.9 | 1.7 | 1.9 | 2.0 |
| `skip_ident` | 1.5 | 1.6 | 1.5 | 1.5 | 1.6 | 1.6 |
| `skip_whitespace` | 1.4 | 1.6 | 1.8 | 1.6 | 1.8 | 1.8 |

### x86\_64 — AVX2

| Function | 16 B | 32 B | 64 B | 256 B | 4 KiB | 64 KiB |
|---|---:|---:|---:|---:|---:|---:|
| `skip_binary` | 2.0 | 2.5 | 4.7 | 15.8 | 60.7 | 88.4 |
| `skip_octal_digits` | 2.0 | 2.5 | 4.7 | 16.3 | 62.3 | 62.8 |
| `skip_digits` | 2.0 | 2.5 | 4.7 | 16.3 | 63.2 | 80.9 |
| `skip_hex_digits` | 1.4 | 1.7 | 3.1 | 10.3 | 33.2 | 38.3 |
| `skip_alpha` | 2.0 | 2.5 | 4.3 | 14.6 | 59.9 | 68.6 |
| `skip_alphanumeric` | 1.5 | 1.7 | 3.2 | 10.6 | 31.6 | 37.5 |
| `skip_ident_start` | 1.5 | 1.7 | 3.3 | 11.1 | 39.7 | 46.3 |
| `skip_ident` | 1.8 | 1.6 | 2.9 | 9.9 | 28.4 | 33.8 |
| `skip_whitespace` | 1.9 | 2.5 | 4.4 | 13.7 | 38.2 | 46.5 |

### x86\_64 — scalar fallback

| Function | 16 B | 32 B | 64 B | 256 B | 4 KiB | 64 KiB |
|---|---:|---:|---:|---:|---:|---:|
| `skip_binary` | 2.3 | 2.5 | 2.1 | 2.7 | 3.0 | 3.0 |
| `skip_octal_digits` | 2.2 | 2.4 | 2.1 | 2.6 | 3.0 | 3.0 |
| `skip_digits` | 2.1 | 2.5 | 2.1 | 2.7 | 3.0 | 3.0 |
| `skip_hex_digits` | 1.4 | 1.5 | 1.2 | 1.4 | 1.5 | 1.5 |
| `skip_alpha` | 2.1 | 1.8 | 1.8 | 1.7 | 1.8 | 1.8 |
| `skip_alphanumeric` | 1.3 | 1.4 | 1.2 | 1.4 | 1.5 | 1.5 |
| `skip_ident_start` | 1.3 | 1.4 | 1.2 | 1.4 | 1.5 | 1.5 |
| `skip_ident` | 1.3 | 1.4 | 1.3 | 1.4 | 1.5 | 1.5 |
| `skip_whitespace` | 1.8 | 1.5 | 1.3 | 1.9 | 2.0 | 2.0 |

### Generic dispatch (`skip_until` / `skip_while`)

| Function | Backend | 16 B | 32 B | 64 B | 256 B | 4 KiB | 64 KiB |
|---|---|---:|---:|---:|---:|---:|---:|
| `skip_until` | aarch64 NEON | 0.5 | 1.1 | 2.5 | 7.1 | 15.5 | 17.0 |
| `skip_until` | aarch64 scalar | 1.4 | 1.6 | 1.5 | 1.4 | 1.6 | 1.6 |
| `skip_until` | x86\_64 AVX2 | 0.5 | 0.7 | 1.3 | 4.9 | 25.8 | 36.9 |
| `skip_until` | x86\_64 scalar | 0.9 | 0.9 | 0.9 | 1.0 | 1.0 | 1.0 |
| `skip_while` | aarch64 NEON | 0.7 | 1.5 | 3.0 | 8.6 | 16.3 | 16.7 |
| `skip_while` | aarch64 scalar | 1.7 | 1.9 | 2.0 | 1.9 | 2.0 | 2.1 |
| `skip_while` | x86\_64 AVX2 | 0.7 | 0.8 | 1.4 | 5.2 | 26.6 | 37.1 |
| `skip_while` | x86\_64 scalar | 1.1 | 1.1 | 1.0 | 1.1 | 1.2 | 1.2 |

### `skip_class!` macro vs `skip_while`

| | Backend | 16 B | 32 B | 64 B | 256 B | 4 KiB | 64 KiB |
|---|---|---:|---:|---:|---:|---:|---:|
| `skip_class!` macro | aarch64 NEON | 2.0 | 4.4 | 6.9 | 13.5 | 16.7 | 18.2 |
| `skip_while` (array) | aarch64 NEON | 0.7 | 1.4 | 3.0 | 8.8 | 15.1 | 17.6 |
| `skip_class!` macro | x86\_64 AVX2 | 1.7 | 2.4 | 4.3 | 13.6 | 35.8 | 41.7 |
| `skip_while` (array) | x86\_64 AVX2 | 0.7 | 0.8 | 1.4 | 5.2 | 26.4 | 37.8 |

## Features

| Feature | Default | Description |
|---|---|---|
| `std` | ✓ | Link against the standard library |
| `alloc` | | Enable heap allocation without `std` |
| _(neither)_ | | Pure `no_std` / `no_alloc` |

#### License

`memspan` is dual-licensed under the MIT license and the Apache License (Version 2.0).

See [LICENSE-APACHE](LICENSE-APACHE), [LICENSE-MIT](LICENSE-MIT) for details.

Copyright (c) 2026 Al Liu.

[Github-url]: https://github.com/al8n/memspan/
[CI-url]: https://github.com/al8n/memspan/actions/workflows/ci.yml
[doc-url]: https://docs.rs/memspan
[crates-url]: https://crates.io/crates/memspan
[codecov-url]: https://app.codecov.io/gh/al8n/memspan/
[discord]: https://discord.gg/PwzU6zVzy5
