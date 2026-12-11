<div align="center">
<h1>memspan</h1>
</div>
<div align="center">

面向词法器和解析器的 SIMD 加速字节类扫描库。

[<img alt="github" src="https://img.shields.io/badge/github-al8n/memspan-8da0cb?style=for-the-badge&logo=Github" height="22">][Github-url]
<img alt="LoC" src="https://img.shields.io/endpoint?url=https%3A%2F%2Fgist.githubusercontent.com%2Fal8n%2F327b2a8aef9003246e45c6e47fe63937%2Fraw%2Fmemspan" height="22">
[<img alt="Build" src="https://img.shields.io/github/actions/workflow/status/al8n/memspan/ci.yml?logo=Github-Actions&style=for-the-badge" height="22">][CI-url]
[<img alt="codecov" src="https://img.shields.io/codecov/c/gh/al8n/memspan?style=for-the-badge&token=6R3QFWRWHL&logo=codecov" height="22">][codecov-url]

[<img alt="docs.rs" src="https://img.shields.io/badge/docs.rs-memspan-66c2a5?style=for-the-badge&labelColor=555555&logo=data:image/svg+xml;base64,PHN2ZyByb2xlPSJpbWciIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyIgdmlld0JveD0iMCAwIDUxMiA1MTIiPjxwYXRoIGZpbGw9IiNmNWY1ZjUiIGQ9Ik00ODguNiAyNTAuMkwzOTIgMjE0VjEwNS41YzAtMTUtOS4zLTI4LjQtMjMuNC0zMy43bC0xMDAtMzcuNWMtOC4xLTMuMS0xNy4xLTMuMS0yNS4zIDBsLTEwMCAzNy41Yy0xNC4xIDUuMy0yMy40IDE4LjctMjMuNCAzMy43VjIxNGwtOTYuNiAzNi4yQzkuMyAyNTUuNSAwIDI2OC45IDAgMjgzLjlWMzk0YzAgMTMuNiA3LjcgMjYuMSAxOS45IDMyLjJsMTAwIDUwYzEwLjEgNS4xIDIyLjEgNS4xIDMyLjIgMGwxMDMuOS01MiAxMDMuOSA1MmMxMC4xIDUuMSAyMi4xIDUuMSAzMi4yIDBsMTAwLTUwYzEyLjItNi4xIDE5LjktMTguNiAxOS45LTMyLjJWMjgzLjljMC0xNS05LjMtMjguNC0yMy40LTMzLjd6TTM1OCAyMTQuOGwtODUgMzEuOXYtNjguMmw4NS0zN3Y3My4zek0xNTQgMTA0LjFsMTAyLTM4LjIgMTAyIDM4LjJ2LjZsLTEwMiA0MS40LTEwMiA0MS40di0uNnptODQgMjkxLjFsLTg1IDQyLjV2LTc5LjFsODUtMzguOHY3NS40em0wLTExMmwtMTAyIDQxLjQtMTAyLTQxLjR2LS42bDEwMiAzOC4yIDEwMiAzOC4ydi42em0yNDAgMTEybC04NSA0Mi41di03OS4xbDg1LTM4Ljh2NzUuNHptMC0xMTJsLTEwMiA0MS40LTEwMiA0MS40di0uNmwxMDIgMzguMiAxMDIgMzguMnYuNnoiPjwvcGF0aD48L3N2Zz4K" height="20">][doc-url]
[<img alt="crates.io" src="https://img.shields.io/crates/v/memspan?style=for-the-badge&logo=data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0iaXNvLTg4NTktMSI/Pg0KPCEtLSBHZW5lcmF0b3I6IEFkb2JlIElsbHVzdHJhdG9yIDE5LjAuMCwgU1ZHIEV4cG9ydCBQbHVnLUluIC4gU1ZHIFZlcnNpb246IDYuMDAgQnVpbGQgMCkgIC0tPg0KPHN2ZyB2ZXJzaW9uPSIxLjEiIGlkPSJMYXllcl8xIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHhtbG5zOnhsaW5rPSJodHRwOi8vd3d3LnczLm9yZy8xOTk5L3hsaW5rIiB4PSIwcHgiIHk9IjBweCINCgkgdmlld0JveD0iMCAwIDUxMiA1MTIiIHhtbDpzcGFjZT0icHJlc2VydmUiPg0KPGc+DQoJPGc+DQoJCTxwYXRoIGQ9Ik0yNTYsMEwzMS41MjgsMTEyLjIzNnYyODcuNTI4TDI1Niw1MTJsMjI0LjQ3Mi0xMTIuMjM2VjExMi4yMzZMMjU2LDB6IE0yMzQuMjc3LDQ1Mi41NjRMNzQuOTc0LDM3Mi45MTNWMTYwLjgxDQoJCQlsMTU5LjMwMyw3OS42NTFWNDUyLjU2NHogTTEwMS44MjYsMTI1LjY2MkwyNTYsNDguNTc2bDE1NC4xNzQsNzcuMDg3TDI1NiwyMDIuNzQ5TDEwMS44MjYsMTI1LjY2MnogTTQzNy4wMjYsMzcyLjkxMw0KCQkJbC0xNTkuMzAzLDc5LjY1MVYyNDAuNDYxbDE1OS4zMDMtNzkuNjUxVjM3Mi45MTN6IiBmaWxsPSIjRkZGIi8+DQoJPC9nPg0KPC9nPg0KPGc+DQo8L2c+DQo8Zz4NCjwvZz4NCjxnPg0KPC9nPg0KPGc+DQo8L2c+DQo8Zz4NCjwvZz4NCjxnPg0KPC9nPg0KPGc+DQo8L2c+DQo8Zz4NCjwvZz4NCjxnPg0KPC9nPg0KPGc+DQo8L2c+DQo8Zz4NCjwvZz4NCjxnPg0KPC9nPg0KPGc+DQo8L2c+DQo8Zz4NCjwvZz4NCjxnPg0KPC9nPg0KPC9zdmc+DQo=" height="22">][crates-url]
[<img alt="crates.io" src="https://img.shields.io/crates/d/memspan?color=critical&logo=data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBzdGFuZGFsb25lPSJubyI/PjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIgImh0dHA6Ly93d3cudzMub3JnL0dyYXBoaWNzL1NWRy8xLjEvRFREL3N2ZzExLmR0ZCI+PHN2ZyB0PSIxNjQ1MTE3MzMyOTU5IiBjbGFzcz0iaWNvbiIgdmlld0JveD0iMCAwIDEwMjQgMTAyNCIgdmVyc2lvbj0iMS4xIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHAtaWQ9IjM0MjEiIGRhdGEtc3BtLWFuY2hvci1pZD0iYTMxM3guNzc4MTA2OS4wLmkzIiB3aWR0aD0iNDgiIGhlaWdodD0iNDgiIHhtbG5zOnhsaW5rPSJodHRwOi8vd3d3LnczLm9yZy8xOTk5L3hsaW5rIj48ZGVmcz48c3R5bGUgdHlwZT0idGV4dC9jc3MiPjwvc3R5bGU+PC9kZWZzPjxwYXRoIGQ9Ik00NjkuMzEyIDU3MC4yNHYtMjU2aDg1LjM3NnYyNTZoMTI4TDUxMiA3NTYuMjg4IDM0MS4zMTIgNTcwLjI0aDEyOHpNMTAyNCA2NDAuMTI4QzEwMjQgNzgyLjkxMiA5MTkuODcyIDg5NiA3ODcuNjQ4IDg5NmgtNTEyQzEyMy45MDQgODk2IDAgNzYxLjYgMCA1OTcuNTA0IDAgNDUxLjk2OCA5NC42NTYgMzMxLjUyIDIyNi40MzIgMzAyLjk3NiAyODQuMTYgMTk1LjQ1NiAzOTEuODA4IDEyOCA1MTIgMTI4YzE1Mi4zMiAwIDI4Mi4xMTIgMTA4LjQxNiAzMjMuMzkyIDI2MS4xMkM5NDEuODg4IDQxMy40NCAxMDI0IDUxOS4wNCAxMDI0IDY0MC4xOTJ6IG0tMjU5LjItMjA1LjMxMmMtMjQuNDQ4LTEyOS4wMjQtMTI4Ljg5Ni0yMjIuNzItMjUyLjgtMjIyLjcyLTk3LjI4IDAtMTgzLjA0IDU3LjM0NC0yMjQuNjQgMTQ3LjQ1NmwtOS4yOCAyMC4yMjQtMjAuOTI4IDIuOTQ0Yy0xMDMuMzYgMTQuNC0xNzguMzY4IDEwNC4zMi0xNzguMzY4IDIxNC43MiAwIDExNy45NTIgODguODMyIDIxNC40IDE5Ni45MjggMjE0LjRoNTEyYzg4LjMyIDAgMTU3LjUwNC03NS4xMzYgMTU3LjUwNC0xNzEuNzEyIDAtODguMDY0LTY1LjkyLTE2NC45MjgtMTQ0Ljk2LTE3MS43NzZsLTI5LjUwNC0yLjU2LTUuODg4LTMwLjk3NnoiIGZpbGw9IiNmZmZmZmYiIHAtaWQ9IjM0MjIiIGRhdGEtc3BtLWFuY2hvci1pZD0iYTMxM3guNzc4MTA2OS4wLmkwIiBjbGFzcz0iIj48L3BhdGg+PC9zdmc+&style=for-the-badge" height="22">][crates-url]
<img alt="license" src="https://img.shields.io/badge/License-Apache%202.0/MIT-blue.svg?style=for-the-badge&fontColor=white&logoColor=f5c076&logo=data:image/svg+xml;base64,PCFET0NUWVBFIHN2ZyBQVUJMSUMgIi0vL1czQy8vRFREIFNWRyAxLjEvL0VOIiAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KDTwhLS0gVXBsb2FkZWQgdG86IFNWRyBSZXBvLCB3d3cuc3ZncmVwby5jb20sIFRyYW5zZm9ybWVkIGJ5OiBTVkcgUmVwbyBNaXhlciBUb29scyAtLT4KPHN2ZyBmaWxsPSIjZmZmZmZmIiBoZWlnaHQ9IjgwMHB4IiB3aWR0aD0iODAwcHgiIHZlcnNpb249IjEuMSIgaWQ9IkNhcGFfMSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIiB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgdmlld0JveD0iMCAwIDI3Ni43MTUgMjc2LjcxNSIgeG1sOnNwYWNlPSJwcmVzZXJ2ZSIgc3Ryb2tlPSIjZmZmZmZmIj4KDTxnIGlkPSJTVkdSZXBvX2JnQ2FycmllciIgc3Ryb2tlLXdpZHRoPSIwIi8+Cg08ZyBpZD0iU1ZHUmVwb190cmFjZXJDYXJyaWVyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiLz4KDTxnIGlkPSJTVkdSZXBvX2ljb25DYXJyaWVyIj4gPGc+IDxwYXRoIGQ9Ik0xMzguMzU3LDBDNjIuMDY2LDAsMCw2Mi4wNjYsMCwxMzguMzU3czYyLjA2NiwxMzguMzU3LDEzOC4zNTcsMTM4LjM1N3MxMzguMzU3LTYyLjA2NiwxMzguMzU3LTEzOC4zNTcgUzIxNC42NDgsMCwxMzguMzU3LDB6IE0xMzguMzU3LDI1OC43MTVDNzEuOTkyLDI1OC43MTUsMTgsMjA0LjcyMywxOCwxMzguMzU3UzcxLjk5MiwxOCwxMzguMzU3LDE4IHMxMjAuMzU3LDUzLjk5MiwxMjAuMzU3LDEyMC4zNTdTMjA0LjcyMywyNTguNzE1LDEzOC4zNTcsMjU4LjcxNXoiLz4gPHBhdGggZD0iTTE5NC43OTgsMTYwLjkwM2MtNC4xODgtMi42NzctOS43NTMtMS40NTQtMTIuNDMyLDIuNzMyYy04LjY5NCwxMy41OTMtMjMuNTAzLDIxLjcwOC0zOS42MTQsMjEuNzA4IGMtMjUuOTA4LDAtNDYuOTg1LTIxLjA3OC00Ni45ODUtNDYuOTg2czIxLjA3Ny00Ni45ODYsNDYuOTg1LTQ2Ljk4NmMxNS42MzMsMCwzMC4yLDcuNzQ3LDM4Ljk2OCwyMC43MjMgYzIuNzgyLDQuMTE3LDguMzc1LDUuMjAxLDEyLjQ5NiwyLjQxOGM0LjExOC0yLjc4Miw1LjIwMS04LjM3NywyLjQxOC0xMi40OTZjLTEyLjExOC0xNy45MzctMzIuMjYyLTI4LjY0NS01My44ODItMjguNjQ1IGMtMzUuODMzLDAtNjQuOTg1LDI5LjE1Mi02NC45ODUsNjQuOTg2czI5LjE1Miw2NC45ODYsNjQuOTg1LDY0Ljk4NmMyMi4yODEsMCw0Mi43NTktMTEuMjE4LDU0Ljc3OC0zMC4wMDkgQzIwMC4yMDgsMTY5LjE0NywxOTguOTg1LDE2My41ODIsMTk0Ljc5OCwxNjAuOTAzeiIvPiA8L2c+IDwvZz4KDTwvc3ZnPg==" height="22">

[English][en-url] | 简体中文

</div>

## 快速开始

```rust
let src = b"   hello, world";

// 跳过前导空白字节——运行时自动分发到 AVX2 / NEON / SIMD128。
let n = memspan::skip_whitespace(src);
assert_eq!(n, 3);

// 查找第一个逗号的位置。
let comma = memspan::skip_until(src, b',');
assert_eq!(comma, Some(8));
```

## 概述

`memspan` 提供零分配、兼容 `no_std` 的函数，用于在 ASCII 字节类中跳过、计数和定位字节，并在运行时自动分发到最佳可用的 SIMD 后端：

| 架构 | 分发顺序 |
|---|---|
| x86\_64 | AVX-512（Ice Lake 级）→ AVX2 → SSE2 → 标量 |
| x86 | SSE2 → 标量 |
| aarch64 | NEON → 标量 |
| wasm32 | SIMD128 → 标量 |
| 其他 | 标量 |

## 安装

```toml
[dependencies]
memspan = "0.1"
```

不带分配器的 `no_std` 环境：

```toml
[dependencies]
memspan = { version = "0.1", default-features = false }
```

## 内置字节类

所有字节类函数均返回最长匹配前缀的字节长度。

| 函数 | 匹配字节 |
|---|---|
| `skip_whitespace` | ` `、`\t`、`\r`、`\n` |
| `skip_digits` | `0`–`9` |
| `skip_hex_digits` | `0`–`9`、`a`–`f`、`A`–`F` |
| `skip_octal_digits` | `0`–`7` |
| `skip_binary` | `0`、`1` |
| `skip_alpha` | `a`–`z`、`A`–`Z` |
| `skip_alphanumeric` | `a`–`z`、`A`–`Z`、`0`–`9` |
| `skip_ident_start` | `a`–`z`、`A`–`Z`、`_` |
| `skip_ident` | `a`–`z`、`A`–`Z`、`0`–`9`、`_` |
| `skip_lower` | `a`–`z` |
| `skip_upper` | `A`–`Z` |
| `skip_ascii` | `0x00`–`0x7F` |
| `skip_non_ascii` | `0x80`–`0xFF` |
| `skip_ascii_graphic` | `0x21`–`0x7E`（可打印非空格字符）|
| `skip_ascii_control` | `0x00`–`0x1F`、`0x7F` |
| `skip_tchar` | RFC 9110 的 `tchar`，即 token 的字节 |
| `skip_field_content` | RFC 9110 的 field-content：`\t`、`0x20`–`0x7E`、`0x80`–`0xFF` |

## 通用操作

`skip_while`、`skip_until`、`skip_until_or_non_ascii`、`count_matches` 和 `find_last` 接受任意 [`Needles`] 值——单个 `u8`、固定大小数组 `[u8; N]` 或 `&[u8]` 切片。`skip_until_or_non_ascii` 还会在第一个非 ASCII 字节处停下，适用于需要在扫描停止处校验 UTF-8 的词法分析器：

```rust
// 跳过匹配多个字节中任意一个的前缀。
let n = memspan::skip_while(b"  ,\t ok", [b' ', b',', b'\t']);
assert_eq!(n, 5);

// 查找任意针字节的第一次出现——类似 memchr 但支持多字节。
let pos = memspan::skip_until(b"hello\nworld", b'\n');
assert_eq!(pos, Some(5));

// 在针字节或第一个非 ASCII 字节处停下，以先出现者为准。
let stop = memspan::skip_until_or_non_ascii("ab\u{e9}\"".as_bytes(), *b"\"\\");
assert_eq!(stop, Some(2));

// 统计缓冲区中所有换行符。
let lines = memspan::count_matches(b"a\nb\nc\n", b'\n');
assert_eq!(lines, 3);

// 查找最右侧的匹配位置。
let last = memspan::find_last(b"\"hello\"", b'"');
assert_eq!(last, Some(6));
```

## 层级（Tier）

上面的扫描都运行在 `Tier::current()` 上。启用 `std` 时，它是 CPU 支持的最高层级，首次使用时检测并缓存；不启用 `std` 时，它是构建的目标特性所能证明的最高层级。每个扫描函数都有一个 `*_with` 版本，以 `Tier` 为第一个参数，因此热循环可以只取一次层级，再传给每次扫描：

```rust
use memspan::{Tier, TierKind, skip_until_with, skip_whitespace_with};

// 在循环外取一次。封顶是可选的：这里排除 AVX-512 内核，
// 在本来就不会运行它们的地方不起作用。
let tier = Tier::current().at_most(TierKind::Avx2);

let fields: [&[u8]; 2] = [b"Host: example.com", b"Accept:  */*"];
let values: [&[u8]; 2] = [b"example.com", b"*/*"];
for (field, value) in fields.into_iter().zip(values) {
    let colon = skip_until_with(tier, field, b':').unwrap();
    let rest = &field[colon + 1..];
    assert_eq!(&rest[skip_whitespace_with(tier, rest)..], value);
}

// 层级只决定运行哪些内核，从不改变结果。
assert_eq!(skip_until_with(Tier::scalar(), b"Host: example.com", b':'), Some(4));
```

其他安全的构造函数有：`Tier::scalar()`，在所有目标上都能运行；`Tier::baseline()`，编译期目标特性所能证明的最高层级；以及启用 `std` 时的 `Tier::detect()`，每次调用都询问 CPU。在 x86\_64 上，`unsafe` 的 `Tier::assume_avx2()` 和 `Tier::assume_avx512()` 跳过检测：调用方保证运行这些扫描的每个 CPU 都具备该层级的特性。

AVX-512 层级需要 Ice Lake 特性集：AVX2、AVX-512F、AVX-512BW 和 AVX-512VBMI2。更早的 AVX-512 CPU（Skylake-SP、Cascade Lake）在 512 位负载下会降频，它们运行 AVX2 层级。

## 字节类

字节类是一个实现了 `ClassSpec` 的类型。它的 `CLASS` 是一个 `Class`：若干单个字节和若干闭区间，由 `Class::new` 构造。若某个区间的下界大于上界，`Class::new` 返回 `None`，所以下面的 `match` 会让这样的区间在编译期报错。由于字节类是类型，每个扫描的内核都会针对它编译，其中的比较都成为常量。

`skip_while_class::<C>` 返回开头连续属于 `C` 的字节的长度，`skip_until_class::<C>` 返回第一个属于 `C` 的字节的下标：

```rust
use memspan::{Class, ClassSpec, skip_until_class, skip_while_class};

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
```

`skip_tchar` 和 `skip_field_content` 是 HTTP 解析器需要的两个字节类：RFC 9110 的 `tchar`，即字段名、方法名这类 token 的字节；以及 field-content 的字节（HTAB、SP、VCHAR 和 obs-text），字段值在第一个不属于这些的字节（包括 CR 和 LF）处结束：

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

这四个扫描函数都有一个以 `Tier` 为参数的 `*_with` 版本。

`skip_class!` 是简写：它替你写出 `ClassSpec`，以及一个用它运行 `skip_while_class` 的函数。

```rust
memspan::skip_class! {
    /// 跳过空白字符和逗号。
    pub fn skip_ws_and_comma(bytes = [b' ', b'\t', b'\r', b'\n', b',']);
}

memspan::skip_class! {
    /// 跳过 ASCII 小写字母。
    pub fn skip_lowercase(ranges = [b'a'..=b'z']);
}

memspan::skip_class! {
    /// 跳过字母数字及常见标点符号。
    pub fn skip_punct_ident(
        bytes  = [b'_', b'-', b'!', b'?'],
        ranges = [b'a'..=b'z', b'A'..=b'Z', b'0'..=b'9'],
    );
}

assert_eq!(skip_ws_and_comma(b"  , ok"), 4);
assert_eq!(skip_lowercase(b"abcXYZ"), 3);
assert_eq!(skip_punct_ident(b"hello-world! 42"), 12);
```

## Feature 标志

| Feature | 默认启用 | 说明 |
|---|---|---|
| `std` | ✓ | 链接标准库 |
| `alloc` | | 在无 `std` 环境中启用堆分配 |
| _（均不启用）_ | | 纯 `no_std` / `no_alloc` |

#### 许可证

`memspan` 采用 MIT 许可证和 Apache License（版本 2.0）双重授权。

详见 [LICENSE-APACHE](LICENSE-APACHE)、[LICENSE-MIT](LICENSE-MIT)。

Copyright (c) 2026 Al Liu.

[Github-url]: https://github.com/al8n/memspan/
[CI-url]: https://github.com/al8n/memspan/actions/workflows/ci.yml
[doc-url]: https://docs.rs/memspan
[crates-url]: https://crates.io/crates/memspan
[codecov-url]: https://app.codecov.io/gh/al8n/memspan/
[en-url]: https://github.com/al8n/memspan/tree/main/README.md
