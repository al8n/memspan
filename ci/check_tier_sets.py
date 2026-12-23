#!/usr/bin/env python3
"""Verify the x86_64 tier feature sets across `src/tier.rs`, `ci/cpu_tier.sh`,
rustc's own implications/CPU sets, and every kernel `#[target_feature]` site.

Run with `python3 ci/check_tier_sets.py` (no compilation — uses only Python and
`rustc --print cfg`); `--selftest` applies six mutations to temporary copies
and requires each to fail for its specific reason.

What this checks:
1. The `tier-set: x86-64-v3` and `tier-set: ice-lake` marker lists in
   `src/tier.rs` equal `ci/cpu_tier.sh rust avx2` and `rust avx512`, with no
   duplicates; and `ci/cpu_tier.sh flags` / `rustflags` match the authoritative
   Linux `/proc/cpuinfo` spellings and rustc flags.
2. `rustc --print cfg --target x86_64-unknown-linux-gnu -C target-feature=<+each>`
   for each list prints that exact list (after dropping known unstable baseline
   names `x87` and `lahfsahf`), proving each set is closed under rustc's
   implications.
3. The same rustc closure check holds for `X86_64_V3_ENABLE` (read from the
   first `#[target_feature]` of `src/skip/avx2.rs`) and `ICE_LAKE_ENABLE`
   (read from the first `#[target_feature]` of `src/skip/avx512.rs`).
4. Target CPU coverage:
   - `x86-64-v3` is a superset of the v3 list;
   - `icelake-client`, `icelake-server`, `znver4`, `sapphirerapids` are each a
     superset of the Ice Lake list;
   - `skylake-avx512` is NOT a superset of the Ice Lake list.
5. Every `#[target_feature(enable = "...")]` attribute literal and every
   literal passed to a `$feature:literal` macro parameter across `src/` matches
   the expected per-file count table, with no stray literals or unexpected
   files.
"""

from __future__ import annotations

import argparse
import collections
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

TARGET = "x86_64-unknown-linux-gnu"

# Nightly rustc prints these unstable x86_64 features in `--print cfg`. Any
# other unexpected feature will fail the check (intentionally red on the
# nightly canary so a person reads it).
KNOWN_UNSTABLE = frozenset({"x87", "lahfsahf"})

# Authoritative Rust -> Linux `/proc/cpuinfo` mapping (Linux
# `arch/x86/include/asm/cpufeatures.h`) for every member of the x86-64-v3 and
# Ice Lake sets.
RUST_TO_CPUINFO: dict[str, str] = {
    "aes": "aes",
    "avx": "avx",
    "avx2": "avx2",
    "avx512bitalg": "avx512_bitalg",
    "avx512bw": "avx512bw",
    "avx512cd": "avx512cd",
    "avx512dq": "avx512dq",
    "avx512f": "avx512f",
    "avx512ifma": "avx512ifma",
    "avx512vbmi": "avx512vbmi",
    "avx512vbmi2": "avx512_vbmi2",
    "avx512vl": "avx512vl",
    "avx512vnni": "avx512_vnni",
    "avx512vpopcntdq": "avx512_vpopcntdq",
    "bmi1": "bmi1",
    "bmi2": "bmi2",
    "cmpxchg16b": "cx16",
    "f16c": "f16c",
    "fma": "fma",
    "fxsr": "fxsr",
    "gfni": "gfni",
    "lzcnt": "abm",
    "movbe": "movbe",
    "pclmulqdq": "pclmulqdq",
    "popcnt": "popcnt",
    "sse": "sse",
    "sse2": "sse2",
    "sse3": "pni",
    "sse4.1": "sse4_1",
    "sse4.2": "sse4_2",
    "ssse3": "ssse3",
    "vaes": "vaes",
    "vpclmulqdq": "vpclmulqdq",
    "xsave": "xsave",
}

# Per-file expected counts of `#[target_feature(enable = ...)]` literals and
# `$feature:literal` macro arguments across `src/`. Keys are symbolic kinds:
#   "sse2"  -> literal "sse2"
#   "v3"    -> X86_64_V3_ENABLE (first attribute in src/skip/avx2.rs)
#   "il"    -> ICE_LAKE_ENABLE (first attribute in src/skip/avx512.rs)
#
# Each entry is (expected_direct_attr_counts, expected_macro_arg_counts).
EXPECTED_COUNTS: dict[str, tuple[dict[str, int], dict[str, int]]] = {
    "src/skip/avx2.rs": ({"v3": 30}, {}),
    "src/skip/avx512.rs": ({"il": 29}, {}),
    "src/needles/arch/x86.rs": ({"sse2": 1, "v3": 3, "il": 3}, {}),
    "src/scope.rs": ({"sse2": 15, "v3": 20, "il": 12}, {}),
    "src/skip/sse2.rs": ({"sse2": 28, "v3": 3}, {"sse2": 14}),
    "src/mask.rs": ({"sse2": 2, "v3": 3, "il": 5}, {}),
    "src/ascii.rs": ({"sse2": 2, "v3": 3, "il": 3}, {}),
}

V3_SUPERSET_CPUS = ("x86-64-v3",)
ICE_LAKE_SUPERSET_CPUS = (
    "icelake-client",
    "icelake-server",
    "znver4",
    "sapphirerapids",
)
ICE_LAKE_NON_SUPERSET_CPUS = ("skylake-avx512",)


class CheckFailure(Exception):
    """Raised on any violated tier-set invariant."""


def strip_rust_comments(source: str) -> str:
    """Replace Rust line and nested block comments with spaces while keeping
    string literals (regular and raw) intact."""
    out: list[str] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        # Line comment
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue
        # Block comment (nestable in Rust)
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            depth = 1
            out.append("  ")
            i += 2
            while i < n and depth > 0:
                if source[i] == "/" and i + 1 < n and source[i + 1] == "*":
                    depth += 1
                    out.append("  ")
                    i += 2
                elif source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    depth -= 1
                    out.append("  ")
                    i += 2
                else:
                    out.append("\n" if source[i] == "\n" else " ")
                    i += 1
            continue
        # Raw string literal: r"...", r#"..."#, br#"..."#, cr#"..."#
        if ch in ("r", "b", "c"):
            j = i
            if ch in ("b", "c") and j + 1 < n and source[j + 1] == "r":
                j += 1
            if source[j] == "r":
                # Make sure we are not in the middle of an identifier
                prev_ok = i == 0 or not (source[i - 1].isalnum() or source[i - 1] == "_")
                if prev_ok:
                    k = j + 1
                    hashes = 0
                    while k < n and source[k] == "#":
                        hashes += 1
                        k += 1
                    if k < n and source[k] == '"':
                        out.append(source[i : k + 1])
                        i = k + 1
                        end_delim = '"' + "#" * hashes
                        end_idx = source.find(end_delim, i)
                        if end_idx == -1:
                            out.append(source[i:])
                            return "".join(out)
                        out.append(source[i : end_idx + len(end_delim)])
                        i = end_idx + len(end_delim)
                        continue
        # Normal or byte/c string literal
        if ch == '"':
            out.append(ch)
            i += 1
            while i < n:
                c = source[i]
                out.append(c)
                i += 1
                if c == "\\" and i < n:
                    out.append(source[i])
                    i += 1
                elif c == '"':
                    break
            continue
        # Char literal (avoid confusing `'"'` with opening a string)
        if ch == "'" and i + 1 < n:
            # Distinguish char literal from lifetime: `'x'` or `'\...'`
            if source[i + 1] == "\\":
                k = i + 2
                while k < n and source[k] != "'" and source[k] != "\n":
                    k += 1
                if k < n and source[k] == "'":
                    out.append(source[i : k + 1])
                    i = k + 1
                    continue
            elif i + 2 < n and source[i + 2] == "'":
                out.append(source[i : i + 3])
                i += 3
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def parse_tier_rs_markers(tier_rs_path: pathlib.Path) -> tuple[list[str], list[str]]:
    """Read the `tier-set: x86-64-v3` and `tier-set: ice-lake` marker blocks."""
    text = tier_rs_path.read_text(encoding="utf-8")

    def extract(tag: str) -> list[str]:
        pattern = re.compile(
            rf"//\s*tier-set:\s*{re.escape(tag)}\s+begin\b(.*?)//\s*tier-set:\s*{re.escape(tag)}\s+end\b",
            re.DOTALL,
        )
        matches = pattern.findall(text)
        if len(matches) != 1:
            raise CheckFailure(
                f"{tier_rs_path}: expected 1 `tier-set: {tag}` marker block, found {len(matches)}"
            )
        block = strip_rust_comments(matches[0])
        names = re.findall(r'"([^"]+)"', block)
        if not names:
            raise CheckFailure(f"{tier_rs_path}: `tier-set: {tag}` block is empty")
        dups = [k for k, v in collections.Counter(names).items() if v > 1]
        if dups:
            raise CheckFailure(f"{tier_rs_path}: duplicate features in `tier-set: {tag}`: {dups}")
        return names

    return extract("x86-64-v3"), extract("ice-lake")


def run_cpu_tier(script: pathlib.Path, *args: str) -> str:
    completed = subprocess.run(
        ["bash", str(script), *args],
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise CheckFailure(
            f"`bash {script} {' '.join(args)}` exited {completed.returncode}: "
            f"{completed.stderr.strip() or completed.stdout.strip()}"
        )
    return completed.stdout.strip()


def rustc_target_features(rustc: str, extra_args: list[str]) -> set[str]:
    cmd = [rustc, "--print", "cfg", "--target", TARGET, *extra_args]
    completed = subprocess.run(cmd, capture_output=True, text=True)
    if completed.returncode != 0:
        raise CheckFailure(
            f"`{' '.join(cmd)}` exited {completed.returncode}: "
            f"{completed.stderr.strip() or completed.stdout.strip()}"
        )
    feats = set(re.findall(r'^target_feature="([^"]+)"$', completed.stdout, re.MULTILINE))
    return feats - KNOWN_UNSTABLE


def parse_file_target_features(
    path: pathlib.Path,
) -> tuple[list[str], list[tuple[str, str]]]:
    """Return (direct_literals, macro_arg_literals) from a Rust source file.

    `direct_literals` holds every string literal in `#[target_feature(enable = "...")]`.
    `macro_arg_literals` holds `(macro_name, literal)` for every invocation of a
    macro whose body uses `#[target_feature(enable = $param)]` where `$param:literal`
    is a positional parameter of that macro arm.
    """
    code = strip_rust_comments(path.read_text(encoding="utf-8"))

    # Find every #[target_feature(...)] attribute in non-comment code.
    attr_re = re.compile(r"#\[\s*target_feature\s*\((.*?)\)\s*\]", re.DOTALL)
    direct_literals: list[str] = []
    macro_feature_vars: set[str] = set()

    for match in attr_re.finditer(code):
        body = match.group(1).strip()
        lit_m = re.fullmatch(r'enable\s*=\s*"([^"]*)"\s*,?', body)
        if lit_m:
            direct_literals.append(lit_m.group(1))
            continue
        var_m = re.fullmatch(r"enable\s*=\s*(\$[A-Za-z_][A-Za-z0-9_]*)\s*,?", body)
        if var_m:
            macro_feature_vars.add(var_m.group(1))
            continue
        raise CheckFailure(
            f"{path}: unrecognised `#[target_feature({body})]` attribute form"
        )

    macro_args: list[tuple[str, str]] = []
    if macro_feature_vars:
        macro_args = extract_macro_feature_args(path, code, macro_feature_vars)

    return direct_literals, macro_args


def find_matching_delim(text: str, start: int, open_ch: str, close_ch: str) -> int:
    """Return the index of the closing delimiter matching `text[start] == open_ch`."""
    depth = 0
    i = start
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == '"':
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                elif text[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise CheckFailure(f"unmatched `{open_ch}` starting at offset {start}")


def split_top_level_commas(text: str) -> list[str]:
    """Split a comma-separated token list at nesting depth 0."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == '"':
            buf.append(ch)
            i += 1
            while i < n:
                buf.append(text[i])
                if text[i] == "\\" and i + 1 < n:
                    i += 1
                    buf.append(text[i])
                elif text[i] == '"':
                    i += 1
                    break
                i += 1
            continue
        if ch in "([{":
            depth += 1
            buf.append(ch)
        elif ch in ")]}":
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def extract_macro_feature_args(
    path: pathlib.Path, code: str, feature_vars: set[str]
) -> list[tuple[str, str]]:
    """Locate every macro_rules! arm that threads a `$var:literal` into
    `#[target_feature(enable = $var)]` and extract the literal argument from
    every matching invocation in the file."""
    results: list[tuple[str, str]] = []
    macro_def_re = re.compile(r"\bmacro_rules!\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{")

    # Track spans of macro_rules! bodies so we do not match recursive macro calls
    # or rule patterns inside the definition itself.
    def_spans: list[tuple[int, int]] = []
    # List of (macro_name, expected_arg_count, feature_arg_index)
    tracked_arms: list[tuple[str, int, int]] = []

    for m in macro_def_re.finditer(code):
        macro_name = m.group(1)
        brace_open = m.end() - 1
        brace_close = find_matching_delim(code, brace_open, "{", "}")
        def_spans.append((m.start(), brace_close + 1))
        body = code[brace_open + 1 : brace_close]

        # Walk top-level arms: `(<pattern>) => { <expansion> };`
        pos = 0
        blen = len(body)
        while pos < blen:
            while pos < blen and body[pos].isspace():
                pos += 1
            if pos >= blen:
                break
            if body[pos] != "(":
                raise CheckFailure(
                    f"{path}: unexpected token in macro_rules! {macro_name} at offset {pos}"
                )
            pat_end = find_matching_delim(body, pos, "(", ")")
            pat = body[pos + 1 : pat_end]
            pos = pat_end + 1
            arrow = re.match(r"\s*=>\s*([\{\(\[])", body[pos:])
            if not arrow:
                raise CheckFailure(
                    f"{path}: expected `=>` in macro_rules! {macro_name}"
                )
            open_d = arrow.group(1)
            close_d = {"{": "}", "(": ")", "[": "]"}[open_d]
            exp_open = pos + arrow.end() - 1
            exp_close = find_matching_delim(body, exp_open, open_d, close_d)
            expansion = body[exp_open + 1 : exp_close]
            pos = exp_close + 1
            while pos < blen and body[pos] in " \t\r\n;":
                pos += 1

            # Check whether this arm's expansion contains #[target_feature(enable = $var)]
            used = re.findall(
                r"#\[\s*target_feature\s*\(\s*enable\s*=\s*(\$[A-Za-z_][A-Za-z0-9_]*)\s*,?\s*\)\s*\]",
                expansion,
                re.DOTALL,
            )
            for var in used:
                if var not in feature_vars:
                    continue
                params = split_top_level_commas(pat)
                matched_idx = None
                for idx, param in enumerate(params):
                    pm = re.fullmatch(
                        rf"{re.escape(var)}\s*:\s*literal", param.strip()
                    )
                    if pm:
                        matched_idx = idx
                        break
                if matched_idx is None:
                    raise CheckFailure(
                        f"{path}: macro `{macro_name}` uses `{var}` in `#[target_feature]` "
                        f"but its arm pattern `({pat})` does not declare `{var}:literal` "
                        "as a positional parameter"
                    )
                tracked_arms.append((macro_name, len(params), matched_idx))

    if not tracked_arms:
        raise CheckFailure(
            f"{path}: found `#[target_feature(enable = $var)]` for {sorted(feature_vars)} "
            "outside any recognised `macro_rules!` arm"
        )

    def inside_def(idx: int) -> bool:
        return any(s <= idx < e for s, e in def_spans)

    # Scan invocations of each tracked macro outside macro_rules! definitions.
    by_name: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
    for name, arity, feat_idx in tracked_arms:
        by_name[name].append((arity, feat_idx))

    for name, arms in by_name.items():
        call_re = re.compile(rf"\b{re.escape(name)}\s*!\s*([\(\[\{{])")
        for m in call_re.finditer(code):
            if inside_def(m.start()):
                continue
            open_d = m.group(1)
            close_d = {"(": ")", "[": "]", "{": "}"}[open_d]
            open_pos = m.end() - 1
            close_pos = find_matching_delim(code, open_pos, open_d, close_d)
            arg_text = code[open_pos + 1 : close_pos]
            args = split_top_level_commas(arg_text)
            for arity, feat_idx in arms:
                if len(args) != arity:
                    continue
                # Skip arms whose first argument is a keyword like `generic_while ...`
                # (those have fewer commas and won't match a 4-arg arm, but check literal anyway)
                tok = args[feat_idx].strip()
                lit_m = re.fullmatch(r'"([^"]*)"', tok)
                if not lit_m:
                    raise CheckFailure(
                        f"{path}: `{name}!({arg_text.strip()})` passed non-literal "
                        f"`{tok}` as feature argument #{feat_idx + 1}"
                    )
                results.append((name, lit_m.group(1)))

    return results


def check_repo(repo_root: pathlib.Path, rustc: str, toolchain_note: str | None) -> str:
    """Run all 5 checks against `repo_root`. Returns a Markdown summary on success."""
    tier_rs = repo_root / "src" / "tier.rs"
    cpu_tier = repo_root / "ci" / "cpu_tier.sh"

    # ── 1. tier.rs marker lists vs ci/cpu_tier.sh ───────────────────────────
    v3_tier_list, il_tier_list = parse_tier_rs_markers(tier_rs)
    v3_tier_set = set(v3_tier_list)
    il_tier_set = set(il_tier_list)

    if not v3_tier_set.issubset(il_tier_set):
        raise CheckFailure(
            f"ice-lake list in src/tier.rs does not contain x86-64-v3: missing "
            f"{sorted(v3_tier_set - il_tier_set)}"
        )

    for tier_name, expected_set in (("avx2", v3_tier_set), ("avx512", il_tier_set)):
        rust_out = run_cpu_tier(cpu_tier, "rust", tier_name)
        cpu_rust_list = [x for x in rust_out.split(",") if x]
        dups = [k for k, v in collections.Counter(cpu_rust_list).items() if v > 1]
        if dups:
            raise CheckFailure(f"ci/cpu_tier.sh rust {tier_name}: duplicate entries {dups}")
        cpu_rust_set = set(cpu_rust_list)
        if cpu_rust_set != expected_set:
            missing = sorted(expected_set - cpu_rust_set)
            extra = sorted(cpu_rust_set - expected_set)
            raise CheckFailure(
                f"src/tier.rs vs ci/cpu_tier.sh rust {tier_name} mismatch: "
                f"missing from cpu_tier.sh={missing}, extra in cpu_tier.sh={extra}"
            )

        # Verify rustflags subcommand matches rust subcommand
        rf_out = run_cpu_tier(cpu_tier, "rustflags", tier_name)
        expected_rf = "-C target-feature=" + ",".join(f"+{f}" for f in cpu_rust_list)
        if rf_out != expected_rf:
            raise CheckFailure(
                f"ci/cpu_tier.sh rustflags {tier_name} mismatch: "
                f"got `{rf_out}`, expected `{expected_rf}`"
            )

        # Verify /proc/cpuinfo spelling column
        flags_out = run_cpu_tier(cpu_tier, "flags", tier_name)
        cpu_flags_list = flags_out.split()
        unknown_rust = sorted(f for f in cpu_rust_set if f not in RUST_TO_CPUINFO)
        if unknown_rust:
            raise CheckFailure(
                f"ci/cpu_tier.sh {tier_name}: features missing from RUST_TO_CPUINFO table: "
                f"{unknown_rust}"
            )
        expected_cpuinfo = {RUST_TO_CPUINFO[f] for f in cpu_rust_set}
        got_cpuinfo = set(cpu_flags_list)
        if len(cpu_flags_list) != len(got_cpuinfo):
            raise CheckFailure(f"ci/cpu_tier.sh flags {tier_name}: duplicate cpuinfo flags")
        if got_cpuinfo != expected_cpuinfo:
            missing = sorted(expected_cpuinfo - got_cpuinfo)
            extra = sorted(got_cpuinfo - expected_cpuinfo)
            raise CheckFailure(
                f"ci/cpu_tier.sh flags {tier_name} cpuinfo spelling mismatch: "
                f"missing={missing}, unexpected={extra}"
            )

    # Also verify sse2 and scalar subcommands stay sane.
    if run_cpu_tier(cpu_tier, "flags", "sse2") != "sse2":
        raise CheckFailure("ci/cpu_tier.sh flags sse2 must be `sse2`")
    if run_cpu_tier(cpu_tier, "rust", "sse2") != "sse2":
        raise CheckFailure("ci/cpu_tier.sh rust sse2 must be `sse2`")
    if run_cpu_tier(cpu_tier, "rustflags", "sse2") != "-C target-feature=+sse2":
        raise CheckFailure("ci/cpu_tier.sh rustflags sse2 must be `-C target-feature=+sse2`")
    if run_cpu_tier(cpu_tier, "flags", "scalar") != "":
        raise CheckFailure("ci/cpu_tier.sh flags scalar must be empty")
    if run_cpu_tier(cpu_tier, "rustflags", "scalar") != "":
        raise CheckFailure("ci/cpu_tier.sh rustflags scalar must be empty")

    # ── 2. rustc implication closure for both tier lists ────────────────────
    for label, feat_set in (("x86-64-v3", v3_tier_set), ("ice-lake", il_tier_set)):
        tf_arg = "-Ctarget-feature=" + ",".join(f"+{f}" for f in sorted(feat_set))
        closure = rustc_target_features(rustc, [tf_arg])
        if closure != feat_set:
            missing = sorted(feat_set - closure)
            extra = sorted(closure - feat_set)
            raise CheckFailure(
                f"rustc closure mismatch for {label} list: "
                f"missing={missing}, implied-but-unlisted={extra}"
            )

    # ── 3. rustc implication closure for X86_64_V3_ENABLE / ICE_LAKE_ENABLE ─
    avx2_direct, _ = parse_file_target_features(repo_root / "src/skip/avx2.rs")
    avx512_direct, _ = parse_file_target_features(repo_root / "src/skip/avx512.rs")
    if not avx2_direct:
        raise CheckFailure("src/skip/avx2.rs has no `#[target_feature]` attribute")
    if not avx512_direct:
        raise CheckFailure("src/skip/avx512.rs has no `#[target_feature]` attribute")

    v3_enable = avx2_direct[0]
    il_enable = avx512_direct[0]

    for label, literal, expected_set in (
        ("X86_64_V3_ENABLE", v3_enable, v3_tier_set),
        ("ICE_LAKE_ENABLE", il_enable, il_tier_set),
    ):
        parts = [p.strip() for p in literal.split(",") if p.strip()]
        if not parts:
            raise CheckFailure(f"{label} attribute literal is empty")
        tf_arg = "-Ctarget-feature=" + ",".join(f"+{p}" for p in parts)
        closure = rustc_target_features(rustc, [tf_arg])
        if closure != expected_set:
            missing = sorted(expected_set - closure)
            extra = sorted(closure - expected_set)
            raise CheckFailure(
                f"rustc closure mismatch for {label} (`{literal}`): "
                f"missing={missing}, extra={extra}"
            )

    # ── 4. Target CPU subset / non-subset checks ────────────────────────────
    cpu_rows: list[tuple[str, str, str]] = []
    for cpu in V3_SUPERSET_CPUS:
        cpu_feats = rustc_target_features(rustc, [f"-Ctarget-cpu={cpu}"])
        missing = sorted(v3_tier_set - cpu_feats)
        if missing:
            raise CheckFailure(
                f"target-cpu={cpu} lacks features required by x86-64-v3 list: {missing}"
            )
        cpu_rows.append((cpu, "superset of x86-64-v3 (18)", "ok"))

    for cpu in ICE_LAKE_SUPERSET_CPUS:
        cpu_feats = rustc_target_features(rustc, [f"-Ctarget-cpu={cpu}"])
        missing = sorted(il_tier_set - cpu_feats)
        if missing:
            raise CheckFailure(
                f"target-cpu={cpu} lacks features required by ice-lake list: {missing}"
            )
        cpu_rows.append((cpu, "superset of ice-lake (34)", "ok"))

    for cpu in ICE_LAKE_NON_SUPERSET_CPUS:
        cpu_feats = rustc_target_features(rustc, [f"-Ctarget-cpu={cpu}"])
        missing = sorted(il_tier_set - cpu_feats)
        if not missing:
            raise CheckFailure(
                f"target-cpu={cpu} unexpectedly contains the entire ice-lake list"
            )
        cpu_rows.append((cpu, f"lacks {len(missing)} ice-lake features", "ok"))

    # ── 5. Every #[target_feature] literal & macro arg across src/ ──────────
    literal_to_kind = {
        "sse2": "sse2",
        v3_enable: "v3",
        il_enable: "il",
    }

    src_root = repo_root / "src"
    seen_files: set[str] = set()
    file_summary: list[tuple[str, dict[str, int], dict[str, int]]] = []

    for rs_path in sorted(src_root.rglob("*.rs")):
        rel = rs_path.relative_to(repo_root).as_posix()
        direct, macro_args = parse_file_target_features(rs_path)
        if not direct and not macro_args:
            if rel in EXPECTED_COUNTS:
                raise CheckFailure(
                    f"{rel}: expected `#[target_feature]` sites per count table, found none"
                )
            continue
        seen_files.add(rel)
        if rel not in EXPECTED_COUNTS:
            raise CheckFailure(
                f"{rel}: unexpected file containing `#[target_feature]` "
                f"(direct={len(direct)}, macro_args={len(macro_args)})"
            )

        direct_counts: dict[str, int] = collections.Counter()
        for lit in direct:
            kind = literal_to_kind.get(lit)
            if kind is None:
                raise CheckFailure(
                    f"{rel}: stray `#[target_feature(enable = \"{lit}\")]` literal "
                    f"(expected one of \"sse2\", X86_64_V3_ENABLE, ICE_LAKE_ENABLE)"
                )
            direct_counts[kind] += 1

        macro_counts: dict[str, int] = collections.Counter()
        for macro_name, lit in macro_args:
            kind = literal_to_kind.get(lit)
            if kind is None:
                raise CheckFailure(
                    f"{rel}: stray macro argument `{macro_name}!(..., \"{lit}\")` "
                    f"(expected one of \"sse2\", X86_64_V3_ENABLE, ICE_LAKE_ENABLE)"
                )
            macro_counts[kind] += 1

        exp_direct, exp_macro = EXPECTED_COUNTS[rel]
        if dict(direct_counts) != exp_direct:
            raise CheckFailure(
                f"{rel}: direct `#[target_feature]` count mismatch: "
                f"got {dict(direct_counts)}, expected {exp_direct}"
            )
        if dict(macro_counts) != exp_macro:
            raise CheckFailure(
                f"{rel}: macro feature-argument count mismatch: "
                f"got {dict(macro_counts)}, expected {exp_macro}"
            )
        file_summary.append((rel, dict(direct_counts), dict(macro_counts)))

    missing_files = sorted(set(EXPECTED_COUNTS) - seen_files)
    if missing_files:
        raise CheckFailure(f"expected files missing from src/: {missing_files}")

    # Build Markdown summary
    rustc_ver = subprocess.run(
        [rustc, "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    lines = [
        "### tier-sets check",
        "",
        f"- rustc: `{rustc_ver}`" + (f" ({toolchain_note})" if toolchain_note else ""),
        f"- `x86-64-v3`: {len(v3_tier_set)} features (tier.rs == cpu_tier.sh == rustc closure == X86_64_V3_ENABLE closure)",
        f"- `ice-lake`: {len(il_tier_set)} features (tier.rs == cpu_tier.sh == rustc closure == ICE_LAKE_ENABLE closure)",
        "",
        "| target-cpu | check | status |",
        "|---|---|---|",
    ]
    for cpu, desc, status in cpu_rows:
        lines.append(f"| `{cpu}` | {desc} | {status} |")
    lines.extend(
        [
            "",
            "| file | direct attributes | macro arguments |",
            "|---|---|---|",
        ]
    )
    for rel, d_cnt, m_cnt in file_summary:
        lines.append(f"| `{rel}` | `{d_cnt}` | `{m_cnt}` |")
    return "\n".join(lines)


def copy_repo_subset(src_root: pathlib.Path, dst_root: pathlib.Path) -> None:
    """Copy `src/` and `ci/cpu_tier.sh` into a temporary tree for mutation tests."""
    shutil.copytree(src_root / "src", dst_root / "src")
    (dst_root / "ci").mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_root / "ci" / "cpu_tier.sh", dst_root / "ci" / "cpu_tier.sh")


def selftest(repo_root: pathlib.Path, rustc: str) -> None:
    """Prove all six mutations fail for their specific reasons."""
    # First confirm the real tree passes so an always-failing check cannot pass selftest.
    check_repo(repo_root, rustc, toolchain_note=None)

    def expect_mutation_fails(
        label: str,
        mutate,
        expected_substring: str,
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="memspan-tier-sets-") as tmp:
            tmp_root = pathlib.Path(tmp)
            copy_repo_subset(repo_root, tmp_root)
            mutate(tmp_root)
            try:
                check_repo(tmp_root, rustc, toolchain_note=None)
            except CheckFailure as err:
                msg = str(err)
                if expected_substring not in msg:
                    raise CheckFailure(
                        f"selftest `{label}` failed for the wrong reason:\n"
                        f"  expected substring: {expected_substring!r}\n"
                        f"  actual error:       {msg}"
                    ) from err
                print(f"  [ok] {label} -> caught: {msg}")
                return
            raise CheckFailure(f"selftest `{label}` unexpectedly PASSED")

    # 1. A member dropped from a tier.rs list.
    def mut_drop_tier_member(root: pathlib.Path) -> None:
        p = root / "src" / "tier.rs"
        text = p.read_text(encoding="utf-8")
        marker = '"movbe",'
        idx = text.find(marker)
        assert idx != -1, "anchor not found"
        p.write_text(text[:idx] + text[idx + len(marker) :], encoding="utf-8")

    expect_mutation_fails(
        "1. member dropped from tier.rs list",
        mut_drop_tier_member,
        "src/tier.rs vs ci/cpu_tier.sh rust avx2 mismatch",
    )

    # 2. A misspelt cpuinfo name in ci/cpu_tier.sh.
    def mut_misspell_cpuinfo(root: pathlib.Path) -> None:
        p = root / "ci" / "cpu_tier.sh"
        text = p.read_text(encoding="utf-8")
        new_text, count = re.subn(
            r"^avx512vbmi2 avx512_vbmi2$",
            "avx512vbmi2 avx512vbmi2",
            text,
            count=1,
            flags=re.MULTILINE,
        )
        assert count == 1, "anchor not found"
        p.write_text(new_text, encoding="utf-8")

    expect_mutation_fails(
        "2. misspelt cpuinfo name",
        mut_misspell_cpuinfo,
        "cpuinfo spelling mismatch",
    )

    # 3. A stray attribute literal.
    def mut_stray_attr(root: pathlib.Path) -> None:
        p = root / "src" / "skip" / "avx2.rs"
        text = p.read_text(encoding="utf-8")
        # Mutate the SECOND attribute so X86_64_V3_ENABLE (first) stays intact.
        matches = list(re.finditer(r'#\[target_feature\(enable = "[^"]+"\)\]', text))
        assert len(matches) >= 2, "anchor not found"
        m = matches[1]
        new_text = text[: m.start()] + '#[target_feature(enable = "avx2")]' + text[m.end() :]
        p.write_text(new_text, encoding="utf-8")

    expect_mutation_fails(
        "3. stray attribute literal",
        mut_stray_attr,
        "stray `#[target_feature(enable = \"avx2\")]` literal",
    )

    # 4. A stray macro argument.
    def mut_stray_macro_arg(root: pathlib.Path) -> None:
        p = root / "src" / "skip" / "sse2.rs"
        text = p.read_text(encoding="utf-8")
        new_text, count = re.subn(
            r'skip_ascii_class!\(skip_binary, prefix_len_binary, binary_mask, "sse2"\)',
            'skip_ascii_class!(skip_binary, prefix_len_binary, binary_mask, "sse4.2")',
            text,
            count=1,
        )
        assert count == 1, "anchor not found"
        p.write_text(new_text, encoding="utf-8")

    expect_mutation_fails(
        "4. stray macro argument",
        mut_stray_macro_arg,
        'stray macro argument `skip_ascii_class!(..., "sse4.2")`',
    )

    # 5. A count off by one.
    def mut_count_off_by_one(root: pathlib.Path) -> None:
        p = root / "src" / "skip" / "sse2.rs"
        text = p.read_text(encoding="utf-8")
        p.write_text(
            text + '\n#[target_feature(enable = "sse2")] fn _extra_for_selftest() {}\n',
            encoding="utf-8",
        )

    expect_mutation_fails(
        "5. count off by one",
        mut_count_off_by_one,
        "direct `#[target_feature]` count mismatch",
    )

    # 6. A list that a named CPU lacks: add `aes` (valid, closed on its own,
    #    present in RUST_TO_CPUINFO, absent from `x86-64-v3`) consistently to
    #    tier.rs's x86-64-v3 list, cpu_tier.sh's v3 table, and every v3
    #    attribute in avx2.rs + x86.rs so checks 1-3 & 5 pass and check 4 bites.
    def mut_cpu_lacks_feature(root: pathlib.Path) -> None:
        tier_p = root / "src" / "tier.rs"
        t = tier_p.read_text(encoding="utf-8")
        t_new, c = re.subn(
            r"(// tier-set: x86-64-v3 begin\n)",
            r'\1      "aes",\n',
            t,
            count=1,
        )
        assert c == 1, "tier.rs anchor not found"
        tier_p.write_text(t_new, encoding="utf-8")

        sh_p = root / "ci" / "cpu_tier.sh"
        s = sh_p.read_text(encoding="utf-8")
        # Move `aes aes` from rows_ice_lake_extra into rows_v3_extra.
        s_new, c1 = re.subn(r"^aes aes\n", "", s, count=1, flags=re.MULTILINE)
        assert c1 == 1, "cpu_tier.sh aes anchor not found"
        s_new, c2 = re.subn(r"(rows_v3_extra\(\) \{\n  cat <<'EOF'\n)", r"\1aes aes\n", s_new, count=1)
        assert c2 == 1, "cpu_tier.sh v3 anchor not found"
        sh_p.write_text(s_new, encoding="utf-8")

        avx2_p = root / "src" / "skip" / "avx2.rs"
        v3_lit = parse_file_target_features(avx2_p)[0][0]
        v3_lit_aes = v3_lit + ",aes"
        for rel in ("src/skip/avx2.rs", "src/skip/sse2.rs", "src/needles/arch/x86.rs", "src/scope.rs", "src/mask.rs"):
            fp = root / rel
            ft = fp.read_text(encoding="utf-8")
            fp.write_text(ft.replace(f'"{v3_lit}"', f'"{v3_lit_aes}"'), encoding="utf-8")

    expect_mutation_fails(
        "6. list that a named CPU lacks",
        mut_cpu_lacks_feature,
        "target-cpu=x86-64-v3 lacks features required by x86-64-v3 list: ['aes']",
    )

    print("selftest passed: 6 of 6 mutations caught for their specific reasons")


def main() -> int:
    parser = argparse.ArgumentParser(description="Check memspan x86_64 tier feature sets.")
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Run six mutation tests on temporary copies and exit.",
    )
    parser.add_argument(
        "--toolchain-note",
        default=None,
        help="Optional toolchain label printed in the Markdown summary.",
    )
    parser.add_argument(
        "--rustc",
        default=os.environ.get("RUSTC", "rustc"),
        help="Path or name of the rustc binary (default: $RUSTC or `rustc`).",
    )
    args = parser.parse_args()

    repo_root = pathlib.Path(__file__).resolve().parent.parent
    try:
        if args.selftest:
            selftest(repo_root, args.rustc)
        else:
            summary = check_repo(repo_root, args.rustc, args.toolchain_note)
            print(summary)
    except CheckFailure as err:
        print(f"tier-sets check FAILED: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
