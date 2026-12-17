#!/usr/bin/env python3
"""Compare objdump disassembly of matched functions across base and head binaries.

Runs `objdump -d --no-show-raw-insn --demangle` per side, strips v0 crate
disambiguators `[hex]`, normalizes instruction addresses and RIP-relative /
section offsets, checks that every `--match` substring matches at least one
function on both sides (exiting 1 otherwise), and prints per-function
instruction counts, callees, and unified diffs.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

# Matches `crate_name[hex_hash]::` from v0 demangling without touching `[u8]`.
CRATE_HASH_RE = re.compile(r"(\b[A-Za-z_][A-Za-z0-9_]*)\[[0-9a-f]+\](?=::)")
FUNC_HEADER_RE = re.compile(r"^[0-9a-fA-F]+\s+<(.+)>:\s*$")
INSN_LINE_RE = re.compile(r"^\s*[0-9a-fA-F]+:\s*(.*?)\s*$")
# Matches `<raw_addr> <target_sym>` operand emitted by GNU objdump on branches/calls.
BRANCH_TARGET_RE = re.compile(r"^(\S+\s+)(?:0x)?[0-9a-fA-F]+\s+<(.+)>$")
# Matches `... # 5c60d <...>` or `... # 5c60d` objdump VA comment after whitespace.
COMMENT_VA_RE = re.compile(r"(\s#\s+)(?:0x)?[0-9a-fA-F]+\b")
RIP_REL_RE = re.compile(r"-?(?:0x)?[0-9a-fA-F]+\(%rip\)")
SECTION_OFF_RE = re.compile(r"<(\.[A-Za-z0-9_.]+)\+0x[0-9a-fA-F]+>")


def die(message: str) -> None:
    print(f"ab_disasm error: {message}", file=sys.stderr)
    sys.exit(1)


def strip_crate_hashes(text: str) -> str:
    return CRATE_HASH_RE.sub(r"\1", text)


def clean_callee_target(target: str) -> str:
    target = strip_crate_hashes(target)
    if target.endswith("+0x0"):
        target = target[:-4]
    return target


def normalize_instruction(raw_insn: str, cur_func: str) -> tuple[str, list[str]]:
    """Return `(normalized_line, callees_found)` for one disassembled instruction."""
    insn = strip_crate_hashes(raw_insn.strip())
    insn = COMMENT_VA_RE.sub(r"\1<addr>", insn)
    insn = RIP_REL_RE.sub("<rip>(%rip)", insn)
    insn = SECTION_OFF_RE.sub(r"<\1+off>", insn)

    comment_split = re.split(r"(\s+#\s+.*)", insn, maxsplit=1)
    code_part = comment_split[0].strip()
    comment_part = comment_split[1] if len(comment_split) > 1 else ""

    callees: list[str] = []
    parts = code_part.split(None, 1)
    mnemonic = parts[0] if parts else ""
    rest = parts[1].strip() if len(parts) > 1 else ""

    m_target = BRANCH_TARGET_RE.match(code_part)
    if m_target:
        prefix, target = m_target.group(1), m_target.group(2)
        target_clean = clean_callee_target(target)
        # Identify call targets or unconditional jumps outside the current function.
        is_self_jump = target_clean == cur_func or target_clean.startswith(f"{cur_func}+0x")
        if mnemonic.startswith("call"):
            callees.append(target_clean)
        elif mnemonic.startswith("jmp") and not is_self_jump and not target_clean.startswith("."):
            callees.append(target_clean)

        if target_clean.startswith(f"{cur_func}+0x"):
            off = target_clean[len(cur_func) :]
            target_disp = f"self{off}"
        elif target_clean == cur_func:
            target_disp = "self"
        else:
            target_disp = target_clean
        code_part = f"{prefix.strip()} <{target_disp}>"
    elif mnemonic.startswith("call") and rest:
        callees.append(f"indirect:{rest}")

    norm_parts = code_part.split(None, 1)
    if len(norm_parts) == 2:
        norm = f"{norm_parts[0]:<8} {' '.join(norm_parts[1].split())}{comment_part}"
    else:
        norm = f"{code_part}{comment_part}"
    return norm, callees


def parse_objdump(text: str) -> dict[str, tuple[list[str], list[str]]]:
    """Parse `objdump -d --no-show-raw-insn --demangle` into `{func: (insns, callees)}`."""
    funcs: dict[str, tuple[list[str], list[str]]] = {}
    cur_func: str | None = None
    cur_insns: list[str] = []
    cur_callees: list[str] = []
    seen_callees: set[str] = set()

    def flush() -> None:
        if cur_func is None:
            return
        name = cur_func
        if name in funcs:
            idx = 2
            while f"{name} #{idx}" in funcs:
                idx += 1
            name = f"{name} #{idx}"
        funcs[name] = (cur_insns, cur_callees)

    for raw_line in text.splitlines():
        m_hdr = FUNC_HEADER_RE.match(raw_line)
        if m_hdr:
            flush()
            cur_func = strip_crate_hashes(m_hdr.group(1))
            cur_insns = []
            cur_callees = []
            seen_callees = set()
            continue
        if cur_func is None:
            continue
        m_insn = INSN_LINE_RE.match(raw_line)
        if not m_insn:
            continue
        body = m_insn.group(1).strip()
        if not body or body == "...":
            continue
        norm, found_callees = normalize_instruction(body, cur_func)
        cur_insns.append(norm)
        for callee in found_callees:
            if callee not in seen_callees:
                seen_callees.add(callee)
                cur_callees.append(callee)

    flush()
    return funcs


def run_objdump(objdump_bin: str, exe: str) -> dict[str, tuple[list[str], list[str]]]:
    if not os.path.isfile(exe):
        die(f"executable not found: `{exe}`")
    cmd = [objdump_bin, "-d", "--no-show-raw-insn", "--demangle", exe]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        die(f"`{' '.join(cmd)}` failed ({proc.returncode}): {proc.stderr.strip()}")
    return parse_objdump(proc.stdout)


def select_matches(
    base_funcs: dict[str, tuple[list[str], list[str]]],
    head_funcs: dict[str, tuple[list[str], list[str]]],
    patterns: list[str],
) -> list[str]:
    selected: list[str] = []
    seen: set[str] = set()
    for pat in patterns:
        base_hits = [name for name in base_funcs if pat in name]
        head_hits = [name for name in head_funcs if pat in name]
        if not base_hits or not head_hits:
            missing_sides = []
            if not base_hits:
                missing_sides.append("base")
            if not head_hits:
                missing_sides.append("head")
            die(
                f"pattern `{pat}` matched 0 functions on {' and '.join(missing_sides)}"
            )
        for name in base_hits + head_hits:
            if name not in seen:
                seen.add(name)
                selected.append(name)
    return selected


def compare_binaries(
    base_exe: str,
    head_exe: str,
    patterns: list[str],
    objdump_bin: str = "objdump",
    callees_json: str | None = None,
) -> str:
    base_funcs = run_objdump(objdump_bin, base_exe)
    head_funcs = run_objdump(objdump_bin, head_exe)
    matched = select_matches(base_funcs, head_funcs, patterns)

    lines = [
        f"### Disassembly diff: `{os.path.basename(base_exe)}` vs `{os.path.basename(head_exe)}`",
        "",
        "| function | base insns | head insns | delta | base callees | head callees |",
        "|---|---:|---:|---:|---|---|",
    ]

    summary_json: dict[str, dict[str, object]] = {}
    diffs: list[str] = []

    for name in matched:
        b_insns, b_callees = base_funcs.get(name, ([], []))
        h_insns, h_callees = head_funcs.get(name, ([], []))
        b_count = len(b_insns)
        h_count = len(h_insns)
        delta_str = (
            f"{h_count - b_count:+d}"
            if (name in base_funcs and name in head_funcs)
            else ("head-only" if name not in base_funcs else "base-only")
        )
        b_c_str = ", ".join(f"`{c}`" for c in b_callees) if b_callees else "(none)"
        h_c_str = ", ".join(f"`{c}`" for c in h_callees) if h_callees else "(none)"
        lines.append(
            f"| `{name}` | {b_count} | {h_count} | {delta_str} | {b_c_str} | {h_c_str} |"
        )
        summary_json[name] = {
            "base_insns": b_count,
            "head_insns": h_count,
            "base_callees": b_callees,
            "head_callees": h_callees,
        }

        diff_lines = list(
            difflib.unified_diff(
                b_insns,
                h_insns,
                fromfile=f"base/{name}",
                tofile=f"head/{name}",
                lineterm="",
            )
        )
        if b_callees != h_callees:
            diffs.append(
                f"#### `{name}` (callee change: `{b_callees}` -> `{h_callees}`)\n"
            )
        else:
            diffs.append(f"#### `{name}`\n")
        if diff_lines:
            diffs.append("```diff\n" + "\n".join(diff_lines) + "\n```\n")
        else:
            diffs.append("Normalized instructions are identical.\n")

    if callees_json:
        with open(callees_json, "w", encoding="utf-8") as handle:
            json.dump(summary_json, handle, indent=2)

    lines.append("")
    lines.extend(diffs)
    return "\n".join(lines) + "\n"


def compare_callees_report(
    until_json_path: str,
    while_json_path: str,
    icount_json_path: str,
) -> str:
    """Compare bench `dispatch_dynamic` closure callees with `memspan-icount` rows."""
    with open(until_json_path, encoding="utf-8") as h:
        until_data = json.load(h)
    with open(while_json_path, encoding="utf-8") as h:
        while_data = json.load(h)
    with open(icount_json_path, encoding="utf-8") as h:
        icount_data = json.load(h)

    specs = [
        (until_data, "bench_graphql_ignored_workload", "row_graphql_ignored_dynamic"),
        (until_data, "bench_quote_or_escape_workload", "row_quote_or_escape_dynamic"),
        (until_data, "bench_comment_newline_workload", "row_comment_newline_dynamic"),
        (while_data, "bench_pretty_json_workload", "row_pretty_json_dynamic"),
        (while_data, "bench_single_byte_workload", "row_spaces_dynamic"),
    ]

    lines = [
        "### Bench `dispatch_dynamic` closures vs `memspan-icount` callee sets",
        "",
        "| workload | bench closure | icount row | base match | head match | bench callees (base / head) | icount callees (base / head) |",
        "|---|---|---|---:|---:|---|---|",
    ]

    def find_dynamic_closures(data: dict, bench_fn: str) -> list[tuple[str, dict]]:
        candidates = [
            (name, info)
            for name, info in data.items()
            if bench_fn in name and "Bencher" in name
        ]
        slice_hits = [
            (name, info)
            for name, info in candidates
            if any(
                "&[u8]" in c
                for c in info.get("base_callees", []) + info.get("head_callees", [])
            )
        ]
        return slice_hits or candidates

    def find_icount_row(row_fn: str) -> tuple[str | None, dict]:
        for name, info in icount_data.items():
            if row_fn in name:
                return name, info
        return None, {}

    def relevant_callees(callees: list[str]) -> list[str]:
        return sorted(
            {c for c in callees if "memspan::" in c or c.startswith("indirect:")}
        )

    all_matched = True
    for bench_data, bench_fn, icount_fn in specs:
        closures = find_dynamic_closures(bench_data, bench_fn)
        ic_name, ic_info = find_icount_row(icount_fn)
        if not closures or ic_name is None:
            all_matched = False
            lines.append(
                f"| `{bench_fn}` | `{len(closures)} candidates` | `{ic_name or 'MISSING'}` | no | no | - | - |"
            )
            continue

        ic_base = relevant_callees(ic_info.get("base_callees", []))
        ic_head = relevant_callees(ic_info.get("head_callees", []))
        matched_closure = None
        for cname, cinfo in closures:
            c_base = relevant_callees(cinfo.get("base_callees", []))
            c_head = relevant_callees(cinfo.get("head_callees", []))
            if c_base == ic_base and c_head == ic_head:
                matched_closure = (cname, cinfo)
                break
        cname, cinfo = matched_closure or closures[0]
        c_base = relevant_callees(cinfo.get("base_callees", []))
        c_head = relevant_callees(cinfo.get("head_callees", []))
        base_ok = c_base == ic_base
        head_ok = c_head == ic_head
        if not (base_ok and head_ok):
            all_matched = False
        lines.append(
            f"| `{bench_fn}` | `{cname}` | `{ic_name}` | "
            f"{'yes' if base_ok else 'no'} | {'yes' if head_ok else 'no'} | "
            f"`{cinfo.get('base_callees', [])}` / `{cinfo.get('head_callees', [])}` | "
            f"`{ic_info.get('base_callees', [])}` / `{ic_info.get('head_callees', [])}` |"
        )

    lines.append("")
    if all_matched:
        lines.append(
            "- callee verification: every `memspan-icount` F3 row reaches the same `memspan` (and indirect) callee set as its bench `dispatch_dynamic` closure on both base and head."
        )
    else:
        lines.append(
            "- callee verification: at least one `memspan-icount` row differs from its bench closure's `memspan` callee set; inspect the rows above."
        )
    return "\n".join(lines) + "\n"


def selftest() -> int:
    """Verify 1-instruction delta, changed callee, crate hash normalization, and unmatched exit 1."""
    failures: list[str] = []

    def expect(label: str, ok: bool, detail: str = "") -> None:
        print(f"  {'ok' if ok else 'FAILED'}: {label}")
        if not ok:
            failures.append(label)
            if detail:
                print(f"    {detail}")

    root = tempfile.mkdtemp(prefix="ab-disasm-selftest-")
    try:
        base_exe = os.path.join(root, "base.bin")
        head_exe = os.path.join(root, "head.bin")
        for p in (base_exe, head_exe):
            with open(p, "wb") as handle:
                handle.write(b"\x7fELF")

        base_dump = os.path.join(root, "base.dump")
        head_dump = os.path.join(root, "head.dump")
        with open(base_dump, "w", encoding="utf-8") as handle:
            handle.write(
                "0000000000041000 <memspan[1111aaaa]::skip::avx2::skip_until::<&[u8]>>:\n"
                "   41000:\tcmp    $0x10,%rdx\n"
                "   41004:\tjb     41010 <memspan[1111aaaa]::skip::avx2::skip_until::<&[u8]>+0x10>\n"
                "   41006:\tlea    0x1234(%rip),%rax        # 42241 <.rodata+0x100>\n"
                "   4100d:\tcall   30000 <memspan[1111aaaa]::needles::tail_find_a+0x0>\n"
                "   41012:\tret\n"
                "0000000000042000 <criterion[1111]::bencher::Bencher::iter::<usize, skip_until::bench_graphql_ignored_workload::{closure#0}>>:\n"
                "   42000:\tcall   41000 <memspan[1111aaaa]::skip::avx2::skip_until::<&[u8]>>\n"
                "   42005:\tret\n"
            )
        with open(head_dump, "w", encoding="utf-8") as handle:
            handle.write(
                "0000000000052000 <memspan[2222bbbb]::skip::avx2::skip_until::<&[u8]>>:\n"
                "   52000:\tcmp    $0x10,%rdx\n"
                "   52004:\tnop\n"
                "   52005:\tjb     52010 <memspan[2222bbbb]::skip::avx2::skip_until::<&[u8]>+0x10>\n"
                "   52007:\tlea    0x5678(%rip),%rax        # 57686 <.rodata+0x280>\n"
                "   5200e:\tcall   31000 <memspan[2222bbbb]::needles::tail_find_b+0x0>\n"
                "   52013:\tret\n"
                "0000000000053000 <criterion[2222]::bencher::Bencher::iter::<usize, skip_until::bench_graphql_ignored_workload::{closure#0}>>:\n"
                "   53000:\tcall   52000 <memspan[2222bbbb]::skip::avx2::skip_until::<&[u8]>>\n"
                "   53005:\tret\n"
            )

        fake_objdump = os.path.join(root, "objdump")
        with open(fake_objdump, "w", encoding="utf-8") as handle:
            handle.write(
                "#!/bin/sh\n"
                "for arg in \"$@\"; do last=\"$arg\"; done\n"
                f"if [ \"$last\" = \"{base_exe}\" ]; then cat \"{base_dump}\"; exit 0; fi\n"
                f"if [ \"$last\" = \"{head_exe}\" ]; then cat \"{head_dump}\"; exit 0; fi\n"
                "exit 2\n"
            )
        os.chmod(fake_objdump, 0o755)

        callees_out = os.path.join(root, "callees.json")
        proc = subprocess.run(
            [
                sys.executable,
                os.path.abspath(__file__),
                "--base",
                base_exe,
                "--head",
                head_exe,
                "--objdump",
                fake_objdump,
                "--callees-json",
                callees_out,
                "--match",
                "memspan::skip::avx2::skip_until::<&[u8]>",
                "bench_graphql_ignored_workload",
            ],
            capture_output=True,
            text=True,
        )
        out = proc.stdout + proc.stderr
        expect(
            "1-instruction delta and changed callee reported",
            proc.returncode == 0
            and "| `memspan::skip::avx2::skip_until::<&[u8]>` | 5 | 6 | +1 |" in out
            and "memspan::needles::tail_find_a" in out
            and "memspan::needles::tail_find_b" in out
            and "skip_until::bench_graphql_ignored_workload::{closure#0}" in out
            and "+nop" in out,
            out,
        )

        # Unmatched substring must exit 1.
        proc_miss = subprocess.run(
            [
                sys.executable,
                os.path.abspath(__file__),
                "--base",
                base_exe,
                "--head",
                head_exe,
                "--objdump",
                fake_objdump,
                "--match",
                "missing_symbol_substring",
            ],
            capture_output=True,
            text=True,
        )
        expect(
            "unmatched substring exits 1",
            proc_miss.returncode == 1 and "matched 0 functions" in proc_miss.stderr,
            proc_miss.stdout + proc_miss.stderr,
        )

        # Callee comparison helper covers matching bench closure and icount row.
        until_j = os.path.join(root, "until.json")
        while_j = os.path.join(root, "while.json")
        ic_j = os.path.join(root, "ic.json")
        for path, payload in (
            (
                until_j,
                {
                    "criterion::Bencher::iter::<bench_graphql_ignored_workload::{closure#1}>": {
                        "base_callees": ["std::time::Instant::now", "memspan::skip::avx2::skip_until::<&[u8]>"],
                        "head_callees": ["std::time::Instant::now", "memspan::skip::avx2::skip_until::<&[u8]>"],
                    },
                    "criterion::Bencher::iter::<bench_quote_or_escape_workload::{closure#1}>": {
                        "base_callees": ["std::time::Instant::now", "memspan::skip::avx2::skip_until::<&[u8]>"],
                        "head_callees": ["std::time::Instant::now", "memspan::skip::avx2::skip_until::<&[u8]>"],
                    },
                    "criterion::Bencher::iter::<bench_comment_newline_workload::{closure#1}>": {
                        "base_callees": ["std::time::Instant::now", "memspan::skip::avx2::skip_until::<&[u8]>"],
                        "head_callees": ["std::time::Instant::now", "memspan::skip::avx2::skip_until::<&[u8]>"],
                    },
                },
            ),
            (
                while_j,
                {
                    "criterion::Bencher::iter::<bench_pretty_json_workload::{closure#1}>": {
                        "base_callees": ["memspan::skip::avx2::skip_while::<&[u8]>"],
                        "head_callees": ["memspan::skip::avx2::skip_while::<&[u8]>"],
                    },
                    "criterion::Bencher::iter::<bench_single_byte_workload::{closure#1}>": {
                        "base_callees": ["memspan::skip::avx2::skip_while::<&[u8]>"],
                        "head_callees": ["memspan::skip::avx2::skip_while::<&[u8]>"],
                    },
                },
            ),
            (
                ic_j,
                {
                    "memspan_icount::row_graphql_ignored_dynamic": {
                        "base_callees": ["memspan::skip::avx2::skip_until::<&[u8]>"],
                        "head_callees": ["memspan::skip::avx2::skip_until::<&[u8]>"],
                    },
                    "memspan_icount::row_quote_or_escape_dynamic": {
                        "base_callees": ["memspan::skip::avx2::skip_until::<&[u8]>"],
                        "head_callees": ["memspan::skip::avx2::skip_until::<&[u8]>"],
                    },
                    "memspan_icount::row_comment_newline_dynamic": {
                        "base_callees": ["memspan::skip::avx2::skip_until::<&[u8]>"],
                        "head_callees": ["memspan::skip::avx2::skip_until::<&[u8]>"],
                    },
                    "memspan_icount::row_pretty_json_dynamic": {
                        "base_callees": ["memspan::skip::avx2::skip_while::<&[u8]>"],
                        "head_callees": ["memspan::skip::avx2::skip_while::<&[u8]>"],
                    },
                    "memspan_icount::row_spaces_dynamic": {
                        "base_callees": ["memspan::skip::avx2::skip_while::<&[u8]>"],
                        "head_callees": ["memspan::skip::avx2::skip_while::<&[u8]>"],
                    },
                },
            ),
        ):
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)
        callee_report = compare_callees_report(until_j, while_j, ic_j)
        expect(
            "callee comparison reports matching memspan callee sets",
            "reaches the same `memspan` (and indirect) callee set as its bench" in callee_report,
            callee_report,
        )
    finally:
        shutil.rmtree(root, ignore_errors=True)

    print("selftest:", "FAILED" if failures else "ok")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--base")
    parser.add_argument("--head")
    parser.add_argument("--match", action="extend", nargs="+", default=[])
    parser.add_argument("--objdump", default="objdump")
    parser.add_argument("--callees-json")
    parser.add_argument(
        "--compare-callees",
        nargs=3,
        metavar=("SKIP_UNTIL_JSON", "SKIP_WHILE_JSON", "ICOUNT_JSON"),
    )
    args = parser.parse_args()

    if args.selftest:
        return selftest()
    if args.compare_callees:
        sys.stdout.write(compare_callees_report(*args.compare_callees))
        return 0
    if not (args.base and args.head and args.match):
        parser.error("--base, --head and at least one --match are required")

    sys.stdout.write(
        compare_binaries(
            args.base,
            args.head,
            args.match,
            objdump_bin=args.objdump,
            callees_json=args.callees_json,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
