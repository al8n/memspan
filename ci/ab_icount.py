#!/usr/bin/env python3
"""Count instructions and branches across the F3 workloads under Callgrind.

Lays `head`'s `ci/icount/` over `base`, builds both sides in release with
`-C symbol-mangling-version=v0` (and `--features tier` iff `src/tier.rs` exists
in that tree), runs `valgrind --tool=callgrind --branch-sim=yes
--collect-jumps=yes --dump-instr=yes` at n, 2n and 3n (default n = 200),
checks `Ir`, `Bct` and `Jmp` linearity within 0.1%, and prints a per-iteration
Markdown table of `Ir`, `Bc`, `Bcm`, `Bi`, `Bim`, `Bct` and `Jmp`.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile

REQUIRED_EVENTS = ("Ir", "Bc", "Bcm", "Bi", "Bim")
JUMP_EVENTS = ("Bct", "Jmp")
OUTPUT_METRICS = REQUIRED_EVENTS + JUMP_EVENTS
LINEAR_METRICS = ("Ir", "Bct", "Jmp")
LINEARITY_TOLERANCE = 0.001
HOST_OPTIONS = (
    ["--sim-hints=fallback-llsc"]
    if platform.machine() in ("aarch64", "arm64")
    else []
)


def die(message: str) -> None:
    print(f"ab_icount error: {message}", file=sys.stderr)
    sys.exit(1)


def parse_callgrind_totals(path: str, require_jumps: bool = True) -> dict[str, int]:
    """Read `events:`, `totals:`, and `jcnd=`/`jump=` totals of one callgrind file."""
    events: list[str] | None = None
    totals_lines: list[list[int]] = []
    bct = 0
    jmp = 0
    jcnd_lines = 0

    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("events:"):
                if events is not None:
                    raise ValueError(f"`{path}` has more than one `events:` line")
                events = line.split(":", 1)[1].split()
            elif line.startswith("totals:"):
                try:
                    values = [int(tok) for tok in line.split(":", 1)[1].split()]
                except ValueError as err:
                    raise ValueError(f"non-integer token in `totals:` of `{path}`: {err}") from err
                totals_lines.append(values)
            elif line.startswith("jcnd="):
                payload = line[5:].split()
                if not payload or "/" not in payload[0]:
                    raise ValueError(
                        f"malformed `jcnd=` line in `{path}`: {line.rstrip()}"
                    )
                taken_s, exec_s = payload[0].split("/", 1)
                try:
                    taken = int(taken_s)
                    executed = int(exec_s)
                except ValueError as err:
                    raise ValueError(
                        f"non-integer count in `jcnd=` line of `{path}`: {line.rstrip()}"
                    ) from err
                if taken < 0 or executed < 0:
                    raise ValueError(
                        f"negative count in `jcnd=` line of `{path}`: {line.rstrip()}"
                    )
                bct += taken
                jcnd_lines += 1
            elif line.startswith("jump="):
                payload = line[5:].split()
                if not payload:
                    raise ValueError(
                        f"malformed `jump=` line in `{path}`: {line.rstrip()}"
                    )
                try:
                    count = int(payload[0])
                except ValueError as err:
                    raise ValueError(
                        f"non-integer count in `jump=` line of `{path}`: {line.rstrip()}"
                    ) from err
                if count < 0:
                    raise ValueError(
                        f"negative count in `jump=` line of `{path}`: {line.rstrip()}"
                    )
                jmp += count

    if events is None:
        raise ValueError(f"`{path}` has no `events:` line")
    missing_events = [ev for ev in REQUIRED_EVENTS if ev not in events]
    if missing_events:
        raise ValueError(
            f"`{path}` `events:` is missing required branch/instruction event(s): "
            f"{', '.join(missing_events)} (got: {' '.join(events)})"
        )
    if len(totals_lines) != 1:
        raise ValueError(
            f"`{path}` has {len(totals_lines)} `totals:` lines, expected 1"
        )
    if require_jumps and jcnd_lines == 0:
        raise ValueError(f"`{path}` has no `jcnd=` lines (jumps were requested)")
    vals = totals_lines[0]
    if len(vals) > len(events):
        raise ValueError(
            f"`{path}` `totals:` has {len(vals)} numbers for {len(events)} events"
        )
    padded = vals + [0] * (len(events) - len(vals))
    out = dict(zip(events, padded))
    out["Bct"] = bct
    out["Jmp"] = jmp
    return out


def compute_per_iter(
    side: str,
    row: str,
    base_n: int,
    totals_by_n: dict[int, dict[str, int]],
) -> dict[str, float]:
    """Verify Ir, Bct, Jmp linearity within 0.1% and return per-iter counts."""
    t1 = totals_by_n[base_n]
    t2 = totals_by_n[2 * base_n]
    t3 = totals_by_n[3 * base_n]

    for metric in LINEAR_METRICS:
        d1 = t2[metric] - t1[metric]
        d2 = t3[metric] - t2[metric]
        if d1 <= 0 or d2 <= 0:
            raise ValueError(
                f"non-positive {metric} growth for `{side}` `{row}`: "
                f"{metric}({2 * base_n})-{metric}({base_n})={d1}, "
                f"{metric}({3 * base_n})-{metric}({2 * base_n})={d2}"
            )
        mean_d = 0.5 * (d1 + d2)
        rel_diff = abs(d2 - d1) / mean_d
        if rel_diff > LINEARITY_TOLERANCE:
            raise ValueError(
                f"non-linear {metric} for `{side}` `{row}`: "
                f"{metric}({2 * base_n})-{metric}({base_n})={d1}, "
                f"{metric}({3 * base_n})-{metric}({2 * base_n})={d2} "
                f"({rel_diff:.4%} > {LINEARITY_TOLERANCE:.2%})"
            )

    span = float(2 * base_n)
    return {ev: (t3[ev] - t1[ev]) / span for ev in OUTPUT_METRICS}


def overlay_icount(base_tree: str, head_tree: str) -> None:
    """Copy `head_tree/ci/icount/` onto `base_tree/ci/icount/` cleanly."""
    src = os.path.join(head_tree, "ci", "icount")
    dst = os.path.join(base_tree, "ci", "icount")
    if not os.path.isdir(src):
        die(f"head icount crate not found at `{src}`")
    if os.path.realpath(src) == os.path.realpath(dst):
        return
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(
        src,
        dst,
        ignore=shutil.ignore_patterns("target", "Cargo.lock"),
    )


def build_side(tree: str, target_dir: str, rustflags: str | None) -> str:
    """Build `memspan-icount` in release and return its executable path."""
    manifest = os.path.join(tree, "ci", "icount", "Cargo.toml")
    has_tier = os.path.exists(os.path.join(tree, "src", "tier.rs"))
    cmd = ["cargo", "build", "--release", "--manifest-path", manifest]
    if has_tier:
        cmd += ["--features", "tier"]

    base_flags = os.environ.get("RUSTFLAGS", "") if rustflags is None else rustflags
    full_flags = f"{base_flags} -C symbol-mangling-version=v0".strip()

    env = dict(os.environ)
    env["CARGO_TARGET_DIR"] = target_dir
    env["RUSTFLAGS"] = full_flags

    proc = subprocess.run(cmd, env=env, text=True)
    if proc.returncode != 0:
        die(f"`{' '.join(cmd)}` failed with exit code {proc.returncode}")

    exe_name = "memspan-icount.exe" if os.name == "nt" else "memspan-icount"
    exe = os.path.join(target_dir, "release", exe_name)
    if not os.path.isfile(exe):
        die(f"expected built binary at `{exe}`, but it does not exist")
    return exe


def list_rows(binary: str, side: str) -> list[str]:
    proc = subprocess.run([binary, "--list"], capture_output=True, text=True)
    if proc.returncode != 0:
        die(f"`{side}` `--list` failed ({proc.returncode}): {proc.stderr.strip()}")
    rows = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not rows:
        die(f"`{side}` `--list` returned no rows")
    return rows


def run_callgrind_row(
    side: str,
    binary: str,
    row: str,
    row_idx: int,
    base_n: int,
    cg_dir: str,
) -> dict[str, float]:
    width = max(4, len(str(3 * base_n)))
    totals_by_n: dict[int, dict[str, int]] = {}
    for mult in (1, 2, 3):
        n = mult * base_n
        n_str = f"{n:0{width}d}"
        # Keep side tag, row index and iteration digits fixed-width so argv
        # and output-path lengths match across every run.
        out_path = os.path.join(cg_dir, f"cg_{side}_{row_idx:02d}_{n_str}.out")
        cmd = [
            "valgrind",
            "--tool=callgrind",
            "--branch-sim=yes",
            "--collect-jumps=yes",
            "--dump-instr=yes",
            f"--callgrind-out-file={out_path}",
            *HOST_OPTIONS,
            binary,
            "--only",
            row,
            "--iterations",
            n_str,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            die(
                f"valgrind callgrind failed for `{side}` `{row}` n={n} "
                f"(exit {proc.returncode}):\n{proc.stderr.strip()}"
            )
        try:
            totals_by_n[n] = parse_callgrind_totals(out_path)
        except ValueError as err:
            die(str(err))

    try:
        return compute_per_iter(side, row, base_n, totals_by_n)
    except ValueError as err:
        die(str(err))
    raise AssertionError("unreachable")


def format_table(
    rows: list[str],
    results: dict[str, dict[str, dict[str, float]]],
    base_n: int,
) -> str:
    lines = [
        "### Callgrind per-iteration counts (F3 workloads)",
        "",
        f"- iterations: `{base_n}`, `{2 * base_n}`, `{3 * base_n}` "
        f"(linear tolerance: `{LINEARITY_TOLERANCE:.1%}` on `Ir`, `Bct`, `Jmp`)",
        "- events: `Ir`, `Bc`, `Bcm`, `Bi`, `Bim`, `Bct` (`jcnd=` taken), "
        "`Jmp` (`jump=`) (`valgrind --tool=callgrind --branch-sim=yes "
        "--collect-jumps=yes --dump-instr=yes`)",
        "",
        "| row | base Ir | head Ir | dIr | base Bc | head Bc | dBc | "
        "base Bcm | head Bcm | dBcm | base Bi | head Bi | dBi | "
        "base Bim | head Bim | dBim | base Bct | head Bct | dBct | "
        "base Jmp | head Jmp | dJmp |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        "---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        b = results["base"][row]
        h = results["head"][row]
        cells = [f"`{row}`"]
        for ev in OUTPUT_METRICS:
            bv = b[ev]
            hv = h[ev]
            cells.extend([f"{bv:.2f}", f"{hv:.2f}", f"{hv - bv:+.2f}"])
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def run_ab_icount(
    base_tree: str,
    head_tree: str,
    work_dir: str,
    rustflags: str | None,
    base_n: int,
) -> str:
    if not shutil.which("valgrind"):
        die("`valgrind` is not on PATH; install it before running `ci/ab_icount.py`")

    os.makedirs(work_dir, exist_ok=True)
    cg_dir = os.path.join(work_dir, "callgrind")
    os.makedirs(cg_dir, exist_ok=True)

    overlay_icount(base_tree, head_tree)
    # Keep target-base and target-head the same path length.
    base_bin = build_side(base_tree, os.path.join(work_dir, "target-base"), rustflags)
    head_bin = build_side(head_tree, os.path.join(work_dir, "target-head"), rustflags)

    base_rows = list_rows(base_bin, "base")
    head_rows = list_rows(head_bin, "head")
    if base_rows != head_rows:
        die(f"base and head listed different rows: {base_rows} vs {head_rows}")

    results: dict[str, dict[str, dict[str, float]]] = {"base": {}, "head": {}}
    for idx, row in enumerate(head_rows):
        for side, binary in (("base", base_bin), ("head", head_bin)):
            results[side][row] = run_callgrind_row(
                side, binary, row, idx, base_n, cg_dir
            )

    return format_table(head_rows, results, base_n)


def selftest() -> int:
    """Test synthetic callgrind files for valid parsing and required refusals."""
    failures: list[str] = []

    def expect(label: str, ok: bool, detail: str = "") -> None:
        print(f"  {'ok' if ok else 'FAILED'}: {label}")
        if not ok:
            failures.append(label)
            if detail:
                print(f"    {detail}")

    def write_cg(
        path: str,
        events: str,
        totals: tuple[int, ...] | None,
        jcnds: tuple[tuple[int, int], ...] = (),
        jumps: tuple[int, ...] = (),
    ) -> None:
        parts = ["# callgrind format", f"events: {events}"]
        for taken, executed in jcnds:
            parts.append(f"jcnd={taken}/{executed} 0x401000")
        for count in jumps:
            parts.append(f"jump={count} 0x401020")
        if totals is not None:
            parts.append("totals: " + " ".join(str(x) for x in totals))
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(parts) + "\n")

    root = tempfile.mkdtemp(prefix="ab-icount-selftest-")
    try:
        ev = "Ir Bc Bcm Bi Bim"
        # 1. Valid linear synthetic runs for base and head.
        row = "graphql_ignored/dispatch_dynamic"
        base_n = 200
        results: dict[str, dict[str, dict[str, float]]] = {"base": {}, "head": {}}
        for side, delta_per_iter in (
            ("base", (100, 20, 2, 1, 0, 8, 3)),
            ("head", (102, 21, 3, 2, 1, 15, 5)),
        ):
            totals_by_n: dict[int, dict[str, int]] = {}
            for mult in (1, 2, 3):
                n = mult * base_n
                p = os.path.join(root, f"ok_{side}_{n}.out")
                vals = (
                    5000 + n * delta_per_iter[0],
                    500 + n * delta_per_iter[1],
                    50 + n * delta_per_iter[2],
                    10 + n * delta_per_iter[3],
                    2 + n * delta_per_iter[4],
                )
                bct_total = 100 + n * delta_per_iter[5]
                jmp_total = 20 + n * delta_per_iter[6]
                # Split across two lines to test summation of jcnd= and jump=.
                jcnds = ((bct_total // 2, n * 20), (bct_total - bct_total // 2, n * 5))
                jumps = (jmp_total // 2, jmp_total - jmp_total // 2)
                write_cg(p, ev, vals, jcnds=jcnds, jumps=jumps)
                totals_by_n[n] = parse_callgrind_totals(p)
            results[side][row] = compute_per_iter(side, row, base_n, totals_by_n)

        table = format_table([row], results, base_n)
        expect(
            "valid synthetic totals produce table with Ir..Bim, Bct, and Jmp deltas",
            "| `graphql_ignored/dispatch_dynamic` | 100.00 | 102.00 | +2.00 |" in table
            and "| 20.00 | 21.00 | +1.00 |" in table
            and "| 2.00 | 3.00 | +1.00 |" in table
            and "| 1.00 | 2.00 | +1.00 |" in table
            and "| 0.00 | 1.00 | +1.00 |" in table
            and "| 8.00 | 15.00 | +7.00 |" in table
            and "| 3.00 | 5.00 | +2.00 |" in table,
            table,
        )

        # 2. Missing `totals:` line must fail.
        missing_totals = os.path.join(root, "missing_totals.out")
        write_cg(missing_totals, ev, None, jcnds=((1, 2),))
        try:
            parse_callgrind_totals(missing_totals)
            expect("missing totals: line fails", False, "unexpectedly succeeded")
        except ValueError as err:
            expect("missing totals: line fails", "totals:" in str(err), str(err))

        # 3. Missing branch event must fail.
        missing_branch = os.path.join(root, "missing_branch.out")
        write_cg(missing_branch, "Ir Bc Bcm Bi", (1000, 100, 10, 5), jcnds=((1, 2),))
        try:
            parse_callgrind_totals(missing_branch)
            expect("missing branch event (Bim) fails", False, "unexpectedly succeeded")
        except ValueError as err:
            expect("missing branch event (Bim) fails", "Bim" in str(err), str(err))

        # 4. Missing `jcnd=` lines when jumps were requested must fail.
        missing_jcnd = os.path.join(root, "missing_jcnd.out")
        write_cg(missing_jcnd, ev, (1000, 100, 10, 5, 0), jumps=(10,))
        try:
            parse_callgrind_totals(missing_jcnd, require_jumps=True)
            expect("missing jcnd= lines fail when jumps requested", False, "unexpectedly succeeded")
        except ValueError as err:
            expect("missing jcnd= lines fail when jumps requested", "jcnd=" in str(err), str(err))

        # 5. Non-linear Ir totals (> 0.1%) must fail.
        nonlin_ir = {
            200: {"Ir": 10000, "Bc": 100, "Bcm": 10, "Bi": 0, "Bim": 0, "Bct": 100, "Jmp": 50},
            400: {"Ir": 20000, "Bc": 200, "Bcm": 20, "Bi": 0, "Bim": 0, "Bct": 200, "Jmp": 100},
            600: {"Ir": 30050, "Bc": 300, "Bcm": 30, "Bi": 0, "Bim": 0, "Bct": 300, "Jmp": 150},
        }
        try:
            compute_per_iter("head", row, 200, nonlin_ir)
            expect("non-linear Ir totals fail", False, "unexpectedly succeeded")
        except ValueError as err:
            expect("non-linear Ir totals fail", "non-linear Ir" in str(err), str(err))

        # 6. Non-linear Bct totals (> 0.1%) must fail.
        nonlin_bct = {
            200: {"Ir": 10000, "Bc": 100, "Bcm": 10, "Bi": 0, "Bim": 0, "Bct": 1000, "Jmp": 50},
            400: {"Ir": 20000, "Bc": 200, "Bcm": 20, "Bi": 0, "Bim": 0, "Bct": 2000, "Jmp": 100},
            600: {"Ir": 30000, "Bc": 300, "Bcm": 30, "Bi": 0, "Bim": 0, "Bct": 3050, "Jmp": 150},
        }
        try:
            compute_per_iter("head", row, 200, nonlin_bct)
            expect("non-linear Bct totals fail", False, "unexpectedly succeeded")
        except ValueError as err:
            expect("non-linear Bct totals fail", "non-linear Bct" in str(err), str(err))

        # 7. Non-linear Jmp totals (> 0.1%) must fail.
        nonlin_jmp = {
            200: {"Ir": 10000, "Bc": 100, "Bcm": 10, "Bi": 0, "Bim": 0, "Bct": 100, "Jmp": 1000},
            400: {"Ir": 20000, "Bc": 200, "Bcm": 20, "Bi": 0, "Bim": 0, "Bct": 200, "Jmp": 2000},
            600: {"Ir": 30000, "Bc": 300, "Bcm": 30, "Bi": 0, "Bim": 0, "Bct": 300, "Jmp": 3050},
        }
        try:
            compute_per_iter("head", row, 200, nonlin_jmp)
            expect("non-linear Jmp totals fail", False, "unexpectedly succeeded")
        except ValueError as err:
            expect("non-linear Jmp totals fail", "non-linear Jmp" in str(err), str(err))
    finally:
        shutil.rmtree(root, ignore_errors=True)

    print("selftest:", "FAILED" if failures else "ok")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--base-tree")
    parser.add_argument("--head-tree")
    parser.add_argument("--work-dir")
    parser.add_argument("--rustflags")
    parser.add_argument("--base-n", type=int, default=200)
    args = parser.parse_args()

    if args.selftest:
        return selftest()
    if not (args.base_tree and args.head_tree):
        parser.error("--base-tree and --head-tree are required")
    if args.base_n <= 0:
        parser.error("--base-n must be positive")

    if args.work_dir:
        out = run_ab_icount(
            args.base_tree, args.head_tree, args.work_dir, args.rustflags, args.base_n
        )
    else:
        tmp = tempfile.mkdtemp(prefix="ab-icount-")
        try:
            out = run_ab_icount(
                args.base_tree, args.head_tree, tmp, args.rustflags, args.base_n
            )
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    sys.stdout.write(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
