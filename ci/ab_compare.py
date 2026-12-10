#!/usr/bin/env python3
"""Compare the head's benches with the base's, from one run of both.

Run by `.github/workflows/benchmark.yml`'s `ab` job after `ci/ab_bench.sh`;
`--selftest` checks the pairing, the table and the refusals on synthetic
criterion trees, without a runner.

# What it reads

`ci/ab_bench.sh` runs each bench target on both sides into one criterion home,
saving one side under the baseline name `base` and the other under `head`.
Criterion keeps a baseline in `<home>/<benchmark>/<baseline>/estimates.json`,
beside a `benchmark.json` that names the benchmark. This pairs the two sides by
`<benchmark>`, the directory, and reads each side's median point estimate.

# What it reports, and what it does not decide

A Markdown table, one row per benchmark both sides measured, ordered from the
largest slowdown to the largest speedup, with the head-over-base ratio and its
change in per cent. A summary line gives the count, the geometric mean of the
ratios, and how many rows moved past +/-5% either way.

It is informational and holds no threshold. The benches run in criterion's
`--quick` mode on a shared runner, where unrelated rows move together by
several per cent from one minute to the next, so a row past 5% is a row to look
at, not a verdict. When the base and the head are the same commit, the table is
the runner's noise floor for this run, and the summary says so.

# What fails

Absence, and nothing else. No benchmark measured on both sides, a side with no
results at all, or an estimate it cannot read is an error: a report that
compares nothing and exits 0 looks exactly like one that compared everything
and found no change.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

BASE = "base"
HEAD = "head"

# Past this change either way a row is counted in the summary line.
NOTABLE = 0.05


def die(message: str) -> None:
    print(f"\n**A/B comparison failed:** {message}\n")
    sys.exit(1)


def load(criterion_home: str, baseline: str) -> dict[str, tuple[str, float]]:
    """`{benchmark directory: (benchmark id, median ns)}` saved under `baseline`."""
    out: dict[str, tuple[str, float]] = {}
    for dirpath, _dirnames, filenames in os.walk(criterion_home):
        if os.path.basename(dirpath) != baseline or "estimates.json" not in filenames:
            continue
        key = os.path.relpath(os.path.dirname(dirpath), criterion_home)
        estimates = os.path.join(dirpath, "estimates.json")
        try:
            with open(estimates) as handle:
                median = float(json.load(handle)["median"]["point_estimate"])
        except (OSError, ValueError, KeyError, TypeError) as err:
            die(f"cannot read the median in `{estimates}`: {err}")
        name = key.replace(os.sep, "/")
        try:
            with open(os.path.join(dirpath, "benchmark.json")) as handle:
                name = json.load(handle).get("full_id") or name
        except (OSError, ValueError):
            pass
        out[key] = (name, median)
    return out


def duration(ns: float) -> str:
    for unit, scale in (("s", 1e9), ("ms", 1e6), ("µs", 1e3)):
        if ns >= scale:
            return f"{ns / scale:.3g} {unit}"
    return f"{ns:.3g} ns"


def report(criterion_home: str, base_rev: str, head_rev: str, host: str) -> str:
    base = load(criterion_home, BASE)
    head = load(criterion_home, HEAD)
    if not base:
        die(f"no `{BASE}` results under `{criterion_home}`: the base side did not run")
    if not head:
        die(f"no `{HEAD}` results under `{criterion_home}`: the head side did not run")

    common = sorted(set(base) & set(head))
    if not common:
        die("the two sides measured no benchmark in common, so there is nothing to compare")

    rows = []
    for key in common:
        name, base_ns = base[key]
        _, head_ns = head[key]
        if base_ns <= 0 or head_ns <= 0:
            die(f"`{name}` measured {base_ns} ns on the base and {head_ns} ns on the head")
        rows.append((head_ns / base_ns, name, base_ns, head_ns))
    rows.sort(key=lambda row: (-row[0], row[1]))

    ratios = [row[0] for row in rows]
    geomean = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
    slower = sum(1 for r in ratios if r > 1 + NOTABLE)
    faster = sum(1 for r in ratios if r < 1 - NOTABLE)

    lines = ["## Benchmarks: head against base, same run", ""]
    lines.append(f"- base `{base_rev}`, head `{head_rev}`")
    if base_rev == head_rev:
        lines.append(
            "- base and head are the same commit, so every change below is this "
            "runner's noise"
        )
    lines.append(f"- host: {host}")
    lines.append(
        f"- {len(rows)} benchmarks; geometric mean head/base {geomean:.3f}; "
        f"{slower} slower and {faster} faster by more than {NOTABLE:.0%}"
    )
    lines.append(
        "- informational: criterion `--quick` medians on a shared runner, "
        "with no threshold"
    )
    for label, keys in (
        ("only the base measured", sorted(set(base) - set(head))),
        ("only the head measured", sorted(set(head) - set(base))),
    ):
        if keys:
            names = ", ".join(f"`{base.get(k, head.get(k))[0]}`" for k in keys)
            lines.append(f"- {label}: {names}")
    lines += ["", "| benchmark | base | head | head/base | change |", "|---|---:|---:|---:|---:|"]
    for ratio, name, base_ns, head_ns in rows:
        lines.append(
            f"| `{name}` | {duration(base_ns)} | {duration(head_ns)} | "
            f"{ratio:.3f} | {ratio - 1:+.1%} |"
        )
    return "\n".join(lines) + "\n"


def selftest() -> int:
    """Run the report on synthetic trees and require each outcome."""
    import shutil
    import subprocess
    import tempfile

    def tree(sides: dict[str, dict[str, float]], broken: str | None = None) -> str:
        root = tempfile.mkdtemp()
        for side, benches in sides.items():
            for bench, ns in benches.items():
                path = os.path.join(root, *bench.split("/"), side)
                os.makedirs(path, exist_ok=True)
                with open(os.path.join(path, "estimates.json"), "w") as handle:
                    if bench == broken:
                        handle.write("{")
                    else:
                        json.dump({"median": {"point_estimate": ns}}, handle)
                with open(os.path.join(path, "benchmark.json"), "w") as handle:
                    json.dump({"full_id": bench}, handle)
        return root

    def run(root: str, base_rev: str = "b" * 7) -> tuple[int, str]:
        proc = subprocess.run(
            [
                sys.executable,
                os.path.abspath(__file__),
                "--criterion-home",
                root,
                "--base-rev",
                base_rev,
                "--head-rev",
                "h" * 7,
                "--host",
                "selftest",
            ],
            capture_output=True,
            text=True,
        )
        return proc.returncode, proc.stdout + proc.stderr

    failures = []

    def expect(label: str, ok: bool, output: str) -> None:
        print(f"  {'ok' if ok else 'FAILED'}: {label}")
        if not ok:
            failures.append(label)
            print("    " + output.replace("\n", "\n    "))

    roots = []
    try:
        root = tree(
            {
                BASE: {"g/a": 100.0, "g/b": 100.0, "g/gone": 50.0},
                HEAD: {"g/a": 110.0, "g/b": 80.0, "g/new": 70.0},
            }
        )
        roots.append(root)
        code, out = run(root)
        expect("a paired run exits 0", code == 0, out)
        expect("the slowdown sorts first", out.find("`g/a`") < out.find("`g/b`"), out)
        expect("each change is printed", "+10.0%" in out and "-20.0%" in out, out)
        expect("unpaired rows are named", "`g/gone`" in out and "`g/new`" in out, out)
        expect("one slower, one faster", "1 slower and 1 faster" in out, out)
        expect("not called noise when the commits differ", "noise" not in out, out)

        code, out = run(root, base_rev="h" * 7)
        expect("the same commit is called the noise floor", "noise" in out, out)

        root = tree({BASE: {"g/a": 100.0}})
        roots.append(root)
        code, out = run(root)
        expect("a missing head side fails", code == 1 and "head side did not run" in out, out)

        root = tree({BASE: {"g/a": 100.0}, HEAD: {"g/b": 100.0}})
        roots.append(root)
        code, out = run(root)
        expect("nothing in common fails", code == 1 and "nothing to compare" in out, out)

        root = tree({BASE: {"g/a": 100.0}, HEAD: {"g/a": 100.0}}, broken="g/a")
        roots.append(root)
        code, out = run(root)
        expect("an unreadable estimate fails", code == 1 and "cannot read" in out, out)
    finally:
        for root in roots:
            shutil.rmtree(root, ignore_errors=True)

    print("selftest:", "FAILED" if failures else "ok")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--criterion-home")
    parser.add_argument("--base-rev")
    parser.add_argument("--head-rev")
    parser.add_argument("--host", default="unknown")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if not (args.criterion_home and args.base_rev and args.head_rev):
        parser.error("--criterion-home, --base-rev and --head-rev are required")
    sys.stdout.write(report(args.criterion_home, args.base_rev, args.head_rev, args.host))
    return 0


if __name__ == "__main__":
    sys.exit(main())
