#!/usr/bin/env python3
"""Score and render P3 exit-test JSON tables as Markdown.

Run by `.github/workflows/exit-test.yml` after `exit-test --rounds ... --json ...`;
`--selftest` proves every verdict rule and refusal check bites on synthetic JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

X86_TIER_RANK = {"scalar": 0, "sse2": 1, "avx2": 2, "avx512": 3}

MODEL_FIELDS = ("cpu", "family", "model", "hypervisor", "best")
ROW_FIELDS = (
    "workload",
    "shape",
    "size",
    "tier",
    "contender",
    "kind",
    "status",
    "min_ns",
    "rounds",
)

EXPECTED_CONTENDERS: dict[str, tuple[str, ...]] = {
    "delim_1": ("memspan", "memspan#2", "memchr_arch", "memchr"),
    "delim_2": ("memspan", "memspan#2", "memchr_arch", "memchr"),
    "delim_3": ("memspan", "memspan#2", "memchr_arch", "memchr"),
    "delim_4": ("memspan", "memspan#2", "fulmar", "fearless_simd"),
    "delim_5": ("memspan", "memspan#2", "fulmar", "fearless_simd"),
    "delim_6": ("memspan", "memspan#2", "fulmar", "fearless_simd"),
    "delim_7": ("memspan", "memspan#2", "fulmar", "fearless_simd"),
    "delim_8": ("memspan", "memspan#2", "fulmar", "fearless_simd"),
    "tchar": ("memspan", "memspan#2", "fulmar", "fearless_simd"),
    "field_content": ("memspan", "memspan#2", "fulmar", "fearless_simd"),
    "ascii": ("memspan", "memspan#2", "from_utf8", "is_ascii"),
    "until_or_non_ascii": ("memspan", "memspan#2", "from_utf8", "is_ascii"),
    "graphql_ignored": ("memspan", "memspan#2"),
    "quote_or_escape": ("memspan", "memspan#2"),
    "comment_newline": ("memspan", "memspan#2"),
    "spaces": ("memspan", "memspan#2"),
    "pretty_json": ("memspan", "memspan#2"),
    "boundary_3b": ("memspan", "memspan#2"),
    "boundary_4b": ("memspan", "memspan#2"),
    "boundary_2r": ("memspan", "memspan#2"),
    "boundary_1b1r": ("memspan", "memspan#2"),
    "boundary_univ9": ("memspan", "memspan#2"),
    "dispatch_delim_4": ("memspan", "memspan#2", "fulmar", "fearless_simd"),
    "dispatch_delim_5": ("memspan", "memspan#2", "fulmar", "fearless_simd"),
    "dispatch_delim_6": ("memspan", "memspan#2", "fulmar", "fearless_simd"),
    "dispatch_delim_7": ("memspan", "memspan#2", "fulmar", "fearless_simd"),
    "dispatch_delim_8": ("memspan", "memspan#2", "fulmar", "fearless_simd"),
    "dispatch_tchar": ("memspan", "memspan#2", "fulmar", "fearless_simd"),
    "dispatch_field_content": ("memspan", "memspan#2", "fulmar", "fearless_simd"),
    "dispatch_ascii": ("memspan", "memspan#2", "from_utf8", "is_ascii"),
    "dispatch_until_or_non_ascii": ("memspan", "memspan#2", "from_utf8", "is_ascii"),
}

ALL_SIZES = (16, 32, 64, 256, 4096, 65536)
EXPECTED_SHAPES: dict[str, tuple[str, ...]] = {
    "delim_1": ("single", "scan_all", "header_block"),
    "delim_2": ("single", "scan_all", "header_block"),
    "delim_3": ("single", "scan_all", "header_block"),
    "delim_4": ("single", "scan_all", "header_block"),
    "delim_5": ("single", "scan_all", "header_block"),
    "delim_6": ("single", "scan_all", "header_block"),
    "delim_7": ("single", "scan_all", "header_block"),
    "delim_8": ("single", "scan_all", "header_block"),
    "tchar": ("single", "scan_all", "header_block"),
    "field_content": ("single", "scan_all", "header_block"),
    "ascii": ("single", "header_block"),
    "until_or_non_ascii": ("single", "header_block"),
    "graphql_ignored": ("scan_all",),
    "quote_or_escape": ("scan_all",),
    "comment_newline": ("scan_all",),
    "spaces": ("scan_all",),
    "pretty_json": ("scan_all",),
    "boundary_3b": ("single",),
    "boundary_4b": ("single",),
    "boundary_2r": ("single",),
    "boundary_1b1r": ("single",),
    "boundary_univ9": ("single",),
    "dispatch_delim_4": ("header_block",),
    "dispatch_delim_5": ("header_block",),
    "dispatch_delim_6": ("header_block",),
    "dispatch_delim_7": ("header_block",),
    "dispatch_delim_8": ("header_block",),
    "dispatch_tchar": ("header_block",),
    "dispatch_field_content": ("header_block",),
    "dispatch_ascii": ("header_block",),
    "dispatch_until_or_non_ascii": ("header_block",),
}

TRACKING_WORKLOADS = {
    "graphql_ignored",
    "quote_or_escape",
    "comment_newline",
    "spaces",
    "pretty_json",
    "boundary_3b",
    "boundary_4b",
    "boundary_2r",
    "boundary_1b1r",
    "boundary_univ9",
}

REQUIRES_FEARLESS_SIMD = {
    "delim_4",
    "delim_5",
    "delim_6",
    "delim_7",
    "delim_8",
    "tchar",
    "field_content",
    "dispatch_delim_4",
    "dispatch_delim_5",
    "dispatch_delim_6",
    "dispatch_delim_7",
    "dispatch_delim_8",
    "dispatch_tchar",
    "dispatch_field_content",
}


def die(message: str) -> None:
    print(f"\n**exit-test report failed:** {message}\n", file=sys.stderr)
    sys.exit(1)


def expected_tier(asked: str, best: str) -> str:
    if asked == "native":
        return best
    if asked == "scalar":
        return "scalar"
    if asked in X86_TIER_RANK and best in X86_TIER_RANK:
        return asked if X86_TIER_RANK[best] >= X86_TIER_RANK[asked] else best
    return asked


def validate_row_fields(row: object, path: str, idx: int) -> dict:
    if not isinstance(row, dict):
        die(f"{path}[{idx}] is not a JSON object")
    for field in MODEL_FIELDS:
        val = row.get(field)
        if not isinstance(val, str) or not val.strip():
            die(f"{path}[{idx}] lacks required model field `{field}`")
    for field in ROW_FIELDS:
        if field not in row or row[field] is None:
            die(f"{path}[{idx}] lacks required field `{field}`")
    if row["kind"] not in ("pinned", "dispatched"):
        die(f"{path}[{idx}] has invalid `kind`: {row['kind']!r}")
    if row["status"] not in ("ok", "unavailable"):
        die(f"{path}[{idx}] has invalid `status`: {row['status']!r}")
    try:
        min_ns = float(row["min_ns"])
    except (TypeError, ValueError):
        die(f"{path}[{idx}] has non-numeric `min_ns`: {row['min_ns']!r}")
    if row["status"] == "ok" and min_ns <= 0:
        die(f"{path}[{idx}] has status `ok` with non-positive `min_ns`: {min_ns}")

    tier = str(row["tier"])
    best = str(row["best"])
    asked = row.get("asked")
    if asked is not None:
        asked_str = str(asked)
        want = expected_tier(asked_str, best)
        if tier != want:
            die(
                f"{path}[{idx}] ({row['workload']}/{row['shape']}/{row['size']}/{row['contender']}): "
                f"asked `{asked_str}` with best `{best}`, expected tier `{want}` but got `{tier}`"
            )
    else:
        if tier in X86_TIER_RANK and best in X86_TIER_RANK and X86_TIER_RANK[tier] > X86_TIER_RANK[best]:
            die(
                f"{path}[{idx}]: row tier `{tier}` exceeds runner best tier `{best}`"
            )
    return row


def load_table(path: str, require_full: bool) -> tuple[dict[str, str], list[dict]]:
    try:
        with open(path, encoding="utf-8") as handle:
            raw = json.load(handle)
    except (OSError, ValueError) as err:
        die(f"cannot read `{path}`: {err}")
    if not isinstance(raw, list) or not raw:
        die(f"`{path}` contains no rows")

    rows = [validate_row_fields(r, path, i) for i, r in enumerate(raw)]
    first = rows[0]
    host_meta = {field: str(first[field]) for field in MODEL_FIELDS}
    for i, r in enumerate(rows):
        for field in MODEL_FIELDS:
            if str(r[field]) != host_meta[field]:
                die(f"`{path}`[{i}] changed `{field}` mid-table: {r[field]!r} vs {host_meta[field]!r}")

    cells: dict[tuple[str, str, int, str], dict[str, dict]] = defaultdict(dict)
    tier_slots: set[str] = set()
    seen_workloads: set[str] = set()
    for r in rows:
        w = str(r["workload"])
        s = str(r["shape"])
        sz = int(r["size"])
        slot = str(r.get("asked") or r["tier"])
        c = str(r["contender"])
        key = (w, s, sz, slot)
        if c in cells[key]:
            die(f"`{path}` has duplicate row for {w}/{s}/{sz}/{slot}/{c}")
        cells[key][c] = r
        tier_slots.add(slot)
        seen_workloads.add(w)

    for (w, s, sz, slot), cmap in cells.items():
        if w not in EXPECTED_CONTENDERS:
            die(f"`{path}` has unknown workload `{w}`")
        want_contenders = set(EXPECTED_CONTENDERS[w])
        missing = sorted(want_contenders - set(cmap))
        if missing:
            die(f"`{path}` missing contender row(s) for {w}/{s}/{sz}/{slot}: {', '.join(missing)}")

    # Within a table, every workload present must be present across every tier slot
    # and every (shape, size) seen for that shape across the table.
    by_tier_keys: dict[str, set[tuple[str, str, int]]] = defaultdict(set)
    for w, s, sz, slot in cells:
        by_tier_keys[slot].add((w, s, sz))
    all_keys = set().union(*by_tier_keys.values())
    for slot in sorted(tier_slots):
        missing_keys = sorted(all_keys - by_tier_keys[slot])
        if missing_keys:
            sample = ", ".join(f"{w}/{s}/{sz}" for w, s, sz in missing_keys[:5])
            die(f"`{path}` tier `{slot}` is missing row(s): {sample}")

    if require_full:
        expected_all: set[tuple[str, str, int]] = set()
        for w, shapes in EXPECTED_SHAPES.items():
            for s in shapes:
                sizes = (65536,) if s == "header_block" else ALL_SIZES
                for sz in sizes:
                    expected_all.add((w, s, sz))
        missing_full = sorted(expected_all - all_keys)
        if missing_full:
            sample = ", ".join(f"{w}/{s}/{sz}" for w, s, sz in missing_full[:5])
            die(f"`{path}` is missing full-suite row(s): {sample}")
    else:
        # Even without --full, if a workload is present, every shape of that workload
        # seen in the table must cover all sizes seen for that shape, and every
        # workload in the same shape-group must match if other workloads of that
        # family exist.
        shapes_sizes: dict[str, set[int]] = defaultdict(set)
        for w, s, sz in all_keys:
            shapes_sizes[s].add(sz)
        for w in seen_workloads:
            for s in EXPECTED_SHAPES[w]:
                if any(wk == w and sk == s for wk, sk, _ in all_keys):
                    for sz in shapes_sizes[s]:
                        if (w, s, sz) not in all_keys:
                            die(f"`{path}` is missing row {w}/{s}/{sz}")

    return host_meta, rows


def score_cell(workload: str, cmap: dict[str, dict]) -> dict:
    m1 = cmap["memspan"]
    m2 = cmap["memspan#2"]
    if m1["status"] != "ok" or m2["status"] != "ok":
        die(f"memspan row unavailable in {workload}/{m1['shape']}/{m1['size']}/{m1['tier']}")

    m1_ns = float(m1["min_ns"])
    m2_ns = float(m2["min_ns"])
    floor = abs(m1_ns / m2_ns - 1.0)
    tier = str(m1["tier"])
    asked = str(m1.get("asked") or tier)

    opponents = [
        r for name, r in cmap.items() if name not in ("memspan", "memspan#2")
    ]
    info_dispatched = [
        r for r in opponents if r["kind"] == "dispatched" and r["status"] == "ok"
    ]
    info_str = ", ".join(
        f"{r['contender']}: {float(r['min_ns']):.2f} ns ({m1_ns / float(r['min_ns']):.3f}x)"
        for r in sorted(info_dispatched, key=lambda x: x["contender"])
    ) or "-"

    if workload in TRACKING_WORKLOADS:
        return {
            "workload": workload,
            "shape": m1["shape"],
            "size": int(m1["size"]),
            "tier": tier,
            "asked": asked,
            "memspan_ns": m1_ns,
            "memspan2_ns": m2_ns,
            "floor": floor,
            "best_opp": "-",
            "best_opp_ns": None,
            "ratio": None,
            "info": info_str,
            "verdict": "TRACKING",
        }

    if workload in REQUIRES_FEARLESS_SIMD:
        fs = cmap.get("fearless_simd")
        if fs is None or fs["status"] == "unavailable":
            return {
                "workload": workload,
                "shape": m1["shape"],
                "size": int(m1["size"]),
                "tier": tier,
                "asked": asked,
                "memspan_ns": m1_ns,
                "memspan2_ns": m2_ns,
                "floor": floor,
                "best_opp": "fearless_simd (unavailable)",
                "best_opp_ns": None,
                "ratio": None,
                "info": info_str,
                "verdict": "OPPONENT-UNAVAILABLE",
            }

    # H1: In sse2 rows, only pinned opponents count toward best opponent;
    # dispatched opponents are informational only. In avx2, native/avx512, and
    # neon rows, both pinned and dispatched opponents count.
    if tier == "sse2":
        candidates = [r for r in opponents if r["kind"] == "pinned" and r["status"] == "ok"]
    else:
        candidates = [r for r in opponents if r["status"] == "ok"]

    if not candidates:
        return {
            "workload": workload,
            "shape": m1["shape"],
            "size": int(m1["size"]),
            "tier": tier,
            "asked": asked,
            "memspan_ns": m1_ns,
            "memspan2_ns": m2_ns,
            "floor": floor,
            "best_opp": "unavailable",
            "best_opp_ns": None,
            "ratio": None,
            "info": info_str,
            "verdict": "OPPONENT-UNAVAILABLE",
        }

    best = min(candidates, key=lambda r: float(r["min_ns"]))
    best_ns = float(best["min_ns"])
    ratio = m1_ns / best_ns
    verdict = "LOSS" if ratio > (1.0 + floor) else "PASS"
    return {
        "workload": workload,
        "shape": m1["shape"],
        "size": int(m1["size"]),
        "tier": tier,
        "asked": asked,
        "memspan_ns": m1_ns,
        "memspan2_ns": m2_ns,
        "floor": floor,
        "best_opp": str(best["contender"]),
        "best_opp_ns": best_ns,
        "ratio": ratio,
        "info": info_str,
        "verdict": verdict,
    }


def score_table(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str, int, str], dict[str, dict]] = defaultdict(dict)
    order: list[tuple[str, str, int, str]] = []
    for r in rows:
        key = (
            str(r["workload"]),
            str(r["shape"]),
            int(r["size"]),
            str(r.get("asked") or r["tier"]),
        )
        if key not in grouped:
            order.append(key)
        grouped[key][str(r["contender"])] = r
    return [score_cell(key[0], grouped[key]) for key in order]


def render_single(host: dict[str, str], scored: list[dict]) -> str:
    counts = defaultdict(int)
    for row in scored:
        counts[row["verdict"]] += 1

    lines = [
        f"## Exit test: {host['cpu']} (best={host['best']})",
        "",
        f"- cpu: `{host['cpu']}`",
        f"- family: `{host['family']}`, model: `{host['model']}`, hypervisor: `{host['hypervisor']}`, best: `{host['best']}`",
        "- summary: "
        + ", ".join(
            f"{k}={counts[k]}"
            for k in ("PASS", "LOSS", "OPPONENT-UNAVAILABLE", "TRACKING")
            if counts[k]
        ),
        "",
        "| workload | shape | size | asked | tier | memspan (ns) | memspan#2 (ns) | floor | best opponent | opp (ns) | ratio | dispatched (info) | verdict |",
        "|---|---|---:|---|---|---:|---:|---:|---|---:|---:|---|---|",
    ]
    for r in scored:
        opp_ns = f"{r['best_opp_ns']:.2f}" if r["best_opp_ns"] is not None else "-"
        ratio = f"{r['ratio']:.3f}" if r["ratio"] is not None else "-"
        lines.append(
            f"| `{r['workload']}` | `{r['shape']}` | {r['size']} | `{r['asked']}` | `{r['tier']}` | "
            f"{r['memspan_ns']:.2f} | {r['memspan2_ns']:.2f} | {r['floor']:.3f} | "
            f"`{r['best_opp']}` | {opp_ns} | {ratio} | {r['info']} | **{r['verdict']}** |"
        )
    return "\n".join(lines) + "\n"


def render_merged(tables: list[tuple[dict[str, str], list[dict]]]) -> str:
    by_model: dict[tuple[str, str, str], list[tuple[dict[str, str], list[dict]]]] = defaultdict(list)
    for host, scored in tables:
        mkey = (host["family"], host["model"], host["best"])
        by_model[mkey].append((host, scored))

    lines = ["## Exit test: merged per-model verdicts", ""]
    lines.append(f"- total runs: {len(tables)}, distinct models: {len(by_model)}")
    lines.append("")
    lines.append("| family | model | best | cpu | hypervisor | runs | PASS | OPEN | LOSS | OPPONENT-UNAVAILABLE | TRACKING |")
    lines.append("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|")

    model_sections: list[str] = []
    for mkey in sorted(by_model):
        entries = by_model[mkey]
        host0 = entries[0][0]
        n_runs = len(entries)

        by_row: dict[tuple[str, str, int, str, str], list[dict]] = defaultdict(list)
        row_order: list[tuple[str, str, int, str, str]] = []
        for _, scored in entries:
            for r in scored:
                rkey = (r["workload"], r["shape"], r["size"], r["asked"], r["tier"])
                if rkey not in by_row:
                    row_order.append(rkey)
                by_row[rkey].append(r)

        counts = defaultdict(int)
        table_rows: list[str] = []
        for rkey in row_order:
            obs = by_row[rkey]
            verdicts = [o["verdict"] for o in obs]
            if "OPPONENT-UNAVAILABLE" in verdicts:
                final = "OPPONENT-UNAVAILABLE"
            elif all(v == "TRACKING" for v in verdicts):
                final = "TRACKING"
            else:
                losses = sum(1 for v in verdicts if v == "LOSS")
                if losses == 0:
                    final = "PASS"
                elif losses == 1:
                    final = "OPEN"
                else:
                    final = "LOSS"
            counts[final] += 1
            ratios = [o["ratio"] for o in obs if o["ratio"] is not None]
            floors = [o["floor"] for o in obs]
            max_ratio = f"{max(ratios):.3f}" if ratios else "-"
            max_floor = f"{max(floors):.3f}"
            opp = obs[0]["best_opp"]
            info = obs[0]["info"]
            loss_n = sum(1 for v in verdicts if v == "LOSS")
            table_rows.append(
                f"| `{rkey[0]}` | `{rkey[1]}` | {rkey[2]} | `{rkey[3]}` | `{rkey[4]}` | "
                f"`{opp}` | {max_ratio} | {max_floor} | {loss_n}/{len(obs)} | {info} | **{final}** |"
            )

        lines.append(
            f"| `{mkey[0]}` | `{mkey[1]}` | `{mkey[2]}` | `{host0['cpu']}` | `{host0['hypervisor']}` | "
            f"{n_runs} | {counts['PASS']} | {counts['OPEN']} | {counts['LOSS']} | "
            f"{counts['OPPONENT-UNAVAILABLE']} | {counts['TRACKING']} |"
        )
        model_sections.append(
            f"\n### Model family={mkey[0]} model={mkey[1]} best={mkey[2]} ({host0['cpu']}, {n_runs} run(s))\n\n"
            "| workload | shape | size | asked | tier | best opponent | max ratio | max floor | loss runs | dispatched (info) | verdict |\n"
            "|---|---|---:|---|---|---|---:|---:|---:|---|---|\n"
            + "\n".join(table_rows)
            + "\n"
        )

    return "\n".join(lines) + "\n" + "".join(model_sections)


def combine_round_jsons(paths: list[str], out_path: str) -> None:
    """Combine multiple alternating-round JSON files for one sweep value by
    taking the minimum `min_ns` per `(workload, shape, size, asked, contender)`."""
    if not paths:
        die("combine_round_jsons requires at least one JSON path")
    merged: dict[tuple[str, str, int, str, str], dict] = {}
    order: list[tuple[str, str, int, str, str]] = []
    for path in paths:
        _, rows = load_table(path, require_full=False)
        for r in rows:
            key = (
                str(r["workload"]),
                str(r["shape"]),
                int(r["size"]),
                str(r.get("asked") or r["tier"]),
                str(r["contender"]),
            )
            if key not in merged:
                order.append(key)
                copy = dict(r)
                copy["rounds"] = int(r["rounds"])
                merged[key] = copy
            else:
                cur = merged[key]
                cur["rounds"] = int(cur["rounds"]) + int(r["rounds"])
                if r["status"] == "ok" and (
                    cur["status"] != "ok" or float(r["min_ns"]) < float(cur["min_ns"])
                ):
                    cur["min_ns"] = float(r["min_ns"])
                    cur["status"] = "ok"
    out_rows = [merged[k] for k in order]
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(out_rows, handle, indent=2)
        handle.write("\n")


def render_sweep(cfg_name: str, items: list[tuple[str, str]]) -> str:
    """Render a side-by-side comparison table across sweep `(value, json_path)` pairs,
    grouped by runner model `(family, model, best)`."""
    # Group files by (model_key, cpu, hypervisor) -> value -> list of scored tables
    by_model: dict[
        tuple[str, str, str, str], dict[str, list[list[dict]]]
    ] = defaultdict(lambda: defaultdict(list))
    values_order: list[str] = []
    for val, path in items:
        if val not in values_order:
            values_order.append(val)
        host, rows = load_table(path, require_full=False)
        scored = score_table(rows)
        mkey = (host["family"], host["model"], host["best"], host["cpu"])
        by_model[mkey][val].append(scored)

    lines = [f"## Sweep report: `{cfg_name}` (values: {', '.join(values_order)})", ""]
    for mkey in sorted(by_model):
        family, model, best, cpu = mkey
        val_map = by_model[mkey]
        lines.append(f"### `{cpu}` (family={family}, model={model}, best={best})")
        lines.append("")
        hdr = "| workload | shape | size | tier | opp | " + " | ".join(
            f"{cfg_name}={v} (ns / ratio)" for v in values_order
        ) + " | fastest |"
        sep = "|---|---|---:|---|---|" + "|".join("---:" for _ in values_order) + "|---|"
        lines.extend([hdr, sep])

        # Collect row keys in order from the first available table
        row_order: list[tuple[str, str, int, str, str]] = []
        seen: set[tuple[str, str, int, str, str]] = set()
        # (rkey, val) -> list of scored dicts
        cells: dict[tuple[tuple[str, str, int, str, str], str], list[dict]] = defaultdict(list)
        for val in values_order:
            for scored in val_map.get(val, ()):
                for r in scored:
                    rkey = (r["workload"], r["shape"], r["size"], r["asked"], r["tier"])
                    if rkey not in seen:
                        seen.add(rkey)
                        row_order.append(rkey)
                    cells[(rkey, val)].append(r)

        for rkey in row_order:
            workload, shape, size, _asked, tier = rkey
            opp = "-"
            best_val = "-"
            best_ns = float("inf")
            cols: list[str] = []
            for val in values_order:
                obs = cells.get((rkey, val), [])
                if not obs:
                    cols.append("-")
                    continue
                if opp == "-":
                    opp = obs[0]["best_opp"]
                # Use median across runs if multiple runners of the same model exist,
                # or single observation when one runner.
                ms = sorted(o["memspan_ns"] for o in obs)
                med_ns = ms[len(ms) // 2]
                ratios = sorted(o["ratio"] for o in obs if o["ratio"] is not None)
                ratio_str = f" ({ratios[len(ratios) // 2]:.3f}x)" if ratios else ""
                cols.append(f"{med_ns:.1f}{ratio_str}")
                if med_ns < best_ns:
                    best_ns = med_ns
                    best_val = val
            lines.append(
                f"| `{workload}` | `{shape}` | {size} | `{tier}` | `{opp}` | "
                + " | ".join(cols)
                + f" | **{best_val}** |"
            )
        lines.append("")

    return "\n".join(lines)


def selftest() -> int:
    import shutil
    import subprocess
    import tempfile

    failures: list[str] = []
    root = tempfile.mkdtemp(prefix="exit-test-selftest-")

    def make_host(best: str = "avx2") -> dict[str, str]:
        return {
            "cpu": "AMD EPYC 7763",
            "family": "25",
            "model": "1",
            "hypervisor": "Microsoft",
            "best": best,
        }

    def row(
        workload: str,
        shape: str,
        size: int,
        tier: str,
        asked: str,
        contender: str,
        kind: str,
        status: str,
        min_ns: float,
        host: dict[str, str],
    ) -> dict:
        return {
            "workload": workload,
            "shape": shape,
            "size": size,
            "tier": tier,
            "asked": asked,
            "contender": contender,
            "kind": kind,
            "status": status,
            "min_ns": min_ns,
            "rounds": 7,
            **host,
        }

    def run_cli(paths: list[str]) -> tuple[int, str]:
        proc = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--json", *paths],
            capture_output=True,
            text=True,
        )
        return proc.returncode, proc.stdout + proc.stderr

    def write_json(name: str, data: object) -> str:
        p = os.path.join(root, name)
        with open(p, "w", encoding="utf-8") as h:
            json.dump(data, h)
        return p

    def expect(label: str, cond: bool, out: str) -> None:
        print(f"  {'ok' if cond else 'FAILED'}: {label}")
        if not cond:
            failures.append(label)
            print("    " + out.replace("\n", "\n    "))

    try:
        host_avx2 = make_host("avx2")

        # 1. Exact boundary: PASS at ratio == 1 + floor, LOSS at ratio == 1 + floor + 0.01
        # memspan=100.0, memspan#2=80.0 -> floor = |1.25 - 1| = 0.25 exact.
        pass_rows = [
            row("delim_4", "single", 64, "avx2", "avx2", "memspan", "pinned", "ok", 100.0, host_avx2),
            row("delim_4", "single", 64, "avx2", "avx2", "memspan#2", "pinned", "ok", 80.0, host_avx2),
            row("delim_4", "single", 64, "avx2", "avx2", "fulmar", "pinned", "ok", 120.0, host_avx2),
            row("delim_4", "single", 64, "avx2", "avx2", "fearless_simd", "pinned", "ok", 80.0, host_avx2),
        ]
        code, out = run_cli([write_json("boundary_pass.json", pass_rows)])
        expect("PASS at ratio == 1 + floor", code == 0 and "**PASS**" in out, out)

        loss_rows = [
            row("delim_4", "single", 64, "avx2", "avx2", "memspan", "pinned", "ok", 100.0, host_avx2),
            row("delim_4", "single", 64, "avx2", "avx2", "memspan#2", "pinned", "ok", 80.0, host_avx2),
            row("delim_4", "single", 64, "avx2", "avx2", "fulmar", "pinned", "ok", 120.0, host_avx2),
            row("delim_4", "single", 64, "avx2", "avx2", "fearless_simd", "pinned", "ok", 100.0 / 1.26, host_avx2),
        ]
        code, out = run_cli([write_json("boundary_loss.json", loss_rows)])
        expect("LOSS at ratio == 1 + floor + 0.01", code == 0 and "**LOSS**" in out, out)

        # 2. H1: sse2 row with fast dispatched memchr (30% faster) and slower pinned memchr_arch (10% slower) -> PASS
        h1_sse2 = [
            row("delim_3", "single", 64, "sse2", "sse2", "memspan", "pinned", "ok", 100.0, host_avx2),
            row("delim_3", "single", 64, "sse2", "sse2", "memspan#2", "pinned", "ok", 100.0, host_avx2),
            row("delim_3", "single", 64, "sse2", "sse2", "memchr_arch", "pinned", "ok", 110.0, host_avx2),
            row("delim_3", "single", 64, "sse2", "sse2", "memchr", "dispatched", "ok", 70.0, host_avx2),
        ]
        code, out = run_cli([write_json("h1_sse2.json", h1_sse2)])
        expect(
            "H1 sse2 row passes with memchr in informational column",
            code == 0 and "**PASS**" in out and "memchr: 70.00 ns" in out and "`memchr_arch`" in out,
            out,
        )

        # Same numbers at avx2 -> LOSS
        h1_avx2 = [
            row("delim_3", "single", 64, "avx2", "avx2", "memspan", "pinned", "ok", 100.0, host_avx2),
            row("delim_3", "single", 64, "avx2", "avx2", "memspan#2", "pinned", "ok", 100.0, host_avx2),
            row("delim_3", "single", 64, "avx2", "avx2", "memchr_arch", "pinned", "ok", 110.0, host_avx2),
            row("delim_3", "single", 64, "avx2", "avx2", "memchr", "dispatched", "ok", 70.0, host_avx2),
        ]
        code, out = run_cli([write_json("h1_avx2.json", h1_avx2)])
        expect(
            "H1 same numbers in avx2 row give LOSS",
            code == 0 and "**LOSS**" in out and "`memchr`" in out,
            out,
        )

        # 3. Q1: native AVX-512 (c) row with unavailable fearless_simd -> OPPONENT-UNAVAILABLE
        host_512 = make_host("avx512")
        q1_rows = [
            row("tchar", "single", 64, "avx512", "native", "memspan", "pinned", "ok", 10.0, host_512),
            row("tchar", "single", 64, "avx512", "native", "memspan#2", "pinned", "ok", 10.0, host_512),
            row("tchar", "single", 64, "avx512", "native", "fulmar", "pinned", "ok", 50.0, host_512),
            row("tchar", "single", 64, "avx512", "native", "fearless_simd", "pinned", "unavailable", 0.0, host_512),
        ]
        code, out = run_cli([write_json("q1_unavail.json", q1_rows)])
        expect(
            "Q1 native avx512 (c) row with unavailable fearless_simd gives OPPONENT-UNAVAILABLE",
            code == 0 and "**OPPONENT-UNAVAILABLE**" in out and "**PASS**" not in out,
            out,
        )

        # 4. Refusal: missing row
        missing_row = pass_rows[:-1]
        code, out = run_cli([write_json("missing_row.json", missing_row)])
        expect("missing row exits 1", code == 1 and "missing contender" in out, out)

        # 5. Refusal: missing model fields
        for field in MODEL_FIELDS:
            bad = [dict(r) for r in pass_rows]
            for r in bad:
                del r[field]
            code, out = run_cli([write_json(f"no_{field}.json", bad)])
            expect(f"missing model field `{field}` exits 1", code == 1 and field in out, out)

        # 6. Refusal: tier mismatch while asked tier available
        bad_tier = [
            row("delim_4", "single", 64, "sse2", "avx2", c, "pinned", "ok", 100.0, host_avx2)
            for c in ("memspan", "memspan#2", "fulmar", "fearless_simd")
        ]
        code, out = run_cli([write_json("bad_tier.json", bad_tier)])
        expect("tier label differs from available asked tier exits 1", code == 1, out)

        # 7. M8 merge: 1 loss + 1 pass -> OPEN; 2 losses -> LOSS
        p_pass = write_json("m8_pass.json", pass_rows)
        p_loss1 = write_json("m8_loss1.json", loss_rows)
        p_loss2 = write_json("m8_loss2.json", loss_rows)
        code, out = run_cli([p_pass, p_loss1])
        expect("M8 merge single loss -> OPEN", code == 0 and "**OPEN**" in out, out)
        code, out = run_cli([p_loss1, p_loss2])
        expect("M8 merge reproduced loss -> LOSS", code == 0 and "**LOSS**" in out, out)

        # 8. Sweep combine + sweep report
        p_r1 = write_json("sweep_v0_r1.json", pass_rows)
        pass_rows_faster = [dict(r) for r in pass_rows]
        pass_rows_faster[0]["min_ns"] = 70.0
        p_r2 = write_json("sweep_v0_r2.json", pass_rows_faster)
        combined = os.path.join(root, "sweep_v0.json")
        combine_round_jsons([p_r1, p_r2], combined)
        proc = subprocess.run(
            [
                sys.executable,
                os.path.abspath(__file__),
                "--sweep-cfg",
                "memspan_needle_probe",
                "--sweep-item",
                f"0={combined}",
                "--sweep-item",
                f"32={p_r1}",
            ],
            capture_output=True,
            text=True,
        )
        out = proc.stdout + proc.stderr
        expect(
            "sweep report picks faster value (0 over 32)",
            proc.returncode == 0 and "70.0" in out and "**0**" in out,
            out,
        )
    finally:
        shutil.rmtree(root, ignore_errors=True)

    print("selftest:", "FAILED" if failures else "ok")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--full", action="store_true", help="require every expected row of the full suite")
    parser.add_argument("--json", nargs="+", help="one or more exit-test JSON files")
    parser.add_argument(
        "--combine-out",
        help="combine --json alternating-round files into one min-per-cell JSON at this path",
    )
    parser.add_argument(
        "--sweep-cfg",
        help="cfg name for sweep comparison report (paired with --sweep-item)",
    )
    parser.add_argument(
        "--sweep-item",
        action="append",
        default=[],
        help="VALUE=PATH pair for --sweep-cfg comparison report (repeatable)",
    )
    args = parser.parse_args()

    if args.selftest:
        return selftest()
    if args.combine_out:
        if not args.json:
            die("--combine-out requires --json <file>...")
        combine_round_jsons(args.json, args.combine_out)
        return 0
    if args.sweep_cfg:
        if not args.sweep_item:
            die("--sweep-cfg requires at least one --sweep-item VALUE=PATH")
        items: list[tuple[str, str]] = []
        for raw in args.sweep_item:
            if "=" not in raw:
                die(f"invalid --sweep-item `{raw}` (expected VALUE=PATH)")
            val, path = raw.split("=", 1)
            items.append((val, path))
        sys.stdout.write(render_sweep(args.sweep_cfg, items))
        return 0
    if not args.json:
        die("missing --json <file>...")

    tables = []
    for path in args.json:
        host, rows = load_table(path, require_full=args.full)
        scored = score_table(rows)
        tables.append((host, scored))

    if len(tables) == 1:
        sys.stdout.write(render_single(tables[0][0], tables[0][1]))
    else:
        sys.stdout.write(render_merged(tables))
    return 0


if __name__ == "__main__":
    sys.exit(main())
