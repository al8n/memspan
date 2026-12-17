#!/usr/bin/env bash
# Runs the existing benches on a base revision and on the checked-out head, in
# one job, for `.github/workflows/benchmark.yml`.
#
# Usage: ci/ab_bench.sh <base-rev> <work-dir>
#
# Checks `<base-rev>` out in a detached worktree inside `<work-dir>`, builds
# every bench target on each side in its own target directory with
# `-C symbol-mangling-version=v0`, records each side's built bench executables
# from `cargo bench --no-run --message-format=json` into `<work-dir>/exes-*.json`,
# and runs the targets both declare alternately (`base` then `head` on even
# targets, `head` then `base` on odd) into one shared `<work-dir>/criterion`.
#
# When `AB_SHIFTED_BASE=1`, also builds and times `base-shifted` (the base built
# with `-C llvm-args=-align-all-functions=6`) on `skip_until` and `skip_while`.
# When `AB_SHIFTED_HEAD=1`, also builds and times `head-shifted` (the head built
# with `-C llvm-args=-align-all-functions=6`) on `skip_until` and `skip_while`.
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "usage: $0 <base-rev> <work-dir>" >&2
  exit 2
fi

base_rev="$1"
work="$2"
head_tree="$PWD"
base_tree="$work/base"
criterion_home="$work/criterion"
shifted_base="${AB_SHIFTED_BASE:-0}"
shifted_head="${AB_SHIFTED_HEAD:-0}"

mkdir -p "$work" "$criterion_home"
git worktree add --detach "$base_tree" "$base_rev"

# The bench targets a tree's manifest declares, one per line, sorted.
benches() {
  cargo metadata --no-deps --format-version 1 --manifest-path "$1/Cargo.toml" \
    | python3 -c '
import json, sys
for package in json.load(sys.stdin)["packages"]:
    for target in package["targets"]:
        if "bench" in target["kind"]:
            print(target["name"])
' | sort
}

extract_exes() {
  local build_json="$1"
  local out_json="$2"
  python3 - "$build_json" "$out_json" <<'PY'
import json, sys

exes = {}
with open(sys.argv[1], encoding="utf-8") as handle:
    for line in handle:
        line = line.strip()
        if not line.startswith("{"):
            continue
        msg = json.loads(line)
        if msg.get("reason") != "compiler-artifact":
            continue
        exe = msg.get("executable")
        target = msg.get("target") or {}
        if exe and "bench" in (target.get("kind") or []):
            exes[target["name"]] = exe

with open(sys.argv[2], "w", encoding="utf-8") as out:
    json.dump(exes, out, indent=2)
PY
}

benches "$base_tree" >"$work/benches-base"
benches "$head_tree" >"$work/benches-head"
mapfile -t common < <(comm -12 "$work/benches-base" "$work/benches-head")
only_base="$(comm -23 "$work/benches-base" "$work/benches-head" | paste -sd ' ' -)"
only_head="$(comm -13 "$work/benches-base" "$work/benches-head" | paste -sd ' ' -)"
[ -z "$only_base" ] || echo "only the base declares, so not compared: $only_base"
[ -z "$only_head" ] || echo "only the head declares, so not compared: $only_head"
if [ "${#common[@]}" -eq 0 ]; then
  echo "::error::the base and the head declare no bench target in common"
  exit 1
fi
if [ "$shifted_base" = "1" ] || [ "$shifted_head" = "1" ]; then
  for req in skip_until skip_while; do
    if ! printf '%s\n' "${common[@]}" | grep -qx "$req"; then
      echo "::error::AB_SHIFTED_BASE=1 / AB_SHIFTED_HEAD=1 requires \`$req\` in common benches"
      exit 1
    fi
  done
fi

# One side's `cargo bench`, built or run, in its own tree and target directory.
side() {
  local name="$1"
  local target_dir="$2"
  local extra_flags="$3"
  shift 3
  local tree="$base_tree"
  if [ "$name" = head ] || [ "$name" = head-shifted ]; then
    tree="$head_tree"
  fi
  local flags="${RUSTFLAGS:-}"
  if [ -n "$extra_flags" ]; then
    flags="${flags:+$flags }$extra_flags"
  fi
  flags="${flags:+$flags }-C symbol-mangling-version=v0"
  (
    cd "$tree"
    CARGO_TARGET_DIR="$target_dir" CRITERION_HOME="$criterion_home" RUSTFLAGS="$flags" \
      cargo bench "$@"
  )
}

echo "::group::build both sides"
side base "$work/target-base" "" --no-run --message-format=json >"$work/build-base.json"
extract_exes "$work/build-base.json" "$work/exes-base.json"
side head "$work/target-head" "" --no-run --message-format=json >"$work/build-head.json"
extract_exes "$work/build-head.json" "$work/exes-head.json"
if [ "$shifted_base" = "1" ]; then
  side base-shifted "$work/target-shft" "-C llvm-args=-align-all-functions=6" \
    --bench skip_until --bench skip_while --no-run --message-format=json \
    >"$work/build-base-shifted.json"
  extract_exes "$work/build-base-shifted.json" "$work/exes-base-shifted.json"
fi
if [ "$shifted_head" = "1" ]; then
  side head-shifted "$work/target-hshf" "-C llvm-args=-align-all-functions=6" \
    --bench skip_until --bench skip_while --no-run --message-format=json \
    >"$work/build-head-shifted.json"
  extract_exes "$work/build-head-shifted.json" "$work/exes-head-shifted.json"
fi
echo "::endgroup::"

index=0
for bench in "${common[@]}"; do
  if [ $((index % 2)) -eq 0 ]; then order=(base head); else order=(head base); fi
  for name in "${order[@]}"; do
    echo "::group::$bench on the $name"
    side "$name" "$work/target-$name" "" --bench "$bench" -- --quick --save-baseline "$name"
    echo "::endgroup::"
  done
  if [ "$shifted_base" = "1" ] && { [ "$bench" = "skip_until" ] || [ "$bench" = "skip_while" ]; }; then
    echo "::group::$bench on the base-shifted"
    side base-shifted "$work/target-shft" "-C llvm-args=-align-all-functions=6" \
      --bench "$bench" -- --quick --save-baseline base-shifted
    echo "::endgroup::"
  fi
  if [ "$shifted_head" = "1" ] && { [ "$bench" = "skip_until" ] || [ "$bench" = "skip_while" ]; }; then
    echo "::group::$bench on the head-shifted"
    side head-shifted "$work/target-hshf" "-C llvm-args=-align-all-functions=6" \
      --bench "$bench" -- --quick --save-baseline head-shifted
    echo "::endgroup::"
  fi
  index=$((index + 1))
done
