#!/usr/bin/env bash
# Runs the existing benches on a base revision and on the checked-out head, in
# one job, for the informational A/B table of `.github/workflows/benchmark.yml`.
#
# Usage: ci/ab_bench.sh <base-rev> <work-dir>
#
# The head is the checked-out tree. The base is <base-rev>, checked out into a
# worktree of its own under <work-dir>. Each side builds into its own target
# directory and saves its results under its own criterion baseline, `base` or
# `head`, in one shared <work-dir>/criterion, where `ci/ab_compare.py` pairs
# them.
#
# Both sides are built before either is measured, so no compile overlaps a
# measurement. The benches then alternate sides one bench target at a time,
# and alternate which side goes first, so drift in the runner's speed during
# the run falls on both sides alike instead of on whichever ran second.
#
# A bench target only one side declares cannot be compared, so it is named and
# not run.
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

# One side's `cargo bench`, built or run, in its own tree and target directory.
side() {
  local name="$1"
  shift
  local tree="$head_tree"
  [ "$name" = head ] || tree="$base_tree"
  (
    cd "$tree"
    CARGO_TARGET_DIR="$work/target-$name" CRITERION_HOME="$criterion_home" cargo bench "$@"
  )
}

echo "::group::build both sides"
side base --no-run
side head --no-run
echo "::endgroup::"

index=0
for bench in "${common[@]}"; do
  if [ $((index % 2)) -eq 0 ]; then order=(base head); else order=(head base); fi
  for name in "${order[@]}"; do
    echo "::group::$bench on the $name"
    side "$name" --bench "$bench" -- --quick --save-baseline "$name"
    echo "::endgroup::"
  done
  index=$((index + 1))
done
