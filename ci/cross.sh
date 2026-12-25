#!/usr/bin/env bash
# Build a list of targets sequentially in one target directory.
#
# Usage: ci/cross.sh <build|lib-no-default> <target>...
#
# Continues after a failure, prints one status line per target, and exits
# non-zero at the end listing every target that failed.
set -uo pipefail

if [ "$#" -lt 2 ]; then
  echo "usage: $0 <build|lib-no-default> <target>..." >&2
  exit 2
fi

mode="$1"
shift

case "$mode" in
  build)
    build_args=(build)
    ;;
  lib-no-default)
    build_args=(build --lib --no-default-features)
    ;;
  *)
    echo "error: unknown mode '$mode' (expected build or lib-no-default)" >&2
    exit 2
    ;;
esac

failed=()
summary=()

for target in "$@"; do
  start_s="$(date +%s)"
  echo "::group::cross ${mode} ${target}"
  if rustup target add "$target" && cargo "${build_args[@]}" --target "$target"; then
    rc=0
  else
    rc=$?
  fi
  echo "::endgroup::"
  elapsed=$(( $(date +%s) - start_s ))
  if [ "$rc" -eq 0 ]; then
    line="[ok]   ${target} (${elapsed}s)"
  else
    line="[FAIL] ${target} (${elapsed}s, exit ${rc})"
    failed+=("$target")
  fi
  echo "$line"
  summary+=("$line")
done

echo ""
echo "=== cross summary (${mode}) ==="
for line in "${summary[@]}"; do
  echo "  $line"
done

if [ "${#failed[@]}" -gt 0 ]; then
  echo "::error::cross (${mode}) failed for ${#failed[@]} target(s): ${failed[*]}"
  exit 1
fi
