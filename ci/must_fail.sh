#!/usr/bin/env bash
# Runs a command that must fail, and must fail with the given report text.
#
# Usage: ci/must_fail.sh <what> <signature>... -- <command...>
#
# A must-fail step proves that a gate can see a defect it was handed. If the
# command succeeds, the tool did not report the defect. If it fails and its
# output lacks any one signature, it failed for some other reason, a typo or a
# broken build, and proves nothing. Either way the step fails. Only the first
# `--` ends the signatures, so the command may carry one of its own.
set -uo pipefail

usage() {
  echo "usage: $0 <what> <signature>... -- <command...>" >&2
  exit 2
}

[ "$#" -ge 1 ] || usage
what="$1"
shift

signatures=()
while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do
  signatures+=("$1")
  shift
done
[ "$#" -ge 2 ] && [ "${#signatures[@]}" -ge 1 ] || usage
shift

log="$(mktemp)"
if "$@" >"$log" 2>&1; then
  echo "::error::$what ran clean: the tool did not report the defect it exists to catch"
  cat "$log"
  exit 1
fi

for signature in "${signatures[@]}"; do
  if ! grep -qF -- "$signature" "$log"; then
    echo "::error::$what failed, but its output does not carry: $signature"
    cat "$log"
    exit 1
  fi
done

echo "$what failed, as it must, with:"
for signature in "${signatures[@]}"; do
  grep -F -m 1 -- "$signature" "$log"
done
