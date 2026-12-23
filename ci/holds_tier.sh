#!/usr/bin/env bash
# Says whether this runner can run a leg named for <tier>.
#
# Usage: ci/holds_tier.sh <tier> >>"$GITHUB_ENV"
#
# Prints HOLDS_TIER=yes or HOLDS_TIER=no. A hosted x86-64 runner may or may not
# have AVX-512, and no label asks for it. So a leg for that tier ends early on a
# runner without the whole Ice Lake set, and the CI job `avx512-ran` fails when
# all legs of a tool did. Any other tier is `yes`: the tier probe that the leg
# starts with fails on a runner that lacks it.
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "usage: $0 <tier>" >&2
  exit 2
fi

if [ "$1" != avx512 ]; then
  echo "HOLDS_TIER=yes"
  exit 0
fi

status=0
missing="$(bash "$(dirname "$0")/cpu_tier.sh" missing avx512)" || status=$?
case "$status" in
  0)
    echo "HOLDS_TIER=yes"
    ;;
  1)
    echo "::notice::this runner lacks $missing, so this AVX-512 leg ends here" >&2
    echo "HOLDS_TIER=no"
    ;;
  *)
    exit "$status"
    ;;
esac
