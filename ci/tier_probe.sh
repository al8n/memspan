#!/usr/bin/env bash
# Runs `tests/tier_probe.rs` and requires that its one test ran and passed.
#
# Usage: ci/tier_probe.sh <tier> <cargo command...>
#
# <tier> becomes MEMSPAN_EXPECT_TIER: the tier the build's flags select, one of
# scalar, sse42, avx2, avx512, neon or simd128. The cargo command is the leg's
# own, such as `cargo test --target x86_64-unknown-linux-gnu` or
# `cargo miri test --target x86_64-unknown-linux-gnu`, and the caller's
# RUSTFLAGS must carry `--cfg memspan_tier_probe`. Without that cfg the test
# fails, because it would have counted nothing.
#
# A passing run must report `1 passed`: the probe is one test, and a filter or
# a cfg that left the binary with none would otherwise exit 0.
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "usage: $0 <tier> <cargo command...>" >&2
  exit 2
fi

tier="$1"
shift
log="$(mktemp)"

MEMSPAN_EXPECT_TIER="$tier" "$@" --test tier_probe -- --nocapture 2>&1 | tee "$log"

if ! grep -Eq '^test result: ok\. 1 passed' "$log"; then
  echo "::error::the tier probe reported no passing test at $tier, so it checked nothing"
  exit 1
fi
