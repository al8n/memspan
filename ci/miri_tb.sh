#!/bin/bash
set -e

if [ -z "$1" ] || [ -z "$2" ]; then
  echo "usage: $0 <target> <the tier that miri runs there>"
  exit 1
fi

TARGET="$1"
TIER="$2"

# Install cross-compilation toolchain on Linux
if [ "$(uname)" = "Linux" ]; then
  case "$TARGET" in
    aarch64-unknown-linux-gnu)
      sudo apt-get update && sudo apt-get install -y gcc-aarch64-linux-gnu
      ;;
    i686-unknown-linux-gnu)
      sudo apt-get update && sudo apt-get install -y gcc-multilib
      ;;
    powerpc64-unknown-linux-gnu)
      sudo apt-get update && sudo apt-get install -y gcc-powerpc64-linux-gnu
      ;;
    s390x-unknown-linux-gnu)
      sudo apt-get update && sudo apt-get install -y gcc-s390x-linux-gnu
      ;;
    riscv64gc-unknown-linux-gnu)
      sudo apt-get update && sudo apt-get install -y gcc-riscv64-linux-gnu
      ;;
  esac
fi

rustup toolchain install nightly --component miri
rustup override set nightly
cargo miri setup

export MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-disable-isolation -Zmiri-symbolic-alignment-check -Zmiri-tree-borrows"

RUSTFLAGS="$RUSTFLAGS --cfg memspan_tier_probe" \
  bash ci/tier_probe.sh "$TIER" cargo miri test --target "$TARGET"

# MUST FAIL: the canary reads one byte past a heap block.
MEMSPAN_EXPECT_TIER="$TIER" \
  RUSTFLAGS="$RUSTFLAGS --cfg memspan_tier_probe --cfg memspan_canary_overread" \
  bash ci/must_fail.sh "the over-read canary under miri" \
  'Undefined Behavior' 'at or beyond the end of the allocation' \
  -- cargo miri test --target "$TARGET" --test tier_probe

cargo miri test --lib --tests --target "$TARGET"
cargo miri test --doc --target "$TARGET"
