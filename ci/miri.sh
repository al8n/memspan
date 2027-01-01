#!/usr/bin/env bash
# Unified Miri runner for memspan.
#
# Usage:
#   ci/miri.sh targets <sb|tb> <target:tier>...
#   ci/miri.sh tiers   <sb|tb> <spec>...
#
# Modes:
#   targets  Runs the full Miri suite (tier probe, over-read canary, parallel
#            `--lib --tests`, and `--doc`) for each `target:tier` pair in order.
#   tiers    Runs the x86_64 SIMD-tier Miri legs (`sse2`, `avx2`, `avx512`,
#            `control-avx2-alone`, `control-old-ice-lake`) under `sb` or `tb`.
#
# Continues after a failure across specs in a job, prints one clear status line
# per spec, and exits non-zero at the end listing every failed spec.
set -uo pipefail

usage() {
  echo "usage: $0 targets <sb|tb> <target:tier>... | tiers <sb|tb> <spec>..." >&2
  exit 2
}

[ "$#" -ge 3 ] || usage
mode="$1"
model="$2"
shift 2

base_miriflags="-Zmiri-strict-provenance -Zmiri-disable-isolation -Zmiri-symbolic-alignment-check"
case "$model" in
  sb) export MIRIFLAGS="$base_miriflags" ;;
  tb) export MIRIFLAGS="$base_miriflags -Zmiri-tree-borrows" ;;
  *)
    echo "error: unknown aliasing model '$model' (expected sb or tb)" >&2
    exit 2
    ;;
esac

setup_nightly() {
  if ! rustup component list --installed --toolchain nightly 2>/dev/null | grep -q '^miri-' \
     || ! rustup component list --installed --toolchain nightly 2>/dev/null | grep -q '^rust-src'; then
    rustup toolchain install nightly --no-self-update --component miri --component rust-src || return 1
  fi
  rustup override set nightly || return 1
}

install_linux_cross_pkgs() {
  [ "$(uname)" = "Linux" ] || return 0
  local pkgs=()
  local spec target
  for spec in "$@"; do
    target="${spec%%:*}"
    case "$target" in
      aarch64-unknown-linux-gnu) pkgs+=(gcc-aarch64-linux-gnu) ;;
      i686-unknown-linux-gnu) pkgs+=(gcc-multilib) ;;
      powerpc64-unknown-linux-gnu) pkgs+=(gcc-powerpc64-linux-gnu) ;;
      s390x-unknown-linux-gnu) pkgs+=(gcc-s390x-linux-gnu) ;;
      riscv64gc-unknown-linux-gnu) pkgs+=(gcc-riscv64-linux-gnu) ;;
    esac
  done
  if [ "${#pkgs[@]}" -gt 0 ]; then
    sudo apt-get update && sudo apt-get install -y "${pkgs[@]}"
  fi
}

run_one_target() {
  local target="$1"
  local tier="$2"
  local base_rustflags="${RUSTFLAGS:-}"

  cargo miri setup --target "$target" || return 1

  RUSTFLAGS="${base_rustflags} --cfg memspan_tier_probe" \
    bash ci/tier_probe.sh "$tier" cargo miri test --target "$target" || return 1

  # MUST FAIL: the canary reads one byte past a heap block.
  MEMSPAN_EXPECT_TIER="$tier" \
    RUSTFLAGS="${base_rustflags} --cfg memspan_tier_probe --cfg memspan_canary_overread" \
    bash ci/must_fail.sh "the over-read canary under miri" \
    'Undefined Behavior' 'at or beyond the end of the allocation' \
    -- cargo miri test --target "$target" --test tier_probe || return 1

  RUSTFLAGS="${base_rustflags}" \
    python3 ci/miri_run.py --package memspan --target "$target" --all-tests --require-each || return 1

  RUSTFLAGS="${base_rustflags}" \
    cargo miri test --doc --target "$target" || return 1
}

TIER_DIFF_TESTS=(
  short_run_differential
  skip_until_or_non_ascii
  coverage_gaps
  skip_class_macro
  dispatch
  field_content
  pair
  alignment_differential
  block_mask
  ascii_str
  rooms
  first_of_class_16
)

run_one_tier() {
  local spec="$1"
  local expect feats control=""
  case "$spec" in
    sse2 | avx2 | avx512)
      expect="$spec"
      feats="$(bash ci/cpu_tier.sh rustflags "$spec")" || return 1
      ;;
    control-avx2-alone)
      expect="sse2"
      feats="-C target-feature=+avx2"
      control="avx2-alone"
      ;;
    control-old-ice-lake)
      expect="avx2"
      local avx2_feats
      avx2_feats="$(bash ci/cpu_tier.sh rustflags avx2)" || return 1
      feats="${avx2_feats},+avx512f,+avx512bw,+avx512vbmi2"
      control="old-ice-lake"
      ;;
    *)
      echo "::error::unknown miri tier spec '$spec'" >&2
      return 2
      ;;
  esac

  echo "resolved tier features for ${spec} (expect=${expect}): ${feats}"

  RUSTFLAGS="-Dwarnings --cfg memspan_tier_probe ${feats}" \
    bash ci/tier_probe.sh "$expect" cargo miri test --target x86_64-unknown-linux-gnu || return 1

  if [ -n "$control" ]; then
    return 0
  fi

  RUSTFLAGS="-Dwarnings --cfg memspan_tier_probe ${feats}" \
    python3 ci/miri_run.py --package memspan --target x86_64-unknown-linux-gnu \
    --require-each --tests "${TIER_DIFF_TESTS[@]}" || return 1

  # MUST FAIL: the canary reads one byte past an 8-byte heap block.
  RUSTFLAGS="-Dwarnings --cfg memspan_tier_probe --cfg memspan_canary_overread ${feats}" \
  MEMSPAN_EXPECT_TIER="$expect" \
    bash ci/must_fail.sh "the over-read canary under miri" \
    'Undefined Behavior' 'at or beyond the end of the allocation' \
    -- cargo miri test --target x86_64-unknown-linux-gnu --test tier_probe || return 1

  # MUST FAIL: a copy into a room takes the value from a plain byte behind it.
  RUSTFLAGS="-Dwarnings --cfg memspan_tier_probe --cfg memspan_canary_uninit ${feats}" \
    bash ci/must_fail.sh "a copy that empties a plain byte under miri" \
    'running 1 test' 'Undefined Behavior' 'uninitialized' \
    -- cargo miri test --target x86_64-unknown-linux-gnu --test rooms \
    -- --exact plain_bytes_stay_readable_behind_a_match_in_every_place || return 1
}

case "$mode" in
  targets)
    install_linux_cross_pkgs "$@" || exit 1
    setup_nightly || exit 1
    python3 ci/miri_run.py --selftest || exit 1
    failed=()
    summary=()
    for spec in "$@"; do
      target="${spec%%:*}"
      tier="${spec#*:}"
      if [ -z "$target" ] || [ -z "$tier" ] || [ "$target" = "$spec" ]; then
        echo "::error::invalid target:tier spec '$spec'" >&2
        exit 2
      fi
      start_s="$(date +%s)"
      echo "::group::miri ${model} ${target} (${tier})"
      if run_one_target "$target" "$tier"; then
        rc=0
      else
        rc=$?
      fi
      echo "::endgroup::"
      elapsed=$(( $(date +%s) - start_s ))
      if [ "$rc" -eq 0 ]; then
        line="[ok]   miri-${model}-${target} (${tier}, ${elapsed}s)"
      else
        line="[FAIL] miri-${model}-${target} (${tier}, ${elapsed}s, exit ${rc})"
        failed+=("${target}:${tier}")
      fi
      echo "$line"
      summary+=("$line")
    done
    ;;
  tiers)
    setup_nightly || exit 1
    python3 ci/miri_run.py --selftest || exit 1
    cargo miri setup --target x86_64-unknown-linux-gnu || exit 1
    failed=()
    summary=()
    for spec in "$@"; do
      start_s="$(date +%s)"
      echo "::group::miri tier ${model} ${spec}"
      if run_one_tier "$spec"; then
        rc=0
      else
        rc=$?
      fi
      echo "::endgroup::"
      elapsed=$(( $(date +%s) - start_s ))
      if [ "$rc" -eq 0 ]; then
        line="[ok]   miri-${model}-${spec} (${elapsed}s)"
      else
        line="[FAIL] miri-${model}-${spec} (${elapsed}s, exit ${rc})"
        failed+=("$spec")
      fi
      echo "$line"
      summary+=("$line")
    done
    ;;
  *)
    usage
    ;;
esac

echo ""
echo "=== miri summary (${mode}/${model}) ==="
for line in "${summary[@]}"; do
  echo "  $line"
done

if [ "${#failed[@]}" -gt 0 ]; then
  echo "::error::miri (${mode}/${model}) failed for ${#failed[@]} leg(s): ${failed[*]}"
  exit 1
fi
