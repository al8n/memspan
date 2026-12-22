#!/usr/bin/env bash
# The x86_64 dispatch tiers a Linux runner's CPU can hold, read off the flags
# line of /proc/cpuinfo, and the corresponding rustc feature sets for miri and
# static checks.
#
# Usage: ci/cpu_tier.sh flags <tier>      /proc/cpuinfo flags <tier> needs
#        ci/cpu_tier.sh missing <tier>    /proc/cpuinfo flags <tier> needs that
#                                         this CPU does not report; exits 1 if
#                                         any, 0 with no output if none
#        ci/cpu_tier.sh best              highest tier whose every flag this
#                                         CPU reports
#        ci/cpu_tier.sh rust <tier>       comma-joined rustc target-feature names
#        ci/cpu_tier.sh rustflags <tier>  -C target-feature=+a,+b,... (empty for
#                                         scalar)
#
# <tier> is scalar, sse2, avx2 or avx512, as `ci/tier_probe.sh` and
# `MEMSPAN_EXPECT_TIER` spell them. Any other name, or a /proc/cpuinfo without
# a flags line, exits 2. `MEMSPAN_CPUINFO` names another file to read in place
# of /proc/cpuinfo, to try this script off Linux.
#
# The table below is the single source in CI for both spellings of every
# feature in each x86_64 tier set (see `src/tier.rs`):
# - `avx2` = x86-64-v3 (18 features);
# - `avx512` = the Ice Lake set (34 features: x86-64-v3 plus every Ice Lake
#   feature with a 512-bit vector form, closed under rustc's implications).
# `ci/check_tier_sets.py` holds this table against `src/tier.rs`, rustc's own
# feature closures and CPU sets, and every kernel's `#[target_feature]` literal.
set -euo pipefail

cpuinfo="${MEMSPAN_CPUINFO:-/proc/cpuinfo}"

usage() {
  echo "usage: $0 flags <tier> | missing <tier> | best | rust <tier> | rustflags <tier>" >&2
  exit 2
}

# One two-column table: `<rustc-name> <cpuinfo-name>`, partitioned by the tier
# that introduces each feature so no feature appears twice.
#
# Linux `/proc/cpuinfo` spellings come from `arch/x86/include/asm/cpufeatures.h`:
# `cmpxchg16b` -> `cx16`, `lzcnt` -> `abm`, `sse3` -> `pni`, `sse4.1` ->
# `sse4_1`, `sse4.2` -> `sse4_2`, `avx512bitalg` -> `avx512_bitalg`,
# `avx512vbmi2` -> `avx512_vbmi2`, `avx512vnni` -> `avx512_vnni`,
# `avx512vpopcntdq` -> `avx512_vpopcntdq`.
rows_sse2() {
  cat <<'EOF'
sse2 sse2
EOF
}

rows_v3_extra() {
  cat <<'EOF'
avx avx
avx2 avx2
bmi1 bmi1
bmi2 bmi2
cmpxchg16b cx16
f16c f16c
fma fma
fxsr fxsr
lzcnt abm
movbe movbe
popcnt popcnt
sse sse
sse3 pni
sse4.1 sse4_1
sse4.2 sse4_2
ssse3 ssse3
xsave xsave
EOF
}

rows_ice_lake_extra() {
  cat <<'EOF'
aes aes
avx512bitalg avx512_bitalg
avx512bw avx512bw
avx512cd avx512cd
avx512dq avx512dq
avx512f avx512f
avx512ifma avx512ifma
avx512vbmi avx512vbmi
avx512vbmi2 avx512_vbmi2
avx512vl avx512vl
avx512vnni avx512_vnni
avx512vpopcntdq avx512_vpopcntdq
gfni gfni
pclmulqdq pclmulqdq
vaes vaes
vpclmulqdq vpclmulqdq
EOF
}

# Emits the two-column `<rustc-name> <cpuinfo-name>` rows for `<tier>`, sorted
# by rustc name so `rust` and `rustflags` output is deterministic.
table_of() {
  case "$1" in
    scalar) ;;
    sse2)
      rows_sse2
      ;;
    avx2)
      {
        rows_sse2
        rows_v3_extra
      } | LC_ALL=C sort
      ;;
    avx512)
      {
        rows_sse2
        rows_v3_extra
        rows_ice_lake_extra
      } | LC_ALL=C sort
      ;;
    *)
      echo "unknown tier \`$1\`: expected scalar, sse2, avx2 or avx512" >&2
      exit 2
      ;;
  esac
}

# Space-separated /proc/cpuinfo flag names for `<tier>` on one line.
flags_of() {
  local rows
  rows="$(table_of "$1")"
  if [ -z "$rows" ]; then
    echo ""
  else
    printf '%s\n' "$rows" | awk '{printf "%s%s", (NR > 1 ? " " : ""), $2} END {print ""}'
  fi
}

# Comma-joined rustc target-feature names for `<tier>` on one line.
rust_of() {
  local rows
  rows="$(table_of "$1")"
  if [ -z "$rows" ]; then
    echo ""
  else
    printf '%s\n' "$rows" | awk '{printf "%s%s", (NR > 1 ? "," : ""), $1} END {print ""}'
  fi
}

# `-C target-feature=+a,+b,...` for `<tier>` (empty line for `scalar`).
rustflags_of() {
  local rows
  rows="$(table_of "$1")"
  if [ -z "$rows" ]; then
    echo ""
  else
    printf '%s\n' "$rows" | awk 'BEGIN {printf "-C target-feature="} {printf "%s+%s", (NR > 1 ? "," : ""), $1} END {print ""}'
  fi
}

# The flags line, padded with a space at each end so a flag matches only whole.
read_flags() {
  local line
  if ! line="$(grep -m1 '^flags' "$cpuinfo")"; then
    echo "$cpuinfo has no flags line, so no tier can be read off this CPU" >&2
    exit 2
  fi
  HAVE=" ${line#*:} "
}

# Sets MISSING to the flags tier $1 needs that HAVE lacks.
missing_of() {
  local flag wanted
  wanted="$(flags_of "$1")"
  MISSING=""
  for flag in $wanted; do
    case "$HAVE" in
      *" $flag "*) ;;
      *) MISSING="${MISSING:+$MISSING }$flag" ;;
    esac
  done
}

case "${1:-}" in
  flags)
    [ "$#" -eq 2 ] || usage
    flags_of "$2"
    ;;
  rust)
    [ "$#" -eq 2 ] || usage
    rust_of "$2"
    ;;
  rustflags)
    [ "$#" -eq 2 ] || usage
    rustflags_of "$2"
    ;;
  missing)
    [ "$#" -eq 2 ] || usage
    table_of "$2" >/dev/null
    read_flags
    missing_of "$2"
    if [ -n "$MISSING" ]; then
      echo "$MISSING"
      exit 1
    fi
    ;;
  best)
    [ "$#" -eq 1 ] || usage
    read_flags
    for tier in avx512 avx2 sse2; do
      missing_of "$tier"
      if [ -z "$MISSING" ]; then
        echo "$tier"
        exit 0
      fi
    done
    echo scalar
    ;;
  *)
    usage
    ;;
esac
