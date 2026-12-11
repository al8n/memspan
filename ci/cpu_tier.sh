#!/usr/bin/env bash
# The x86_64 dispatch tiers a Linux runner's CPU can hold, read off the flags
# line of /proc/cpuinfo, for the jobs that pick or require a tier before they
# build anything.
#
# Usage: ci/cpu_tier.sh flags <tier>    the flags <tier> needs, on one line
#        ci/cpu_tier.sh missing <tier>  the flags <tier> needs that this CPU
#                                       does not report; exits 1 if there are
#                                       any, and 0 with no output if none
#        ci/cpu_tier.sh best            the highest tier whose every flag this
#                                       CPU reports
#
# <tier> is scalar, sse2, avx2 or avx512, as `ci/tier_probe.sh` and
# `MEMSPAN_EXPECT_TIER` spell them. Any other name, or a /proc/cpuinfo without
# a flags line, exits 2. `MEMSPAN_CPUINFO` names another file to read in place
# of /proc/cpuinfo, to try this script off Linux.
#
# The flags are `Tier::detect`'s predicates in `src/tier.rs`, spelt as
# /proc/cpuinfo spells them, and a tier needs every flag of the tiers below it
# as well as its own. The AVX-512 tier needs the Ice Lake set: AVX2,
# AVX-512F, AVX-512BW and AVX-512VBMI2. A CPU with AVX-512BW but without
# VBMI2 (Skylake-SP, Cascade Lake) holds the AVX2 tier, so a job that read
# `avx512bw` alone would expect AVX-512 from a build that runs AVX2.
set -euo pipefail

cpuinfo="${MEMSPAN_CPUINFO:-/proc/cpuinfo}"

usage() {
  echo "usage: $0 flags <tier> | missing <tier> | best" >&2
  exit 2
}

flags_of() {
  case "$1" in
    scalar) echo "" ;;
    sse2) echo "sse2" ;;
    avx2) echo "sse2 avx2" ;;
    avx512) echo "sse2 avx2 avx512f avx512bw avx512_vbmi2" ;;
    *)
      echo "unknown tier \`$1\`: expected scalar, sse2, avx2 or avx512" >&2
      exit 2
      ;;
  esac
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
  missing)
    [ "$#" -eq 2 ] || usage
    flags_of "$2" >/dev/null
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
