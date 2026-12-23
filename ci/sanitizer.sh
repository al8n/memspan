#!/bin/bash
# LeakSanitizer and ThreadSanitizer, at the runner's best tier: what they look
# for does not depend on the kernels. ASan and MSan run at each tier, in jobs of
# their own.
set -ex

TARGET="x86_64-unknown-linux-gnu"

# Run leak sanitizer
RUSTFLAGS="-Z sanitizer=leak" \
cargo test --tests --target "$TARGET" --all-features

# Run thread sanitizer (requires -Zbuild-std for instrumented std)
RUSTFLAGS="-Z sanitizer=thread" \
cargo -Zbuild-std test --tests --target "$TARGET" --all-features
