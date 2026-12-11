#!/usr/bin/env bash
# Builds a throwaway program outside the workspace that depends on crates/hold
# by path, and runs it: smoke.sh [main.rs] (default: smoke.rs beside this).
set -euo pipefail
skill=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$skill/../../.." && pwd)
main=${1:-$skill/smoke.rs}
dir=$root/target/run-skill
mkdir -p "$dir/src"
cp "$main" "$dir/src/main.rs"
cat > "$dir/Cargo.toml" <<'EOF'
[package]
name = "hold-smoke"
version = "0.0.0"
edition = "2024"
publish = false

[dependencies]
hold = { path = "../../crates/hold" }

[workspace]
EOF
cargo run --release --quiet --manifest-path "$dir/Cargo.toml"
