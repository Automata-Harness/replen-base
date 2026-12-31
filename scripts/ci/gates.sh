#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
export PYTHONWARNINGS=error
sh scripts/gates/shell_lint.sh
bash scripts/gates/format.sh
python3 scripts/gates/rust_deps.py
bash scripts/gates/features.sh
bash scripts/gates/package.sh
bash scripts/gates/embed.sh
command -v cargo >/dev/null || {
    echo "gates: cargo missing" >&2
    exit 2
}
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
RUSTDOCFLAGS="-Dwarnings" cargo doc --workspace --no-deps --all-features --locked
cargo test --workspace --locked
python3 scripts/ci/check_layers.py
command -v uv >/dev/null || {
    echo "gates: uv missing" >&2
    exit 2
}
uv sync --frozen
ruff_version="$(uv run --frozen ruff --version)"
if [ "$ruff_version" != "ruff 0.17.6" ]; then
    echo "gates: expected ruff 0.17.6, got $ruff_version" >&2
    exit 2
fi
ty_version="$(uv run --frozen ty --version)"
if [ "$ty_version" != "ty 0.0.110" ]; then
    echo "gates: expected ty 0.0.110, got $ty_version" >&2
    exit 2
fi
uv run --frozen ruff format --check .
uv run --frozen python scripts/gates/license_deps.py
uv run --frozen ruff check .
uv run --frozen ty check --error-on-warning .
uv run --frozen pytest python/tests
