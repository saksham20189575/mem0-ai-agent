#!/usr/bin/env bash
# Phase 0 pre-class validation — run from repo root.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ -x "$ROOT/.venv/bin/python3" ]]; then
  PYTHON="$ROOT/.venv/bin/python3"
else
  PYTHON="python3"
fi

run_python() {
  # Force native arm64 on Apple Silicon (works even when the shell is Rosetta x86_64).
  if [[ "$(uname -s)" == "Darwin" ]] && [[ "$(sysctl -n hw.optional.arm64 2>/dev/null)" == "1" ]]; then
    arch -arm64 "$PYTHON" "$@"
  else
    "$PYTHON" "$@"
  fi
}

echo "==> Checking Python version"
run_python scripts/check_python.py

echo ""
echo "==> Checking .env"
if [[ ! -f .env ]]; then
  echo "✗ .env not found. Run: cp .env.example .env"
  echo "  Then set GROQ_API_KEY in .env"
  exit 1
fi
echo "✓ .env exists"

echo ""
echo "==> Groq smoke test"
run_python scripts/smoke_test_groq.py

echo ""
echo "==> mem0 smoke test"
run_python scripts/smoke_test_mem0.py

echo ""
echo "Phase 0 complete — environment ready for Phase 1."
