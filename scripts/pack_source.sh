#!/usr/bin/env bash
set -euo pipefail

# Repackage pure-source causal-wam-ascendc-src.tar.gz into dist/ (excludes build/ and *.so).
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p dist

COPYFILE_DISABLE=1 tar -czf dist/causal-wam-ascendc-src.tar.gz \
    --exclude='.DS_Store' \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='build' \
    --exclude='*.so' \
    causal-wam-ascendc/

ls -lh dist/causal-wam-ascendc-src.tar.gz
