#!/bin/bash
# The CPU tests of the update, then whatever follows.
uv run --frozen pytest -q tests/test_rma.py tests/test_rma_update.py || exit 1
"$@"
