# Contributing to `psychbench`

## Synthetic-Data & Provenance Rule
- Every chart is **written from scratch**. No chart may be adapted from, combined from, or modeled on any real patient.
- Zero PHI, zero real-world facility names, and zero private clinical exports.
- All pull requests must pass `PYTHONPATH=. pytest -v` and `python3 -m psychbench demo --check-gate`.
