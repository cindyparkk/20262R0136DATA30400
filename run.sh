#!/usr/bin/env bash
# Run inside the unpacked source tree. User chooses visible CUDA devices.
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/environment.sh"
case "${1:-}" in
  all)
    sha256sum --check MODEL_SHA256SUMS
    for step in fetch prepare index candidates groups; do
      bash run.sh "$step"
    done
    groups=$(python -c 'import json; print(*sorted({r["group"] for r in json.load(open("inference/layout.json"))["batches"]}))')
    for group in $groups; do
      bash run.sh worker "$group" 0 1
    done
    bash run.sh mixed-finish
    ;;
  fetch)
    # Only these two scripts need the network. They fetch fixed public files by hash.
    python -B fetch_model.py
    (cd frozen_compare && python -B fetch.py)
    ;;
  prepare)
    test ! -d finetune_v1/cache
    python -B rebuild.py check
    g++ -O3 -fPIC -shared -fopenmp -o rerank_v1/paired.so rerank_v1/paired.cpp
    python -Bu rebuild.py cache
    ;;
  index)
    python -B rebuild.py check
    python -Bu rebuild.py vectors
    ;;
  candidates|worker|groups)
    python -Bu inference/distributed.py "$@"
    ;;
  mixed-finish)
    python -B rebuild.py check
    python -Bu inference/finish.py --mixed
    python -B verify_submission.py data inference/2025320572_final.csv
    ;;
  score)
    python -B rebuild.py check
    python -Bu inference/score3.py "$2"
    ;;
  finish)
    python -B rebuild.py check
    python -Bu inference/finish.py
    python -B verify_submission.py data inference/2025320572_final.csv
    ;;
  *) echo 'Use all, fetch, prepare, index, candidates, groups, worker GROUP I W, mixed-finish, score 0, score 1, or finish' >&2; exit 2;;
esac
