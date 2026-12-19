# Reproduce the CPU comparisons in Table 2

These runs use the original course release and train from scratch. They require neither the Final Fusion checkpoints nor a GPU. Use a separate environment because the root pipeline pins different dependencies.

## Run from the repository root

Use Python 3.11 and replace the example path with the absolute path to the course ZIP. An extracted directory containing catalog.json, train_gold.json and test_queries.json also works.

```bash
python3.11 -m venv comparison/.venv
source comparison/.venv/bin/activate
python -m pip install -r comparison/requirements.txt
bash comparison/run.sh /absolute/path/to/project_release.zip
```

For a validation-only run, append `--validation-only --output results/holdout`. The launcher changes to the comparison directory, so relative output paths start there. The script never uploads predictions.

## Check the results

The full run writes `comparison/results/validation.json` and a separate `2025320572_final.csv` in each method folder below. The extra CSV directly under results repeats the strongest local comparison. Keep it separate from the Final Fusion submission. Validation artifacts include review excerpts and must stay local.

| Method folder | Validation Recall@10 | Kaggle public Recall@10 | Submission ID |
| --- | ---: | ---: | ---: |
| bm25 | 0.3955 | 0.40698 | 60109478 |
| dense | 0.2540 | 0.28280 | 60109481 |
| hybrid | 0.4870 | — | — |
| ltr | 0.5865 | 0.59955 | 60109487 |

To check the three submitted CSVs against their recorded SHA-256 digests on macOS or Linux, run this from the repository root.

```bash
(cd comparison/results && shasum -a 256 -c ../SHA256SUMS)
```

A matching digest confirms identical bytes. Library builds and floating-point differences can change rankings across machines.

## Experimental setup

The launcher sets PYTHONHASHSEED to 42 before Python starts and fixes numerical library thread counts at four. The original run.py seeds Python, NumPy, PyTorch and CUDA with 42. The shuffled split and truncated SVD also use 42.

The first 2,000 shuffled queries form the validation set. Of the remaining 18,000, the first 5,000 train the dense adapter. The other 13,000 supply ranking examples when the target appears in the candidate union. Each retrieval list contributes up to 96 candidates before deduplication. The dense baseline uses the original 192-dimensional SVD representation. The hybrid and learned ranker also use fine-tuned projections and title features. The ranker weights the penalty against the tenth negative by 0.75 in addition to listwise cross-entropy.
