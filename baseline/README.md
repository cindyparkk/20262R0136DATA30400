# DATA304 final project

Rank catalog products for review groups. The program builds the catalog indexes, trains the listwise neural ranker, evaluates four methods on the same labeled holdout, and exports predictions.

## Reproduce the experiment

Use Python 3.11 with the provided project archive. On macOS and Linux, run the following from the repository root.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py /path/to/project_release.zip --student-id YOUR_STUDENT_ID --output results
```

The data argument also accepts the extracted directory with the three JSON files. The run uses CPU and fixes the Python, NumPy and PyTorch seeds to 42. It creates the indexes and trains from scratch using the provided files. No checkpoint downloads are required. The official data archive is available on the course LMS.

The default experiment reproduces the selected method. A fixed shuffled split contains 2,000 validation queries and 10,000 training queries. The first 5,000 training queries fit the dense projections, and the other 5,000 fit the listwise ranker. The remaining labeled queries are unused. Every query is evaluated against the same complete 50,000-product catalog.

For the ablation, add `--no-dense-finetuning` and use a separate output directory. The ablation fits the ranker on all 10,000 training queries and uses the same holdout. Run with `--validation-only` to skip test predictions.

## Outputs

- `results/validation.json` records Recall@10, shortlist coverage and labeled case-study examples.
- `results/{bm25,dense,hybrid,ltr}/YOUR_STUDENT_ID_final.csv` contains each method's ordered predictions.
- `results/YOUR_STUDENT_ID_final.csv` reproduces the method with the highest held-out Recall@10. Each row follows the provided dummy baseline format.
