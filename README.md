# Matching Five Reviews to a Product

DATA304, Fall 2026. The root pipeline runs frozen Final Fusion inference. It does not fit or select a new model. Use the four original course files and the matching trained checkpoints. The repository excludes course data and trained parameters.

## Comparison experiments

Use [comparison](comparison/README.md) to reproduce the BM25, dense, hybrid and learning-to-rank results in Table 2. Run `bash comparison/run.sh /absolute/path/to/project_release.zip` with the separate Python 3.11 environment described there. The earlier [baseline](baseline/README.md) uses a different training split and ranking loss. The instructions below apply to Final Fusion only.

## Reproduction status

The final run requires the 17 trained files listed in [MODEL_SHA256SUMS](MODEL_SHA256SUMS). Download [2025320572_code.zip (4.08 GB)](https://drive.google.com/file/d/1S6ylCwOKEvyd8pPafTvl-HlRrSkOdO9y/view?usp=sharing) from the [Google Drive project folder](https://drive.google.com/drive/folders/1l2LB9Xe9U7CJUp52Hwp56CiZrQEdxsr-?usp=drive_link). The archive contains all 17 trained files. Verify the archive before extraction with `shasum -a 256 2025320572_code.zip`. The expected SHA-256 is `b02db9f1cb7c8ab74b075c7d6d98c34dd184c912a1978bb9f889211b8a707ed0`. The course archive contains the input data only. The public model downloads cannot replace the trained files.

Once the inputs below are in place, use a fresh checkout on the reference hardware and run the following commands from the repository root. The script checks all trained files before downloading public models and runs the scoring groups sequentially.

~~~bash
python -m pip install -r requirements.txt
bash run.sh all
~~~

The individual commands below provide an alternative for running one stage at a time. Use a separate fresh checkout for each run.

## Inputs

Use a fresh directory on a Linux CUDA machine. The reference environment used Python 3.10.19, PyTorch 2.6.0, a C++ compiler with OpenMP, the zstd command and the packages in requirements.txt. Use the CUDA build of PyTorch. The CPU ranker ran on a host with 251 GiB of RAM. All paths below are relative to the repository root.

1. Extract project_release.zip from the course LMS. Put catalog.json, train_gold.json, test_queries.json and category_taxonomy.txt under data/. Leave all contents, ordering and filenames unchanged.
2. Extract the Drive ZIP into a separate directory. Locate the trained files by their relative paths in MODEL_SHA256SUMS. Copy only those files into the repository at the same paths, keeping the GitHub source files intact. From the repository root, run `sha256sum -c MODEL_SHA256SUMS` and confirm all 17 entries pass before inference. Keep all generated arrays local.
3. Run the public checkpoint download before processing data. The script requests only pinned files from the four model repositories listed below and checks their hashes. A machine with the corresponding public files already cached at the same paths can skip this command.

~~~bash
python -m pip install -r requirements.txt
bash run.sh fetch
bash run.sh prepare
~~~

The prepare step checks the 17 trained files, compiles the sparse feature kernel and rebuilds the splits and text indices. It creates fresh data directories. On a shared host, select only available, allocated GPUs before continuing.

## Replaying the submitted run

The primary recipe uses a single shared project directory for all workers. Run the index, candidates and mixed-finish commands with RTX 2080 Ti devices as in the reference run. The candidate step creates a single matrix of 200 product indices per query. Every score file contains a hash of its corresponding portion of that matrix. The hardware used to compute pair scores may differ from the hardware used to retrieve candidates.

~~~bash
bash run.sh index
bash run.sh candidates
bash run.sh groups
~~~

The file inference/layout.json records the original half-open query intervals, GPU families, number of devices per process and token budgets. It contains no query text or product IDs. Set STRICT_REPLAY=1 before the candidate step to require the original candidate hash and enforce the original group hardware at scoring time. The following loop replays every group sequentially on the devices the operator has made visible. To match the original device counts, run each group separately with its designated devices.

~~~bash
for group in $(python -c 'import json; print(*sorted({r["group"] for r in json.load(open("inference/layout.json"))["batches"]}))'); do
    bash run.sh worker "$group" 0 1
done
bash run.sh mixed-finish
~~~

For faster scoring, run a group on W disjoint sets of devices. Give each worker a different zero-based slot I and run `bash run.sh worker GROUP I W`. W cannot exceed the number of batches in the group. Each invocation uses its own CUDA_VISIBLE_DEVICES. The original workers used a shared queue and the replay uses their recorded assignments. Run mixed-finish after every worker finishes. The lab run precomputed score-independent columns while GPU workers ran. This recipe evaluates all columns together once scores are available. The final step runs the same tree and attention branches and restores the original query order.

A simpler single-hardware run is also available. In a separate fresh copy, after fetch, prepare and index, use `bash run.sh score 0`, `bash run.sh score 1` and `bash run.sh finish`. These commands use 20 larger batches and can change results slightly. Never mix cached results from different index builds.

The finish step checks alignment and writes inference/2025320572_final.csv. The validator checks the schema, exact official query order, catalog membership and uniqueness of all ten predicted products. No command uploads submissions.

~~~bash
python verify_submission.py data inference/2025320572_final.csv
~~~

## Model and evidence

- The 16,000 training queries and the 2,000 validation queries have disjoint target products. A further 2,000 labeled queries form an internal holdout. The model selection metric is validation Recall@10, 1,643/2,000. It is not a Kaggle score.
- inference/entry.py and neural.py construct six ranked lists. select_v4/rankers.py combines the lists, retaining 200 distinct products. The query encoder inputs use contrast_v3 and select_v4.
- inference/score3.py restores all learned tensors of three pair scorers from local safetensors shards. The relation model's fixed kernel and product IDF buffers are computed separately. The on-disk representation keeps the first two scores in float16 and the third in 8-bit codes with per-query endpoints.
- inference/assemble.py computes per-review evidence and category agreement. inference/rank_joint.py and official_features_v6.py construct the two final branches. Their per-query standardized scores receive equal weight.
- loop_v6 contains shared model and training definitions. Important files include rotation_fit.py, relation.py, complement_fit.py, taxonomy_fit.py, nested_tree.py, nested_tail.py, incidence.py, effective_neighbors.py and shape_rank.py. The entry point for frozen prediction is run.sh. The individual development routines are not a training command sequence.
- The inference distribution rebuilds the private caches. Its full tensor loader replaces the lab checkpoint reconstruction and it omits lab scheduling and validation-only dependencies. The validation summary is in validation.json. The reference inference used existing lab indices and retained model states. GPU kernels, hardware and batch partitioning can cause small numerical differences, including changes near the tenth-place cutoff. The clean-room distribution has not been run end to end in a second environment.

## Public model sources

- [NomicBERT-2048](https://huggingface.co/nomic-ai/nomic-bert-2048)
- [BERT-MLM](https://huggingface.co/AntonXue/BERT-MLM)
- [BERT-DLM](https://huggingface.co/AntonXue/BERT-DLM)
- [LTG-BERT-BNC](https://huggingface.co/ltg/ltg-bert-bnc)

The pinned public file revisions and checksums are in fetch_model.py, prepare.py and frozen_compare/manifest.json. Follow the original provider terms. The submitted pipeline processes all course text locally. No review, paraphrase or summary is sent to a hosted language model.
