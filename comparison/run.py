"""Train, evaluate, and export the DATA304 product retrievers."""
import argparse
import csv
import json
import os
import random
import re
from pathlib import Path
from zipfile import ZipFile

for thread_variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(thread_variable, "4")

import numpy as np
import torch
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize
from torch import nn

SEED = 42
TOP_K = 10
STOP_WORDS = ENGLISH_STOP_WORDS - {"one", "two", "three", "four", "five", "top", "bottom"}
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
METHODS = ("bm25", "dense", "hybrid", "ltr")


def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)


def tokens(text):
    words = TOKEN_PATTERN.findall(text.lower())
    return [word for word in words if word not in STOP_WORDS]


def read_data(path, *, validation_only=False):
    files = ("catalog.json", "train_gold.json", "test_queries.json")
    if validation_only:
        files = files[:2]
    if path.is_dir():
        return [json.loads((path / name).read_text(encoding="utf-8")) for name in files]
    with ZipFile(path) as archive:
        members = {Path(member).name: member for member in archive.namelist()}
        return [json.loads(archive.read(members[name])) for name in files]


def catalog_text(item):
    return "\n".join(item[key] or "" for key in ("title", "store", "features", "description"))


def bm25_index(counts, idf, b=0.75):
    counts = counts.copy().tocsr().astype(np.float32)
    lengths = np.asarray(counts.sum(axis=1)).ravel()
    normalizer = 1.2 * (1 - b + b * lengths / max(1, lengths.mean()))
    counts.data = (
        counts.data * 2.2 * idf[counts.indices]
        / (counts.data + np.repeat(normalizer, np.diff(counts.indptr)))
    )
    return counts.T.tocsc()


def standardize(values):
    return (values - values.mean(axis=1, keepdims=True)) / (
        values.std(axis=1, keepdims=True) + 1e-5
    )


def take_top(scores, size):
    # Candidate IDs are deliberately sorted before the stable score sort.
    boundary = np.partition(scores, -size, axis=1)[:, -size]
    selected = np.empty((len(scores), size), dtype=np.int32)
    for index, row in enumerate(scores):
        higher = np.flatnonzero(row > boundary[index])
        equal = np.flatnonzero(row == boundary[index])[:size - len(higher)]
        selected[index] = np.concatenate((higher, equal))
    values = np.take_along_axis(scores, selected, axis=1)
    return np.take_along_axis(selected, np.argsort(-values, axis=1, kind="stable"), axis=1)


class Retriever:
    def __init__(self, catalog):
        self.vectorizer = CountVectorizer(
            tokenizer=tokens, token_pattern=None, lowercase=False, ngram_range=(1, 2),
            min_df=2, dtype=np.float32,
        )
        docs = [catalog_text(item) for item in catalog]
        counts = self.vectorizer.fit_transform(docs)
        self.idf = np.log1p((len(catalog) - counts.getnnz(axis=0) + .5)
                            / (counts.getnnz(axis=0) + .5)).astype(np.float32)
        self.full = bm25_index(counts, self.idf)
        titles = self.vectorizer.transform(item["title"] for item in catalog)
        stores = self.vectorizer.transform(item["store"] or "" for item in catalog)
        self.title = bm25_index(titles, self.idf, .4)
        self.store = bm25_index(stores, self.idf, .2)
        title_weights = titles.copy()
        title_weights.data = self.idf[title_weights.indices] ** 2
        self.title_coverage = normalize(title_weights, norm="l1").T.tocsc()
        self.characters = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_df=.4,
            sublinear_tf=True, dtype=np.float32,
        )
        self.character_titles = self.characters.fit_transform(
            item["title"] for item in catalog
        ).T.tocsc()
        self.svd = TruncatedSVD(n_components=192, n_iter=5, random_state=SEED)
        matrix = self.tfidf(counts)
        # Add a supervised-free title view to preserve the similarity of short titles.
        self.svd.fit(matrix)
        self.documents = normalize(self.svd.transform(matrix))
        self.titles = normalize(self.svd.transform(self.tfidf(titles)))
        self.documents = normalize(self.documents + .45 * self.titles)
        self.adapter = None

    def fit_dense_adapter(self, rows, positions):
        review_groups = ("\n".join(review["text"] or "" for review in row["reviews"])
                         for row in rows)
        counts = self.vectorizer.transform(review_groups)
        queries = torch.from_numpy(normalize(self.svd.transform(self.tfidf(counts))))
        products = torch.from_numpy(self.documents[[positions[row["item_id"]] for row in rows]])
        self.adapter = DenseAdapter(queries.shape[1])
        optimizer = torch.optim.AdamW(self.adapter.parameters(), lr=.001, weight_decay=.02)
        for epoch in range(12):
            total = 0.0
            for batch in torch.randperm(len(rows)).split(256):
                optimizer.zero_grad()
                scores = self.adapter.query(queries[batch]) @ self.adapter.product(products[batch]).T / .05
                target = torch.arange(len(batch))
                loss = (nn.functional.cross_entropy(scores, target)
                        + nn.functional.cross_entropy(scores.T, target)) / 2
                loss.backward()
                optimizer.step()
                total += loss.item() * len(batch)
            print(f"Dense adapter epoch {epoch + 1}: loss {total / len(rows):.4f}", flush=True)
        self.adapter.eval()
        with torch.inference_mode():
            self.adapted_documents = self.adapter.product(torch.from_numpy(self.documents)).numpy()

    def tfidf(self, counts):
        matrix = counts.copy()
        matrix.data = (1 + np.log(matrix.data)) * self.idf[matrix.indices]
        return normalize(matrix)

    def retrieve(self, rows, size):
        reviews = [review["text"] or "" for row in rows for review in row["reviews"]]
        counts = self.vectorizer.transform(reviews)
        n_docs = self.documents.shape[0]
        groups = sparse.csr_matrix(
            (np.ones(len(reviews), dtype=np.float32), (np.arange(len(reviews)) // 5, np.arange(len(reviews)))),
            shape=(len(rows), len(reviews)),
        )
        grouped = groups @ counts

        # BM25 uses each query term once. Ranker views can reward corroboration.
        unique = grouped.copy()
        unique.data.fill(1)
        baseline = (unique @ self.full).toarray()
        title = (unique @ self.title).toarray()
        store = (unique @ self.store).toarray()
        title_coverage = (unique @ self.title_coverage).toarray()
        character_queries = normalize(groups @ self.characters.transform(reviews))
        character_match = (character_queries @ self.character_titles).toarray()
        per_review = counts.copy()
        per_review.data.fill(1)
        short = np.sqrt(np.maximum(12, per_review.getnnz(axis=1))).astype(np.float32)
        review_full = (per_review @ self.full).toarray() / short[:, None]
        review_title = (per_review @ self.title).toarray() / short[:, None]
        review_full = review_full.reshape(len(rows), 5, n_docs)
        review_title = review_title.reshape(len(rows), 5, n_docs)
        lexical = (
            .32 * standardize(baseline) + .33 * standardize(title)
            + .18 * standardize(review_full.mean(axis=1))
            + .13 * standardize(review_title.max(axis=1))
            + .04 * standardize(store)
        )
        query_vectors = normalize(self.svd.transform(self.tfidf(grouped)))
        dense = query_vectors @ self.documents.T
        dense_title = query_vectors @ self.titles.T
        hybrid = .78 * lexical + .22 * standardize(dense)
        adapted = []
        if self.adapter is not None:
            with torch.inference_mode():
                adapted_queries = self.adapter.query(torch.from_numpy(query_vectors)).numpy()
            adapted = [adapted_queries @ self.adapted_documents.T]
            hybrid = .68 * lexical + .12 * standardize(dense) + .20 * standardize(adapted[0])
        title_evidence = .60 * standardize(title_coverage) + .40 * standardize(character_match)
        hybrid = .76 * hybrid + .24 * title_evidence
        pools = [take_top(score, size) for score in (
            hybrid, baseline, dense, title, lexical, *adapted, title_evidence, character_match,
        )]
        features = (baseline, title, store, lexical, dense, dense_title, hybrid,
                    review_full.max(axis=1), review_full.mean(axis=1),
                    review_title.max(axis=1), review_title.mean(axis=1), *adapted,
                    title_coverage, character_match, title_evidence)
        standardized = [standardize(feature) for feature in features]
        for row_index in range(len(rows)):
            candidate_ids = np.unique(np.concatenate([pool[row_index] for pool in pools]))
            raw = np.stack([feature[row_index, candidate_ids] for feature in features], axis=1)
            relative = np.stack([feature[row_index, candidate_ids] for feature in standardized], axis=1)
            yield candidate_ids, np.concatenate((raw, relative), axis=1), tuple(
                pool[row_index, :TOP_K] for pool in (pools[1], pools[2], pools[0])
            )


def collect(retriever, rows, size):
    for start in range(0, len(rows), 32):
        yield from retriever.retrieve(rows[start:start + 32], size)
        if start // 32 % 25 == 0:
            print(f"Retrieved {min(start + 32, len(rows)):,}/{len(rows):,}", flush=True)


class DenseAdapter(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.query_projection = nn.Linear(width, width, bias=False)
        self.product_projection = nn.Linear(width, width, bias=False)
        nn.init.eye_(self.query_projection.weight)
        nn.init.eye_(self.product_projection.weight)

    def query(self, vectors):
        return nn.functional.normalize(self.query_projection(vectors))

    def product(self, vectors):
        return nn.functional.normalize(self.product_projection(vectors))


class Ranker(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.network = nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, 32),
                                     nn.GELU(), nn.Linear(32, 1))

    def forward(self, features):
        return self.network((features - self.center) / self.scale).squeeze(-1)


def fit_ranker(examples):
    usable = [(features, int(matches[0])) for ids, features, target in examples
              if len(matches := np.flatnonzero(ids == target))]
    if not usable:
        raise ValueError("No gold products in any training shortlist")
    width = usable[0][0].shape[1]
    observations = sum(len(features) for features, _ in usable)
    mean = sum(features.sum(axis=0, dtype=np.float64) for features, _ in usable) / observations
    variance = sum(((features - mean) ** 2).sum(axis=0) for features, _ in usable) / observations
    ranker = Ranker(width)
    ranker.center.copy_(torch.from_numpy(mean))
    ranker.scale.copy_(torch.from_numpy(np.sqrt(variance)).clamp_min(1e-5))
    optimizer = torch.optim.AdamW(ranker.parameters(), lr=.002, weight_decay=.01)
    for epoch in range(12):
        loss_sum = 0.0
        for indices in torch.randperm(len(usable)).split(64):
            batch = [usable[index] for index in indices.tolist()]
            depth = max(len(features) for features, _ in batch)
            values = torch.zeros((len(batch), depth, width))
            mask = torch.zeros((len(batch), depth), dtype=torch.bool)
            truth = torch.tensor([target for _, target in batch])
            for index, (features, _) in enumerate(batch):
                values[index, :len(features)] = torch.from_numpy(features)
                mask[index, :len(features)] = True
            optimizer.zero_grad()
            logits = ranker(values).masked_fill(~mask, -torch.inf)
            batch_ids = torch.arange(len(batch))
            positive = logits[batch_ids, truth]
            negatives = logits.scatter(1, truth[:, None], -torch.inf)
            tenth_negative = negatives.topk(TOP_K, dim=1).values[:, -1]
            top_ten_loss = nn.functional.softplus(tenth_negative - positive).mean()
            loss = nn.functional.cross_entropy(logits, truth) + .75 * top_ten_loss
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(batch)
        print(f"Epoch {epoch + 1}: listwise loss {loss_sum / len(usable):.4f}", flush=True)
    return ranker.eval()


@torch.inference_mode()
def rank_candidates(ranker, ids, features):
    scores = ranker(torch.from_numpy(features)).numpy()
    ordered = np.argsort(-scores, kind="stable")
    return ids[ordered[:TOP_K]]


def case(row, predictions, target, product_ids, catalog):
    return {
        "query_id": row["query_id"],
        "correct_product": product_ids[target],
        "correct_title": catalog[target]["title"],
        "review_excerpts": [(review["text"] or "")[:500] for review in row["reviews"]],
        "top_products": [{"item_id": product_ids[i], "title": catalog[i]["title"]} for i in predictions],
    }


def write_predictions(path, rows, predictions, product_ids):
    expected = ["query_id", *[f"item_id_{i}" for i in range(1, TOP_K + 1)]]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(expected)
        for row, ranked in zip(rows, predictions, strict=True):
            if len(ranked) != TOP_K or len(set(ranked)) != TOP_K:
                raise ValueError(f"Invalid predictions for {row['query_id']}")
            writer.writerow([row["query_id"], *[product_ids[i] for i in ranked]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--student-id", default="studentID")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--train-size", type=int, default=18000)
    parser.add_argument("--validation-size", type=int, default=2000)
    parser.add_argument("--shortlist-size", type=int, default=96)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--dense-finetuning", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.student_id):
        parser.error("student ID must contain only letters, numbers, underscores, or hyphens")
    seed_all()
    catalog, gold, *test_data = read_data(args.data, validation_only=args.validation_only)
    product_ids = [item["item_id"] for item in catalog]
    item_positions = {item: idx for idx, item in enumerate(product_ids)}
    train_order = np.random.default_rng(SEED).permutation(len(gold))
    validation = [gold[i] for i in train_order[:args.validation_size]]
    train = [gold[i] for i in train_order[args.validation_size:args.validation_size + args.train_size]]
    args.output.mkdir(parents=True, exist_ok=True)
    print("Indexing catalog", flush=True)
    retriever = Retriever(catalog)
    if args.dense_finetuning:
        # The ranker sees adapter scores on examples excluded from adapter fitting.
        adapter_size = min(5000, len(train) // 2)
        retriever.fit_dense_adapter(train[:adapter_size], item_positions)
        train = train[adapter_size:]
    examples = [(ids, features, item_positions[row["item_id"]])
                for row, (ids, features, _) in zip(train, collect(retriever, train, args.shortlist_size), strict=True)]
    ranker = fit_ranker(examples)
    del examples

    hits = {method: 0 for method in METHODS}
    shortlist_hits = 0
    cases = {}
    validation_rankings = []
    validation_pools = {}
    for row, (ids, features, predictions) in zip(
        validation, collect(retriever, validation, args.shortlist_size), strict=True
    ):
        target = item_positions[row["item_id"]]
        shortlist_hits += int(target in ids)
        ltr = rank_candidates(ranker, ids, features)
        validation_rankings.append(ltr)
        validation_pools[row["query_id"]] = [product_ids[i] for i in ids]
        for method, ranked in zip(METHODS, (*predictions, ltr), strict=True):
            hits[method] += int(target in ranked)
        label = "success" if target in ltr else "failure"
        if label not in cases:
            cases[label] = case(row, ltr, target, product_ids, catalog)
    metrics = {method: value / len(validation) for method, value in hits.items()}
    best = max(METHODS, key=metrics.__getitem__)
    total_misses = len(validation) - hits["ltr"]
    result = {"train_queries": len(train), "validation_queries": len(validation),
              "dense_finetuning": args.dense_finetuning,
              "validation_recall_at_10": metrics, "shortlist_recall": shortlist_hits / len(validation),
              "candidate_misses": len(validation) - shortlist_hits,
              "reranking_misses": shortlist_hits - hits["ltr"],
              "total_misses": total_misses, "misses_above_200": total_misses - 200,
              "best_validation_method": best, "ltr_cases": cases}
    (args.output / "validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "ltr_cases"}, indent=2), flush=True)
    if args.validation_only:
        (args.output / "holdout_ids.txt").write_text(
            "".join(row["query_id"] + "\n" for row in validation), encoding="utf-8",
        )
        (args.output / "candidates.json").write_text(json.dumps(validation_pools), encoding="utf-8")
        write_predictions(args.output / "top10.csv", validation, validation_rankings, product_ids)
        return

    test, = test_data
    results = {method: [] for method in METHODS}
    for ids, features, predictions in collect(retriever, test, args.shortlist_size):
        ltr = rank_candidates(ranker, ids, features)
        for method, ranked in zip(METHODS, (*predictions, ltr), strict=True):
            results[method].append(ranked)
    for method, predictions in results.items():
        folder = args.output / method
        folder.mkdir(exist_ok=True)
        write_predictions(folder / f"{args.student_id}_final.csv", test, predictions, product_ids)
    write_predictions(args.output / f"{args.student_id}_final.csv", test, results[best], product_ids)


if __name__ == "__main__":
    main()
