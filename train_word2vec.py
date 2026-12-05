import argparse
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from prepare import SEED
from train import evaluate


def document_vectors(documents, vectors):
    matrix = np.zeros((len(documents), vectors.vector_size), dtype=np.float32)
    covered = np.zeros(len(documents), dtype=bool)
    for row, tokens in enumerate(documents):
        indices = [vectors.key_to_index[token] for token in tokens if token in vectors.key_to_index]
        if indices:
            matrix[row] = vectors.vectors[indices].mean(axis=0)
            covered[row] = True
    return matrix, covered


def main(out):
    train = pd.read_csv(out / "train_strong.csv")
    sentences = train["text_strong"].str.split().tolist()
    start = perf_counter()
    embedding = Word2Vec(sentences, vector_size=100, window=5, min_count=3,
                         sg=1, epochs=10, workers=1, seed=SEED)
    x_train, train_covered = document_vectors(sentences, embedding.wv)
    validation = pd.read_csv(out / "validation_strong.csv")
    x_val, val_covered = document_vectors(validation["text_strong"].str.split().tolist(), embedding.wv)
    candidates = [
        LogisticRegression(C=c, class_weight="balanced", max_iter=1000, random_state=SEED)
        .fit(x_train, train["label"])
        for c in (.1, 1, 10)
    ]
    scores = [f1_score(validation["label"], candidate.predict(x_val), average="macro")
              for candidate in candidates]
    best = candidates[int(np.argmax(scores))]
    seconds = perf_counter() - start
    pd.DataFrame({"C": [candidate.C for candidate in candidates], "validation_f1_macro": scores}
                 ).to_csv(out / "word2vec_grid.csv", index=False)
    embedding.wv.save(str(out / "word2vec.kv"))
    joblib.dump(best, out / "word2vec_lr.joblib")

    test = pd.read_csv(out / "test_strong.csv")
    x_test, test_covered = document_vectors(test["text_strong"].str.split().tolist(), embedding.wv)
    assert x_test.shape == (len(test), 100) and np.isfinite(x_test).all()
    np.savez_compressed(out / "word2vec_matrices.npz", train=x_train, validation=x_val, test=x_test)
    pd.Series({"train": train_covered.mean(), "validation": val_covered.mean(),
               "test": test_covered.mean()}).to_csv(out / "word2vec_coverage.csv", header=["coverage"])
    for split, frame, matrix in (("validation", validation, x_val), ("test", test, x_test)):
        print(evaluate(out, "word2vec_lr", split, frame, "text_strong", best.predict(matrix),
                       best.predict_proba(matrix)[:, 1], seconds))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    main(parser.parse_args().out)
