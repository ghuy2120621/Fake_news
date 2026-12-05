from pathlib import Path
from zipfile import ZipFile

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier

from prepare import light, strong, without_source
from train import evaluate

out = Path("outputs")
labels = {"true": 0, "false": 1, "pants-fire": 1}

if __name__ == "__main__":
    with ZipFile("data/liar_dataset.zip") as archive:
        with archive.open("test.tsv") as file:
            data = pd.read_csv(file, sep="\t", header=None, quoting=3, usecols=[0, 1, 2],
                               names=["article_id", "verdict", "statement"])
    data = data.loc[data["verdict"].isin(labels)].copy()
    data["label"] = data["verdict"].map(labels)
    data["text_strong"] = data["statement"].fillna("").map(lambda s: strong(without_source(light(s))))
    data = data.loc[data["text_strong"].ne("")].copy()

    # Exclude normalized exact overlaps with Kaggle train before evaluating transfer.
    train = pd.read_csv(out / "train_strong.csv")
    overlap = data["text_strong"].isin(train["text_strong"])
    print(f"Excluded exact training overlaps: {overlap.sum()}")
    data = data.loc[~overlap]
    assert data["article_id"].is_unique and set(data["label"]) == {0, 1}

    results = out / "liar"
    results.mkdir(exist_ok=True)
    data["verdict"].value_counts().to_csv(results / "label_counts.csv")
    x = data["text_strong"]
    # Class 1 dominates this benchmark under the chosen binary mapping.
    baseline = DummyClassifier(strategy="constant", constant=1).fit(x, data["label"])
    rows = []
    for name, model in (("always_fake", baseline), ("lr", joblib.load(out / "lr.joblib")),
                        ("rf", joblib.load(out / "rf.joblib"))):
        row = evaluate(results, name, "liar", data, "text_strong",
                       model.predict(x), model.predict_proba(x)[:, 1], None)
        rows.append(row)
        print(row)
    pd.DataFrame(rows).to_csv(results / "comparison.csv", index=False)
