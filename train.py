import argparse
import re
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.sparse import save_npz
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             f1_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from prepare import SEED, strong


def evaluate(out, name, split, data, text_column, pred, proba, seconds):
    y = data["label"]
    report = classification_report(y, pred, labels=[0, 1], target_names=["Real", "Fake"],
                                   zero_division=0, output_dict=True)
    pd.DataFrame(report).T.to_csv(out / f"{name}_{split}_classes.csv", index_label="class")
    matrix = ConfusionMatrixDisplay.from_predictions(y, pred, labels=[0, 1],
                                                     display_labels=["Real", "Fake"])
    matrix.figure_.savefig(out / f"{name}_{split}_confusion.png", dpi=140, bbox_inches="tight")
    plt.close(matrix.figure_)
    predictions = data[["article_id", "label", text_column]].copy()
    predictions["predicted"] = pred
    predictions["probability_fake"] = proba
    errors = predictions.loc[predictions["label"].ne(predictions["predicted"])].copy()
    errors["words"] = errors[text_column].str.split().str.len()
    errors.sort_values("words").to_csv(out / f"{name}_{split}_errors.csv", index=False)
    macro = report["macro avg"]
    row = {"model": name, "split": split, "accuracy": accuracy_score(y, pred),
           "precision_macro": macro["precision"], "recall_macro": macro["recall"],
           "f1_macro": macro["f1-score"], "f1_fake": report["Fake"]["f1-score"],
           "roc_auc": roc_auc_score(y, proba), "training_seconds": seconds}
    pd.DataFrame([row]).to_csv(out / f"{name}_{split}_metrics.csv", index=False)
    return row


def audit_captions(out, model):
    patterns = (r"\bfeatured images?\b", r"\bgetty(?: images?)?\b", r"\bscreen captures?\b")
    captions = re.compile("|".join(patterns), re.I)
    train, validation = (pd.read_csv(out / f"{split}_light.csv") for split in ("train", "validation"))
    counts = {
        pattern: train["text_light"].str.contains(pattern, case=False).groupby(train["label"]).mean()
        for pattern in patterns
    }
    pd.DataFrame(counts).T.rename(columns={0: "Real", 1: "Fake"}).to_csv(
        out / "caption_rates.csv", index_label="pattern")
    masked_train = train["text_light"].map(lambda value: strong(captions.sub(" ", value)))
    masked_validation = validation["text_light"].map(lambda value: strong(captions.sub(" ", value)))
    refit = clone(model).fit(masked_train, train["label"])
    scores = {}
    for name, estimator, text in (
        ("captions_kept", model, validation["text_light"].map(strong)),
        ("captions_masked_in_validation", model, masked_validation),
        ("captions_masked_in_train_and_validation", refit, masked_validation),
    ):
        scores[name] = f1_score(validation["label"], estimator.predict(text), average="macro")
    pd.Series(scores).to_csv(out / "caption_ablation.csv", header=["validation_f1_macro"])


def main(out, jobs):
    splits = {name: pd.read_csv(out / f"{name}_strong.csv") for name in ("train", "validation")}
    train, validation = splits.values()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    lr = LogisticRegression(solver="liblinear", class_weight="balanced", max_iter=1000, random_state=SEED)
    # CV chooses the settings. Validation is used for diagnostics.
    feature_grid = {"tfidf__max_features": [5000, 10000], "tfidf__ngram_range": [(1, 1), (1, 2)]}
    models = {}
    times = {}
    for name, model, parameters in [
        ("lr", lr, {**feature_grid, "model__C": [.5, 2, 8], "model__penalty": ["l1", "l2"]}),
        ("rf", RandomForestClassifier(class_weight="balanced", random_state=SEED, max_features="sqrt"),
         {"model__n_estimators": [100, 200], "model__max_depth": [None, 40],
          "model__min_samples_leaf": [1, 3]}),
    ]:
        vectorizer = TfidfVectorizer(min_df=3)
        if name == "rf":
            vectorizer = clone(models["lr"].named_steps["tfidf"])
        pipeline = Pipeline([("tfidf", vectorizer), ("model", model)])
        search = GridSearchCV(pipeline, parameters, cv=cv, scoring="f1_macro",
                              n_jobs=jobs, error_score="raise")
        start = perf_counter()
        search.fit(train["text_strong"], train["label"])
        times[name] = perf_counter() - start
        best = models[name] = search.best_estimator_
        pd.DataFrame(search.cv_results_).to_csv(out / f"{name}_grid.csv", index=False)
        joblib.dump(best, out / f"{name}.joblib")
        fitted = best.named_steps["model"]
        weights = fitted.coef_[0] if name == "lr" else fitted.feature_importances_
        pd.Series(weights, index=best.named_steps["tfidf"].get_feature_names_out()).sort_values(
            ascending=False).to_csv(out / f"{name}_terms.csv", header=["weight"], index_label="term")
        x = validation["text_strong"]
        print(name, search.best_params_, evaluate(out, name, "validation", validation, "text_strong",
                                                  best.predict(x), best.predict_proba(x)[:, 1], times[name]),
              flush=True)

    baseline = clone(models["lr"])
    with_source = train.merge(pd.read_csv(out / "train_source_audit.csv"), on="article_id",
                              validate="one_to_one")
    baseline.fit(with_source["light_with_source"].map(strong), with_source["label"])
    marked = validation["light_with_source"].map(strong)
    pd.Series({
        "trained_and_validated_with_source": f1_score(validation["label"], baseline.predict(marked), average="macro"),
        "trained_with_source_validated_without": f1_score(validation["label"], baseline.predict(validation["text_strong"]), average="macro"),
        "trained_and_validated_without_source": f1_score(validation["label"], models["lr"].predict(validation["text_strong"]), average="macro"),
    }).to_csv(out / "reuters_ablation.csv", header=["validation_f1_macro"])
    audit_captions(out, models["lr"])

    splits["test"] = pd.read_csv(out / "test_strong.csv")
    for name, best in models.items():
        vectorizer = best.named_steps["tfidf"]
        joblib.dump(vectorizer, out / f"{name}_tfidf.joblib")
        for split, frame in splits.items():
            save_npz(out / f"{name}_{split}_tfidf.npz", vectorizer.transform(frame["text_strong"]))
        test = splits["test"]
        x = test["text_strong"]
        print(evaluate(out, name, "test", test, "text_strong",
                       best.predict(x), best.predict_proba(x)[:, 1], times[name]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    main(args.out, args.jobs)
