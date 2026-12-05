import argparse
import html
import re
import unicodedata
from functools import cache
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from nltk.stem import SnowballStemmer
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split

SEED = 42
LABELS = {0: "Real", 1: "Fake"}
REUTERS = re.compile(r"\breuters\b", re.I)
DATELINE = re.compile(r"(?:\b[A-Z][A-Z .,'/–-]{1,45}\s+)?\(\s*(?i:Reuters)\s*\)\s*[-–—:]?\s*")
stem = cache(SnowballStemmer("english").stem)
STOP = ENGLISH_STOP_WORDS - {"no", "not", "nor", "never"}


def light(text):
    text = html.unescape(unicodedata.normalize("NFKC", text))
    text = re.sub(r"<[^>]+>|https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+\.\w+", " ", text)
    return " ".join(text.split())


def without_source(text):
    return " ".join(REUTERS.sub(" ", DATELINE.sub(" ", text)).split())


def strong(text):
    words = re.findall(r"[a-z]+", text.lower())
    return " ".join(stem(word) for word in words if word not in STOP and len(word) > 1)


def load_data(path):
    path = Path(path)
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            with archive.open("fake_and_real_news.csv") as csv:
                data = pd.read_csv(csv)
    else:
        data = pd.read_csv(path)
    if not {"Text", "label"} <= set(data):
        raise ValueError("Expected Kaggle columns Text and label.")
    if not set(data["label"].dropna().str.strip().str.lower()) <= {"real", "fake"}:
        raise ValueError("Expected class names Real and Fake.")
    return data


def survey(data, out):
    schema = pd.DataFrame({"dtype": data.dtypes.astype(str), "missing": data.isna().sum()})
    schema.to_csv(out / "schema.csv", index_label="column")
    summary = pd.Series({"rows": len(data), "columns": len(data.columns),
                         "exact_duplicate_rows": data.duplicated().sum()})
    summary.to_csv(out / "raw_summary.csv", header=["value"])
    raw = data["Text"].fillna("").map(light)
    overview = data.assign(words=raw.str.split().str.len(), reuters=raw.str.contains(REUTERS))
    by_class = overview.groupby("label", dropna=False).agg(
        samples=("words", "size"), average_words=("words", "mean"),
        reuters_count=("reuters", "sum"), reuters_rate=("reuters", "mean"),
    )
    by_class.to_csv(out / "eda_by_class.csv")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    by_class["samples"].plot.bar(ax=axes[0], title="Articles per class", rot=0)
    by_class["average_words"].plot.bar(ax=axes[1], title="Average word count", rot=0)
    fig.tight_layout()
    fig.savefig(out / "distribution.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for label, ax in zip(LABELS.values(), axes):
        vectorizer = CountVectorizer(stop_words=sorted(STOP))
        matrix = vectorizer.fit_transform(raw[data["label"].str.strip().str.lower() == label.lower()])
        frequencies = pd.Series(matrix.sum(axis=0).A1, index=vectorizer.get_feature_names_out())
        frequencies.nlargest(12).sort_values().plot.barh(ax=ax, title=label)
    fig.tight_layout()
    fig.savefig(out / "top_words.png", dpi=150)
    plt.close(fig)
    return schema, summary, by_class


def prepare(data, out):
    raw_count = len(data)
    data = data.dropna(subset=["Text", "label"]).copy()
    data["label"] = data["label"].str.strip().str.lower().map({"real": 0, "fake": 1})
    data["light_with_source"] = data["Text"].map(light)
    data["text_light"] = data["light_with_source"].map(without_source)
    data["text_strong"] = data["text_light"].map(strong)
    data = data[data["text_strong"].ne("")].copy()
    valid = len(data)
    conflict = data.groupby("text_strong")["label"].transform("nunique").gt(1)
    data = data.loc[~conflict].drop_duplicates("text_strong").copy()
    train, hold = train_test_split(data, test_size=.30, stratify=data["label"], random_state=SEED)
    validation, test = train_test_split(hold, test_size=.50, stratify=hold["label"], random_state=SEED)
    assert sum(map(len, (train, validation, test))) == len(data)
    assert pd.concat([train, validation, test])["text_strong"].is_unique
    counts = {}
    for name, split in zip(("train", "validation", "test"), (train, validation, test)):
        counts[name] = split["label"].map(LABELS).value_counts()
        for variant in ("strong", "light"):
            fields = [f"text_{variant}", "label"]
            if name == "validation" and variant == "strong":
                fields.append("light_with_source")
            split[fields].to_csv(out / f"{name}_{variant}.csv", index_label="article_id")
    train[["light_with_source"]].to_csv(out / "train_source_audit.csv", index_label="article_id")
    pd.DataFrame(counts).T.to_csv(out / "split_counts.csv", index_label="split")
    pd.Series({"raw": raw_count, "missing_or_empty": raw_count - valid,
               "usable_before_dedup": valid, "conflicting_rows": int(conflict.sum()),
               "same_label_duplicates": valid - int(conflict.sum()) - len(data),
               "retained": len(data)}).to_csv(out / "cleaning.csv", header=["value"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/kaggle.zip"))
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dataset = load_data(args.data)
    for result in survey(dataset, args.out):
        print(result)
    prepare(dataset, args.out)
