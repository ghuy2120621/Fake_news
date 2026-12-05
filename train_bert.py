import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

from prepare import LABELS, SEED
from train import evaluate

MODEL = "distilbert/distilbert-base-uncased"


class Articles(Dataset):
    def __init__(self, data, tokenizer, max_length):
        self.tokens = tokenizer(data["text_light"].tolist(), truncation=True, max_length=max_length)
        self.labels = data["label"].tolist()

    def __getitem__(self, index):
        return {**{key: values[index] for key, values in self.tokens.items()},
                "labels": self.labels[index]}

    def __len__(self):
        return len(self.labels)


def main(args):
    out = args.out
    train = pd.read_csv(out / "train_light.csv")
    validation = pd.read_csv(out / "validation_light.csv")
    if args.train_limit is not None and args.train_limit < len(train):
        train, _ = train_test_split(train, train_size=args.train_limit,
                                    stratify=train["label"], random_state=SEED)
    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2, id2label=LABELS, label2id={v: k for k, v in LABELS.items()})
    params = TrainingArguments(
        output_dir=str(out / "bert_checkpoints"), seed=SEED, learning_rate=2e-5,
        num_train_epochs=args.epochs, per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size, eval_strategy="epoch",
        save_strategy="epoch", logging_strategy="epoch", load_best_model_at_end=True,
        metric_for_best_model="f1_macro", greater_is_better=True, save_total_limit=2,
        save_only_model=True,
        fp16=torch.cuda.is_available(), report_to="none",
    )
    trainer = Trainer(
        model=model, args=params, train_dataset=Articles(train, tokenizer, args.max_length),
        eval_dataset=Articles(validation, tokenizer, args.max_length), processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=lambda batch: {
            "f1_macro": f1_score(batch.label_ids, batch.predictions.argmax(axis=1), average="macro")
        },
    )
    start = perf_counter()
    trainer.train()
    seconds = perf_counter() - start
    trainer.save_model(str(out / "distilbert"))
    tokenizer.save_pretrained(out / "distilbert")
    (out / "bert_parameters.json").write_text(params.to_json_string(), encoding="utf-8")
    pd.DataFrame([{"model": args.model, "max_length": args.max_length, "train_rows": len(train)}]).to_csv(
        out / "bert_tokenizer.csv", index=False)
    pd.DataFrame(trainer.state.log_history).to_csv(out / "bert_history.csv", index=False)
    test = pd.read_csv(out / "test_light.csv")
    prediction = trainer.predict(Articles(test, tokenizer, args.max_length))
    probabilities = torch.as_tensor(prediction.predictions).softmax(dim=1).numpy()
    print(evaluate(out, "bert", "test", test, "text_light",
                   probabilities.argmax(axis=1), probabilities[:, 1], seconds))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--train-limit", type=int)
    main(parser.parse_args())
