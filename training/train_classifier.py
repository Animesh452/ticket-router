import os
import numpy as np
import wandb
from datasets import load_from_disk
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    TrainingArguments,
    Trainer
)
from sklearn.metrics import classification_report
import torch

# ── Labels ───────────────────────────────────────────────────────────────────
CATEGORIES = ["billing", "technical", "feature_request", "bug"]
PRIORITIES  = ["low", "medium", "high", "critical"]

CAT2ID = {c: i for i, c in enumerate(CATEGORIES)}
PRI2ID = {p: i for i, p in enumerate(PRIORITIES)}
ID2CAT = {i: c for c, i in CAT2ID.items()}
ID2PRI = {i: p for p, i in PRI2ID.items()}

# ── Load + split data ─────────────────────────────────────────────────────────
print("Loading processed dataset...")
data = load_from_disk("./data/processed")
split = data.train_test_split(test_size=0.15, seed=42)

# ── Tokenizer ─────────────────────────────────────────────────────────────────
tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

def tokenize(batch):
    tokens = tokenizer(batch["text"], truncation=True,
                       padding="max_length", max_length=128)
    tokens["cat_label"] = [CAT2ID[c] for c in batch["category"]]
    tokens["pri_label"] = [PRI2ID[p] for p in batch["priority"]]
    return tokens

print("Tokenizing...")
tokenized = split.map(tokenize, batched=True,
                      remove_columns=["text", "response", "category",
                                      "priority", "intent", "flags"])

# ── Metrics ───────────────────────────────────────────────────────────────────
def make_compute_metrics(id2label):
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        report = classification_report(
            labels, preds,
            target_names=list(id2label.values()),
            output_dict=True, zero_division=0
        )
        return {
            "accuracy":  report["accuracy"],
            "f1_macro":  report["macro avg"]["f1-score"],
            "f1_weighted": report["weighted avg"]["f1-score"],
        }
    return compute_metrics

# ── Train one classifier ──────────────────────────────────────────────────────
def train_classifier(label_key, id2label, num_labels, output_dir, run_name):
    print(f"\n{'='*50}")
    print(f"Training: {run_name}")
    print(f"{'='*50}")

    # Rename the right label column to "labels" (what Trainer expects)
    other = "pri_label" if label_key == "cat_label" else "cat_label"
    train_ds = tokenized["train"].rename_column(label_key, "labels").remove_columns([other])
    eval_ds  = tokenized["test"].rename_column(label_key, "labels").remove_columns([other])

    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=num_labels,
        id2label=id2label,
        label2id={v: k for k, v in id2label.items()}
    )

    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=5,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        learning_rate=2e-5,
        warmup_ratio=0.1,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        logging_steps=50,
        report_to="wandb",
        run_name=run_name,
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        compute_metrics=make_compute_metrics(id2label),
    )

    trainer.train()
    trainer.save_model(f"{output_dir}/final")
    tokenizer.save_pretrained(f"{output_dir}/final")
    print(f"\nSaved to {output_dir}/final")
    return trainer

# ── Run both ──────────────────────────────────────────────────────────────────
wandb.init(project="ticket-classifier", name="both-classifiers")

cat_trainer = train_classifier(
    label_key="cat_label",
    id2label=ID2CAT,
    num_labels=len(CATEGORIES),
    output_dir="./models/category_classifier",
    run_name="category"
)

pri_trainer = train_classifier(
    label_key="pri_label",
    id2label=ID2PRI,
    num_labels=len(PRIORITIES),
    output_dir="./models/priority_classifier",
    run_name="priority"
)

wandb.finish()
print("\nBoth classifiers trained successfully.")
