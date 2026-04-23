
#ai-suicide-depression-detector
import pandas as pd
import torch
import random
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments
)

# ---------------- LOAD DATA ----------------
df = pd.read_csv("data/mental_health.csv")
TEXT_COL = "statement"
LABEL_COL = "status"

df = df.dropna(subset=[TEXT_COL, LABEL_COL])

# ---------------- TEXT AUGMENTATION ----------------
def augment_text(text):
    words = text.split()
    if len(words) < 5:
        return text

    choice = random.choice(["delete", "swap"])
    words = words.copy()

    if choice == "delete":
        del words[random.randint(0, len(words)-1)]
    else:
        i, j = random.sample(range(len(words)), 2)
        words[i], words[j] = words[j], words[i]

    return " ".join(words)

augmented_rows = []
for _, row in df.iterrows():
    augmented_rows.append({
        TEXT_COL: augment_text(str(row[TEXT_COL])),
        LABEL_COL: row[LABEL_COL]
    })

df = pd.concat([df, pd.DataFrame(augmented_rows)], ignore_index=True)

# ---------------- LABEL ENCODING ----------------
le = LabelEncoder()
df["label_id"] = le.fit_transform(df[LABEL_COL])

print("\nLABELS:", list(le.classes_))

# ---------------- TRAIN / TEST SPLIT ----------------
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    stratify=df["label_id"],
    random_state=42
)

# ---------------- TOKENIZER ----------------
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

class MentalDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels):
        self.enc = tokenizer(
            texts.tolist(),
            truncation=True,
            padding=True,
            max_length=128
        )
        self.labels = labels.tolist()

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

train_ds = MentalDataset(train_df[TEXT_COL], train_df["label_id"])
test_ds = MentalDataset(test_df[TEXT_COL], test_df["label_id"])

# ---------------- MODEL ----------------
model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=len(le.classes_)
)

def compute_metrics(pred):
    logits, labels = pred
    preds = np.argmax(logits, axis=1)
    return {"accuracy": accuracy_score(labels, preds)}

# ---------------- TRAINING ARGS (ANTI-OVERFIT) ----------------
args = TrainingArguments(
    output_dir="./model",
    num_train_epochs=4,              # LOW epochs
    per_device_train_batch_size=8,   # smaller batch
    per_device_eval_batch_size=8,
    weight_decay=0.01,               # regularization
    logging_steps=50,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=test_ds,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics
)

trainer.train()

# ---------------- EVALUATION ----------------
train_metrics = trainer.evaluate(train_ds)
test_metrics = trainer.evaluate(test_ds)

print("\n✅ TRAIN ACCURACY:", train_metrics["eval_accuracy"])
print("✅ TEST ACCURACY:", test_metrics["eval_accuracy"])

# ---------------- SAVE ----------------
model.save_pretrained("./model")
tokenizer.save_pretrained("./model/tokenizer")
pd.Series(le.classes_).to_csv("./model/labels.txt", index=False)

# Save predictions
preds = trainer.predict(test_ds)
pd.DataFrame({
    "y_true": test_df["label_id"],
    "y_pred": preds.predictions.argmax(axis=1)
}).to_csv("./model/test_predictions.csv", index=False)

print("\n✅ TRAINING FINISHED (OVERFITTING CONTROLLED)")
