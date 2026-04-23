# import os
# import random
# import pandas as pd
# import numpy as np
# import torch
# import matplotlib.pyplot as plt
# import seaborn as sns

# from torch.utils.data import Dataset, DataLoader
# from torch.optim import AdamW
# from transformers import (
#     AutoTokenizer,
#     AutoModelForSequenceClassification,
#     get_linear_schedule_with_warmup
# )

# from sklearn.model_selection import train_test_split
# from sklearn.metrics import (
#     classification_report,
#     confusion_matrix,
#     accuracy_score,
#     precision_recall_fscore_support
# )
# print("start")

# from tqdm import tqdm

# # =========================
# # CONFIG
# # =========================
# TRAIN_PATH = "data/train_data.csv"
# TEST_PATH = "data/test_data.csv"

# TEXT_COL = "statement"
# LABEL_COL = "status"

# MODEL_NAME = "bhadresh-savani/bert-base-go-emotion"

# BATCH_SIZE = 16
# EPOCHS = 10
# MAX_LEN = 160
# LR = 2e-5
# PATIENCE = 5
# AUGMENT_PROB = 0.2

# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# os.makedirs("models/best_model", exist_ok=True)
# os.makedirs("metrics", exist_ok=True)
# os.makedirs("plots", exist_ok=True)

# # =========================
# # TEXT AUGMENTATION
# # =========================
# def augment_text(text):
#     words = text.split()
#     if len(words) < 6:
#         return text
#     idx = random.randint(0, len(words) - 2)
#     words.pop(idx)
#     return " ".join(words)

# # =========================
# # LOAD DATA
# # =========================
# df = pd.read_csv(TRAIN_PATH)

# labels = sorted(df[LABEL_COL].unique())
# label2id = {l: i for i, l in enumerate(labels)}
# id2label = {i: l for l, i in label2id.items()}

# df["label_id"] = df[LABEL_COL].map(label2id)

# train_df, val_df = train_test_split(
#     df,
#     test_size=0.2,
#     stratify=df["label_id"],
#     random_state=42
# )

# # =========================
# # TOKENIZER
# # =========================
# tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# # =========================
# # DATASET
# # =========================
# class MentalDataset(Dataset):
#     def __init__(self, texts, labels, augment=False):
#         self.texts = texts
#         self.labels = labels
#         self.augment = augment

#     def __len__(self):
#         return len(self.labels)

#     def __getitem__(self, idx):
#         text = self.texts[idx]
#         if self.augment and random.random() < AUGMENT_PROB:
#             text = augment_text(text)

#         enc = tokenizer(
#             text,
#             truncation=True,
#             padding="max_length",
#             max_length=MAX_LEN,
#             return_tensors="pt"
#         )

#         item = {k: v.squeeze(0) for k, v in enc.items()}
#         item["labels"] = torch.tensor(self.labels[idx])
#         return item

# train_ds = MentalDataset(
#     train_df[TEXT_COL].tolist(),
#     train_df["label_id"].tolist(),
#     augment=True
# )

# val_ds = MentalDataset(
#     val_df[TEXT_COL].tolist(),
#     val_df["label_id"].tolist()
# )

# train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
# val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

# # =========================
# # MODEL
# # =========================
# model = AutoModelForSequenceClassification.from_pretrained(
#     MODEL_NAME,
#     num_labels=len(labels),
#     ignore_mismatched_sizes=True
# )
# model.to(DEVICE)

# optimizer = AdamW(model.parameters(), lr=LR)

# total_steps = len(train_loader) * EPOCHS
# scheduler = get_linear_schedule_with_warmup(
#     optimizer,
#     int(0.1 * total_steps),
#     total_steps
# )

# # =========================
# # TRAINING LOOP
# # =========================
# best_f1 = 0
# patience_counter = 0

# train_losses = []
# val_accuracies = []

# for epoch in range(EPOCHS):
#     model.train()
#     total_loss = 0

#     print(f"\nEpoch {epoch+1}/{EPOCHS}")

#     for batch in tqdm(train_loader, desc="Training"):
#         batch = {k: v.to(DEVICE) for k, v in batch.items()}
#         optimizer.zero_grad()

#         outputs = model(**batch)
#         loss = outputs.loss
#         loss.backward()

#         torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

#         optimizer.step()
#         scheduler.step()

#         total_loss += loss.item()

#     train_losses.append(total_loss)

#     # =========================
#     # VALIDATION
#     # =========================
#     model.eval()
#     preds, true = [], []

#     with torch.no_grad():
#         for batch in val_loader:
#             batch = {k: v.to(DEVICE) for k, v in batch.items()}
#             outputs = model(**batch)
#             preds.extend(torch.argmax(outputs.logits, 1).cpu().numpy())
#             true.extend(batch["labels"].cpu().numpy())

#     val_acc = accuracy_score(true, preds)
#     precision, recall, f1, _ = precision_recall_fscore_support(
#         true, preds, average="macro"
#     )

#     val_accuracies.append(val_acc)

#     print(f"Val Acc: {val_acc:.4f} | Val F1: {f1:.4f}")

#     if f1 > best_f1:
#         best_f1 = f1
#         patience_counter = 0
#         model.save_pretrained("models/best_model")
#         tokenizer.save_pretrained("models/best_model")
#         print("✅ Best model saved")
#     else:
#         patience_counter += 1
#         if patience_counter >= PATIENCE:
#             print("⛔ Early stopping triggered")
#             break

# # =========================
# # TEST EVALUATION
# # =========================
# test_df = pd.read_csv(TEST_PATH)
# test_df["label_id"] = test_df[LABEL_COL].map(label2id)

# test_ds = MentalDataset(
#     test_df[TEXT_COL].tolist(),
#     test_df["label_id"].tolist()
# )

# test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

# model.eval()
# test_preds, test_true = [], []

# with torch.no_grad():
#     for batch in test_loader:
#         batch = {k: v.to(DEVICE) for k, v in batch.items()}
#         outputs = model(**batch)
#         test_preds.extend(torch.argmax(outputs.logits, 1).cpu().numpy())
#         test_true.extend(batch["labels"].cpu().numpy())

# # =========================
# # METRICS SAVE
# # =========================
# report = classification_report(
#     test_true, test_preds, target_names=labels
# )

# with open("metrics/classification_report.txt", "w") as f:
#     f.write(report)

# precision, recall, f1, _ = precision_recall_fscore_support(
#     test_true, test_preds
# )

# pd.DataFrame({
#     "class": labels,
#     "precision": precision,
#     "recall": recall,
#     "f1_score": f1
# }).to_csv("metrics/per_class_metrics.csv", index=False)

# # =========================
# # CONFUSION MATRICES
# # =========================
# train_cm = confusion_matrix(true, preds)
# test_cm = confusion_matrix(test_true, test_preds)

# plt.figure(figsize=(8,6))
# sns.heatmap(train_cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels)
# plt.title("Train Confusion Matrix")
# plt.savefig("plots/train_confusion_matrix.png")
# plt.close()

# plt.figure(figsize=(8,6))
# sns.heatmap(test_cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels)
# plt.title("Test Confusion Matrix")
# plt.savefig("plots/test_confusion_matrix.png")
# plt.close()

# # =========================
# # PLOTS
# # =========================
# plt.plot(train_losses)
# plt.title("Training Loss")
# plt.savefig("plots/loss.png")
# plt.close()

# plt.plot(val_accuracies)
# plt.title("Validation Accuracy")
# plt.savefig("plots/accuracy.png")
# plt.close()

# print("\n🎯 TRAINING COMPLETE")
# print("📁 Best model → models/best_model")
# print("📊 Metrics → metrics/")
# print("📈 Graphs → plots/")
# import os
# import random
# import pandas as pd
# import numpy as np
# import torch
# import matplotlib.pyplot as plt
# import seaborn as sns

# from torch.utils.data import Dataset, DataLoader
# from torch.optim import AdamW
# from transformers import (
#     AutoTokenizer,
#     AutoModelForSequenceClassification,
#     get_linear_schedule_with_warmup
# )

# from sklearn.model_selection import train_test_split
# from sklearn.metrics import (
#     classification_report,
#     confusion_matrix,
#     accuracy_score,
#     precision_recall_fscore_support
# )

# from tqdm import tqdm

# print("start")

# # =========================
# # CONFIG
# # =========================
# TRAIN_PATH = "data/train_data.csv"
# TEST_PATH = "data/test_data.csv"

# TEXT_COL = "statement"
# LABEL_COL = "status"

# MODEL_NAME = "bhadresh-savani/bert-base-go-emotion"

# BATCH_SIZE = 16
# EPOCHS = 10
# MAX_LEN = 160
# LR = 2e-5
# PATIENCE = 5
# AUGMENT_PROB = 0.2

# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# os.makedirs("models/best_model", exist_ok=True)
# os.makedirs("metrics", exist_ok=True)
# os.makedirs("plots", exist_ok=True)

# # =========================
# # TEXT AUGMENTATION (SAFE)
# # =========================
# def augment_text(text):
#     if not isinstance(text, str):
#         return ""

#     words = text.split()
#     if len(words) < 6:
#         return text

#     idx = random.randint(0, len(words) - 2)
#     words.pop(idx)
#     return " ".join(words)

# # =========================
# # LOAD & CLEAN DATA
# # =========================
# df = pd.read_csv(TRAIN_PATH)

# # 🔴 mandatory cleaning
# df[TEXT_COL] = df[TEXT_COL].astype(str)
# df = df[df[TEXT_COL].str.strip() != ""]

# labels = sorted(df[LABEL_COL].unique())
# label2id = {l: i for i, l in enumerate(labels)}
# id2label = {i: l for l, i in label2id.items()}

# df["label_id"] = df[LABEL_COL].map(label2id)

# train_df, val_df = train_test_split(
#     df,
#     test_size=0.2,
#     stratify=df["label_id"],
#     random_state=42
# )

# # =========================
# # TOKENIZER
# # =========================
# tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# # =========================
# # DATASET
# # =========================
# class MentalDataset(Dataset):
#     def __init__(self, texts, labels, augment=False):
#         self.texts = texts
#         self.labels = labels
#         self.augment = augment

#     def __len__(self):
#         return len(self.labels)

#     def __getitem__(self, idx):
#         text = self.texts[idx]

#         if self.augment and random.random() < AUGMENT_PROB:
#             text = augment_text(text)

#         enc = tokenizer(
#             text,
#             truncation=True,
#             padding="max_length",
#             max_length=MAX_LEN,
#             return_tensors="pt"
#         )

#         item = {k: v.squeeze(0) for k, v in enc.items()}
#         item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
#         return item

# train_ds = MentalDataset(
#     train_df[TEXT_COL].tolist(),
#     train_df["label_id"].tolist(),
#     augment=True
# )

# val_ds = MentalDataset(
#     val_df[TEXT_COL].tolist(),
#     val_df["label_id"].tolist()
# )

# train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
# val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

# # =========================
# # MODEL
# # =========================
# model = AutoModelForSequenceClassification.from_pretrained(
#     MODEL_NAME,
#     num_labels=len(labels),
#     ignore_mismatched_sizes=True
# )
# model.to(DEVICE)

# optimizer = AdamW(model.parameters(), lr=LR)

# total_steps = len(train_loader) * EPOCHS
# scheduler = get_linear_schedule_with_warmup(
#     optimizer,
#     int(0.1 * total_steps),
#     total_steps
# )

# # =========================
# # TRAINING LOOP
# # =========================
# best_f1 = 0.0
# patience_counter = 0

# train_losses = []
# val_accuracies = []

# for epoch in range(EPOCHS):
#     model.train()
#     total_loss = 0.0

#     print(f"\nEpoch {epoch+1}/{EPOCHS}")

#     for batch in tqdm(train_loader, desc="Training"):
#         batch = {k: v.to(DEVICE) for k, v in batch.items()}

#         optimizer.zero_grad()
#         outputs = model(**batch)
#         loss = outputs.loss

#         loss.backward()
#         torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

#         optimizer.step()
#         scheduler.step()

#         total_loss += loss.item()

#     train_losses.append(total_loss)

#     # =========================
#     # VALIDATION
#     # =========================
#     model.eval()
#     preds, true = [], []

#     with torch.no_grad():
#         for batch in val_loader:
#             batch = {k: v.to(DEVICE) for k, v in batch.items()}
#             outputs = model(**batch)

#             preds.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy())
#             true.extend(batch["labels"].cpu().numpy())

#     val_acc = accuracy_score(true, preds)
#     _, _, f1, _ = precision_recall_fscore_support(
#         true, preds, average="macro"
#     )

#     val_accuracies.append(val_acc)

#     print(f"Val Acc: {val_acc:.4f} | Val F1: {f1:.4f}")

#     if f1 > best_f1:
#         best_f1 = f1
#         patience_counter = 0
#         model.save_pretrained("models/best_model")
#         tokenizer.save_pretrained("models/best_model")
#         print("✅ Best model saved")
#     else:
#         patience_counter += 1
#         if patience_counter >= PATIENCE:
#             print("⛔ Early stopping triggered")
#             break

# # =========================
# # TEST EVALUATION
# # =========================
# test_df = pd.read_csv(TEST_PATH)

# test_df[TEXT_COL] = test_df[TEXT_COL].astype(str)
# test_df = test_df[test_df[TEXT_COL].str.strip() != ""]

# test_df["label_id"] = test_df[LABEL_COL].map(label2id)

# test_ds = MentalDataset(
#     test_df[TEXT_COL].tolist(),
#     test_df["label_id"].tolist()
# )

# test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

# model.eval()
# test_preds, test_true = [], []

# with torch.no_grad():
#     for batch in test_loader:
#         batch = {k: v.to(DEVICE) for k, v in batch.items()}
#         outputs = model(**batch)

#         test_preds.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy())
#         test_true.extend(batch["labels"].cpu().numpy())

# # =========================
# # METRICS SAVE
# # =========================
# report = classification_report(
#     test_true, test_preds, target_names=labels
# )

# with open("metrics/classification_report.txt", "w") as f:
#     f.write(report)

# precision, recall, f1, _ = precision_recall_fscore_support(
#     test_true, test_preds
# )

# pd.DataFrame({
#     "class": labels,
#     "precision": precision,
#     "recall": recall,
#     "f1_score": f1
# }).to_csv("metrics/per_class_metrics.csv", index=False)

# # =========================
# # CONFUSION MATRICES
# # =========================
# train_cm = confusion_matrix(true, preds)
# test_cm = confusion_matrix(test_true, test_preds)

# plt.figure(figsize=(8, 6))
# sns.heatmap(train_cm, annot=True, fmt="d",
#             xticklabels=labels, yticklabels=labels)
# plt.title("Train Confusion Matrix")
# plt.savefig("plots/train_confusion_matrix.png")
# plt.close()

# plt.figure(figsize=(8, 6))
# sns.heatmap(test_cm, annot=True, fmt="d",
#             xticklabels=labels, yticklabels=labels)
# plt.title("Test Confusion Matrix")
# plt.savefig("plots/test_confusion_matrix.png")
# plt.close()

# # =========================
# # TRAINING GRAPHS
# # =========================
# plt.plot(train_losses)
# plt.title("Training Loss")
# plt.savefig("plots/loss.png")
# plt.close()

# plt.plot(val_accuracies)
# plt.title("Validation Accuracy")
# plt.savefig("plots/accuracy.png")
# plt.close()

# print("\n🎯 TRAINING COMPLETE")
# print("📁 Best model → models/best_model")
# print("📊 Metrics → metrics/")
# print("📈 Graphs → plots/")
import os
import random
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.nn import CrossEntropyLoss
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_recall_fscore_support
)

from tqdm import tqdm

print("start")

# =========================
# CONFIG
# =========================
TRAIN_PATH = "data/train_data.csv"
TEST_PATH = "data/test_data.csv"

TEXT_COL = "statement"
LABEL_COL = "status"

MODEL_NAME = "bhadresh-savani/bert-base-go-emotion"

BATCH_SIZE = 32        # 🔼 increased
EPOCHS = 20            # 🔼 increased
MAX_LEN = 160
LR = 2e-5
PATIENCE = 5
AUGMENT_PROB = 0.2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs("models/best_model", exist_ok=True)
os.makedirs("metrics", exist_ok=True)
os.makedirs("plots", exist_ok=True)

# =========================
# TEXT AUGMENTATION (SAFE)
# =========================
def augment_text(text):
    if not isinstance(text, str):
        return ""

    words = text.split()
    if len(words) < 6:
        return text

    idx = random.randint(0, len(words) - 2)
    words.pop(idx)
    return " ".join(words)

# =========================
# LOAD & CLEAN DATA
# =========================
df = pd.read_csv(TRAIN_PATH)

df[TEXT_COL] = df[TEXT_COL].astype(str)
df = df[df[TEXT_COL].str.strip() != ""]

labels = sorted(df[LABEL_COL].unique())
label2id = {l: i for i, l in enumerate(labels)}
id2label = {i: l for l, i in label2id.items()}

df["label_id"] = df[LABEL_COL].map(label2id)

train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    stratify=df["label_id"],
    random_state=42
)

# =========================
# TOKENIZER
# =========================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# =========================
# DATASET
# =========================
class MentalDataset(Dataset):
    def __init__(self, texts, labels, augment=False):
        self.texts = texts
        self.labels = labels
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        text = self.texts[idx]

        if self.augment and random.random() < AUGMENT_PROB:
            text = augment_text(text)

        enc = tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
            return_tensors="pt"
        )

        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

train_ds = MentalDataset(
    train_df[TEXT_COL].tolist(),
    train_df["label_id"].tolist(),
    augment=True
)

val_ds = MentalDataset(
    val_df[TEXT_COL].tolist(),
    val_df["label_id"].tolist()
)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

# =========================
# MODEL
# =========================
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(labels),
    ignore_mismatched_sizes=True
)
model.to(DEVICE)

# =========================
# 🔥 CLASS WEIGHTED LOSS (CONFUSION FIX)
# =========================
class_counts = train_df["label_id"].value_counts().sort_index().values
class_weights = 1.0 / torch.tensor(class_counts, dtype=torch.float)
class_weights = class_weights / class_weights.sum()

loss_fn = CrossEntropyLoss(weight=class_weights.to(DEVICE))

optimizer = AdamW(model.parameters(), lr=LR)

total_steps = len(train_loader) * EPOCHS
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    int(0.1 * total_steps),
    total_steps
)

# =========================
# TRAINING LOOP
# =========================
best_f1 = 0.0
patience_counter = 0

train_losses = []
val_accuracies = []

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    print(f"\nEpoch {epoch+1}/{EPOCHS}")

    for batch in tqdm(train_loader, desc="Training"):
        batch = {k: v.to(DEVICE) for k, v in batch.items()}

        optimizer.zero_grad()

        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"]
        )

        loss = loss_fn(outputs.logits, batch["labels"])
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

    train_losses.append(total_loss)

    # =========================
    # VALIDATION
    # =========================
    model.eval()
    preds, true = [], []

    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            outputs = model(**batch)

            preds.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy())
            true.extend(batch["labels"].cpu().numpy())

    val_acc = accuracy_score(true, preds)
    _, _, f1, _ = precision_recall_fscore_support(
        true, preds, average="macro"
    )

    val_accuracies.append(val_acc)

    print(f"Val Acc: {val_acc:.4f} | Val F1: {f1:.4f}")

    if f1 > best_f1:
        best_f1 = f1
        patience_counter = 0
        model.save_pretrained("models/best_model")
        tokenizer.save_pretrained("models/best_model")
        print("✅ Best model saved")
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print("⛔ Early stopping triggered")
            break

# =========================
# TEST EVALUATION
# =========================
test_df = pd.read_csv(TEST_PATH)

test_df[TEXT_COL] = test_df[TEXT_COL].astype(str)
test_df = test_df[test_df[TEXT_COL].str.strip() != ""]

test_df["label_id"] = test_df[LABEL_COL].map(label2id)

test_ds = MentalDataset(
    test_df[TEXT_COL].tolist(),
    test_df["label_id"].tolist()
)

test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

model.eval()
test_preds, test_true = [], []

with torch.no_grad():
    for batch in test_loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        outputs = model(**batch)

        test_preds.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy())
        test_true.extend(batch["labels"].cpu().numpy())

# =========================
# TEST METRICS
# =========================
test_acc = accuracy_score(test_true, test_preds)

print("\n🧪 TEST RESULTS")
print(f"Test Accuracy: {test_acc:.4f}")

report = classification_report(
    test_true, test_preds, target_names=labels
)

with open("metrics/classification_report.txt", "w") as f:
    f.write(report)

precision, recall, f1, _ = precision_recall_fscore_support(
    test_true, test_preds
)

pd.DataFrame({
    "class": labels,
    "precision": precision,
    "recall": recall,
    "f1_score": f1
}).to_csv("metrics/per_class_metrics.csv", index=False)

# =========================
# CONFUSION MATRICES
# =========================
train_cm = confusion_matrix(true, preds)
test_cm = confusion_matrix(test_true, test_preds)

plt.figure(figsize=(8, 6))
sns.heatmap(train_cm, annot=True, fmt="d",
            xticklabels=labels, yticklabels=labels)
plt.title("Train Confusion Matrix")
plt.savefig("plots/train_confusion_matrix.png")
plt.close()

plt.figure(figsize=(8, 6))
sns.heatmap(test_cm, annot=True, fmt="d",
            xticklabels=labels, yticklabels=labels)
plt.title("Test Confusion Matrix")
plt.savefig("plots/test_confusion_matrix.png")
plt.close()

# =========================
# TRAINING GRAPHS
# =========================
plt.plot(train_losses)
plt.title("Training Loss")
plt.savefig("plots/loss.png")
plt.close()

plt.plot(val_accuracies)
plt.title("Validation Accuracy")
plt.savefig("plots/accuracy.png")
plt.close()

print("\n🎯 TRAINING COMPLETE")
print("📁 Best model → models/best_model")
print("📊 Metrics → metrics/")
print("📈 Graphs → plots/")
