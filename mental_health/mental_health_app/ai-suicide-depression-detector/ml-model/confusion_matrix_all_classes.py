import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score

MODEL_DIR = "./model"
os.makedirs(MODEL_DIR, exist_ok=True)

# Load predictions
preds = pd.read_csv(f"{MODEL_DIR}/test_predictions.csv")

y_true = preds["y_true"]
y_pred = preds["y_pred"]

# Infer number of classes dynamically
num_classes = max(y_true.max(), y_pred.max()) + 1

# Load labels safely (trim if extra)
labels = pd.read_csv(f"{MODEL_DIR}/labels.txt", header=None)[0].tolist()
labels = labels[:num_classes]   # <<< KEY FIX

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)

# Save confusion matrix CSV
cm_df = pd.DataFrame(cm, index=labels, columns=labels)
cm_df.to_csv(f"{MODEL_DIR}/confusion_matrix.csv")

# Overall accuracy
overall_acc = accuracy_score(y_true, y_pred)
print(f"\n📊 OVERALL TEST ACCURACY: {overall_acc:.4f}")

# Per-class accuracy
per_class_data = []
print("\n📌 PER-CLASS ACCURACY")
for i, label in enumerate(labels):
    acc = cm[i, i] / cm[i].sum() if cm[i].sum() != 0 else 0
    per_class_data.append({
        "Class": label,
        "Accuracy": round(acc, 4)
    })
    print(f"{label}: {acc:.2f}")

pd.DataFrame(per_class_data).to_csv(
    f"{MODEL_DIR}/per_class_accuracy.csv", index=False
)

# Plot heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix (All Classes)")
plt.tight_layout()

plt.savefig(f"{MODEL_DIR}/confusion_matrix.png", dpi=300)
plt.close()

print("\n✅ Saved files in model/:")
print(" - confusion_matrix.png")
print(" - confusion_matrix.csv")
print(" - per_class_accuracy.csv")


