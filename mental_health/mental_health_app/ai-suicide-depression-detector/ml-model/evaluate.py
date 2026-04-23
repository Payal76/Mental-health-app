import pandas as pd
import torch
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

df = pd.read_csv("data/mental_health.csv")

model = DistilBertForSequenceClassification.from_pretrained("./model")
tokenizer = DistilBertTokenizerFast.from_pretrained("./model/tokenizer")

labels = ["Anxiety", "Depression", "Normal", "Suicide"]
y_true, y_pred = [], []

for _, row in df.iterrows():
    inputs = tokenizer(row["text"], return_tensors="pt", truncation=True, padding=True)
    out = model(**inputs)
    pred = torch.argmax(out.logits).item()
    y_pred.append(pred)
    y_true.append(labels.index(row["label"]))

cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels)
plt.title("Confusion Matrix - BERT")
plt.show()

print(classification_report(y_true, y_pred, target_names=labels))
