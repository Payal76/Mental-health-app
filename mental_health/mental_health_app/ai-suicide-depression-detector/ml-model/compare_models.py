import matplotlib.pyplot as plt

models = ["TF-IDF + SVM", "DistilBERT"]
accuracy = [0.75, 0.89]

plt.bar(models, accuracy)
plt.ylabel("Accuracy")
plt.title("ML vs BERT Accuracy Comparison")
plt.ylim(0, 1)
plt.show()
