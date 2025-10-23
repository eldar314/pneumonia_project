import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)

df = pd.read_csv("C:/Users/Елдар/Desktop/pneumonia_project/preds.csv")
df["true_class"] = df["file"].apply(lambda x: "NORMAL" if "NORMAL" in x else "PNEUMONIA")

print("Количество примеров:")
print(df["true_class"].value_counts(), "\n")

print("Отчёт по метрикам:")
print(classification_report(df["true_class"], df["pred_class"], digits=3))

cm = confusion_matrix(df["true_class"], df["pred_class"], labels=["NORMAL", "PNEUMONIA"])
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["NORMAL", "PNEUMONIA"])
disp.plot(cmap="Blues", values_format="d")
plt.title("Матрица ошибок модели")
plt.show()

df["prob_pneumonia"] = df["prob"].where(df["pred_class"] == "PNEUMONIA", 1 - df["prob"])
y_true = (df["true_class"] == "PNEUMONIA").astype(int)
fpr, tpr, _ = roc_curve(y_true, df["prob_pneumonia"])
roc_auc = auc(fpr, tpr)
plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC-кривая")
plt.legend()
plt.show()