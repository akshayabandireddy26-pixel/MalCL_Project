
import numpy as np
from sklearn.metrics import confusion_matrix

y_true = np.load("data/processed/y_test.npy")
y_pred = np.load("models/cnn_predictions.npy")

cm = confusion_matrix(y_true, y_pred, labels=np.arange(57))

print("Classes never predicted:")
print(np.where(cm.sum(axis=0) == 0)[0])

print("\nClasses with zero correct predictions:")
print(np.where(np.diag(cm) == 0)[0])

print("\nCorrect predictions per class:")
for i in range(57):
    print(
        f"Class {i}: "
        f"{cm[i, i]} correct out of {cm[i].sum()}"
    )
