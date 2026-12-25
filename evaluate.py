import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

data = pd.read_csv("predictions.csv")
print(classification_report(data["true"], data["pred"], digits=3))

ConfusionMatrixDisplay.from_predictions(data["true"], data["pred"], xticks_rotation=45)
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()