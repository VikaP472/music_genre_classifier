import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
df = pd.read_csv("features.csv")
print(df.shape)
print(df["genre"].value_counts())
X = df.drop("genre", axis=1)
y = df["genre"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42, stratify = y)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print(f'Accuracy: {accuracy:.2%}')
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred, labels = model.classes_)

plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=model.classes_, yticklabels=model.classes_, cmap= 'Blues')
plt.xlabel('Predicted')
plt.ylabel('Real genre')
plt.title('Confusion matrix')

plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.show()