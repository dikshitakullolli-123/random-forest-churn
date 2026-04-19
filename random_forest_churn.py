import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# ---- Dataset ----
data = {
    'Tenure': [1, 2, 3, 5, 8, 10, 12, 15, 18, 20],
    'MonthlyCharges': [70, 75, 80, 60, 65, 50, 55, 45, 40, 35],
    'TotalCharges': [70, 150, 240, 300, 520, 600, 700, 800, 900, 1000],
    'Churn': [1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
}

df = pd.DataFrame(data)

# ---- Features & Target ----
X = df[['Tenure', 'MonthlyCharges', 'TotalCharges']]
y = df['Churn']

# ---- Split ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---- Model ----
model = RandomForestClassifier(n_estimators=10, random_state=42)
model.fit(X_train, y_train)

# ---- Prediction ----
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ---- Custom Prediction ----
sample = pd.DataFrame([[6, 70, 400]],
                      columns=['Tenure', 'MonthlyCharges', 'TotalCharges'])

prediction = model.predict(sample)

print("Prediction:", "Churn" if prediction[0] == 1 else "Stay")