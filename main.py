import numpy as np
import pandas as pd

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Generate Credit Scoring Dataset
X, y = make_classification(
    n_samples=3000,
    n_features=15,
    n_informative=12,
    n_redundant=1,
    n_classes=2,
    class_sep=2.5,
    random_state=42
)

# Convert to DataFrame
columns = [
    "Age", "Income", "LoanAmount", "CreditHistory",
    "EmploymentLength", "DebtRatio", "Savings",
    "Expenses", "Assets", "Liabilities",
    "Feature11", "Feature12", "Feature13",
    "Feature14", "Feature15"
]

X = pd.DataFrame(X, columns=columns)
y = pd.Series(y)

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    random_state=42
)

print("Training Credit Scoring Model...")
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nCredit Scoring Model")
print("Accuracy:", round(accuracy * 100, 2), "%")

# Test Sample
sample = X_test.iloc[[5]]

prediction = model.predict(sample)

if prediction[0] == 1:
    print("Credit Status: Good")
else:
    print("Credit Status: Bad")