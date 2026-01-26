import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Load dataset
df = pd.read_csv(r"C:\Users\ASUS\Desktop\Antigravity\Stud\Students Performance .csv")

# Preprocessing
target_col = "Grade"
feature_cols = [col for col in df.columns if col not in ["Student_ID", target_col]]

X = df[feature_cols]
y = df[target_col]

# One-Hot Encoding
X = pd.get_dummies(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Model
model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced"
)


# Train
model.fit(X_train, y_train)

# Test
y_pred = model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))

# Save model and column names (crucial for ensuring input shape matches during inference)
joblib.dump(model, "student_model.pkl")
joblib.dump(X.columns, "model_columns.pkl")

print("Model trained and saved successfully.")
