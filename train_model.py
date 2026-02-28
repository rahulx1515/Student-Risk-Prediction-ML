import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.tree import DecisionTreeClassifier

# Load dataset
data = pd.read_csv("data/students.csv")

# Features & Target
X = data.drop("risk", axis=1)
y = data["risk"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Risk Probability
probabilities = model.predict_proba(X_test)

print("\nFirst 5 Risk Probabilities:")
for i in range(5):
    print(f"Student {i+1} Risk Probability: {probabilities[i][1]:.2f}")
    
# Custom threshold = 0.4
y_pred_custom = (probabilities[:,1] > 0.4).astype(int)

print("\nConfusion Matrix with Threshold 0.4:\n",
      confusion_matrix(y_test, y_pred_custom))

importance = pd.Series(model.coef_[0], index=X.columns)
print("\nFeature Importance:\n", importance.sort_values(ascending=False))

# Decision Tree with depth control
dt_model = DecisionTreeClassifier(max_depth=3, random_state=42)
dt_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)

print("\n--- Decision Tree (max_depth=3) ---")
print("Accuracy:", accuracy_score(y_test, dt_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, dt_pred))
print("Classification Report:\n", classification_report(y_test, dt_pred))
# Save Model
with open("model.pkl", "wb") as f:
    pickle.dump(dt_model, f)

# Save Scaler (important!)
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("\nModel and Scaler saved successfully!")