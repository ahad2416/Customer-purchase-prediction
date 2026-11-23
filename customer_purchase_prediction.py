# Customer Purchase Prediction using Decision Tree
# Educational project. The included CSV contains synthetic sample data.

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# 1. Load the dataset
data = pd.read_csv("customer_purchase_dataset.csv")

# 2. Separate input features (X) and target (y)
X = data.drop("purchased", axis=1)
y = data["purchased"]

# 3. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 4. Train the Decision Tree model
model = DecisionTreeClassifier(max_depth=4, random_state=42)
model.fit(X_train, y_train)

# 5. Evaluate the model
predictions = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, predictions) * 100, 2), "%")
print(classification_report(
    y_test, predictions,
    target_names=["No purchase", "Purchase"],
    zero_division=0
))

# 6. Predict for a new customer
new_customer = pd.DataFrame([{
    "age": 25,
    "annual_income_inr": 500000,
    "previous_purchases": 3,
    "website_visits": 10,
    "discount_percent": 20
}])

result = model.predict(new_customer)[0]
probability = model.predict_proba(new_customer)[0][1]

if result == 1:
    print("Prediction: Purchase likely")
else:
    print("Prediction: Purchase unlikely")

print("Estimated purchase probability:", round(probability * 100, 2), "%")

# 7. Save the trained model (optional)
joblib.dump(model, "customer_purchase_model.pkl")
print("Model saved as customer_purchase_model.pkl")
