import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
import pickle

# Load Dataset
data = pd.read_csv("../Dataset/train.csv")

# Fill missing values
data.fillna(data.mode().iloc[0], inplace=True)

# Convert text columns to numbers
le = LabelEncoder()

columns = [
    "Gender",
    "Married",
    "Education",
    "Self_Employed",
    "Property_Area",
    "Loan_Status"
]
data["Dependents"] = data["Dependents"].replace("3+", 3)
for col in columns:
    data[col] = le.fit_transform(data[col])

# Features and Target
X = data.drop(["Loan_ID", "Loan_Status"], axis=1)
y = data["Loan_Status"]

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Save Model
pickle.dump(model, open("../model/loan_model.pkl", "wb"))

print("Model Saved Successfully!")