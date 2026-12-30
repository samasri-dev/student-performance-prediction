import os
from flask import Flask, render_template, request
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

app = Flask(__name__)
os.makedirs("static/graph", exist_ok=True)

# Load Dataset
data = pd.read_csv("student_dataset.csv")

# Features and Target
X = data[['hours_studied','attendance','previous_score']]
y = data['pass']

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42)

# Logistic Regression Model
lr = LogisticRegression()
lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)
acc1 = accuracy_score(y_test, y_pred_lr)

# Decision Tree Model
dt = DecisionTreeClassifier()
dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)
acc2 = accuracy_score(y_test, y_pred_dt)

# -------------------------
# Accuracy Graph
# -------------------------
algorithms = ['Logistic Regression','Decision Tree']
accuracies = [acc1, acc2]

plt.figure()
plt.bar(algorithms, accuracies)
plt.title("Accuracy Comparison")
plt.ylabel("Accuracy")
plt.savefig("static/graph/accuracy_graph.png")
plt.close()

# -------------------------
# Model Comparison Chart
# -------------------------
plt.figure()
plt.bar(algorithms, accuracies)
plt.title("Model Comparison")
plt.ylabel("Accuracy")
plt.savefig("static/graph/model_comparison.png")
plt.close()

# -------------------------
# Feature Importance Graph
# -------------------------
features = X.columns
importance = dt.feature_importances_

plt.figure()
plt.bar(features, importance)
plt.title("Feature Importance")
plt.savefig("static/graph/feature_importance.png")
plt.close()

# -------------------------
# Confusion Matrix
# -------------------------
cm = confusion_matrix(y_test, y_pred_lr)

plt.figure()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.savefig("static/graph/confusion_matrix.png")
plt.close()

# -------------------------

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():

    hours = float(request.form['hours'])
    attendance = float(request.form['attendance'])
    previous = float(request.form['previous'])

    input_data = [[hours, attendance, previous]]

    prediction = lr.predict(input_data)

    # Prediction Probability
    prob = lr.predict_proba(input_data)[0][1]
    probability = round(prob * 100,2)

    if prediction[0] == 1:
        result = "Student Will Pass"
    else:
        result = "Student Will Fail"

    # Risk Level
    if probability >= 80:
        risk = "Low Risk"
        suggestion = "Good performance. Keep studying regularly."
    elif probability >= 50:
        risk = "Medium Risk"
        suggestion = "Increase study hours and maintain attendance."
    else:
        risk = "High Risk"
        suggestion = "Focus more on studies and improve attendance."

    return render_template(
        "result.html",
        prediction_text=result,
        acc1=round(acc1,2),
        acc2=round(acc2,2),
        probability=probability,
        risk=risk,
        suggestion=suggestion
    )

if __name__ == "__main__":
    app.run(debug=True)