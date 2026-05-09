import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)

# =========================
# 📥 Load Data
# =========================
df = pd.read_csv("data/cleaned_student.csv")

# =========================
# 🎯 Create Target
# =========================
df['pass'] = df['G3'].apply(lambda x: 1 if x >= 10 else 0)

# =========================
# 🧠 Features
# =========================
features = ['studytime', 'failures', 'absences', 'G1', 'G2']
X = df[features]
y = df['pass']

# =========================
# 🔀 Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 🤖 Logistic Regression
# =========================
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

print("📊 Logistic Regression Accuracy:", accuracy_score(y_test, y_pred_lr))

# =========================
# 🤖 Random Forest
# =========================
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print("🔥 Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))

# =========================
# 📋 Classification Report
# =========================
print("\n📄 Classification Report:")
print(classification_report(y_test, y_pred_rf))

# =========================
# 💣 Confusion Matrix
# =========================
cm = confusion_matrix(y_test, y_pred_rf)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title("Confusion Matrix")
plt.show()

# =========================
# 🔁 Cross Validation
# =========================
scores = cross_val_score(rf, X, y, cv=5)

print("\n📊 Cross Validation Scores:", scores)
print("📊 Average Accuracy:", scores.mean())

# =========================
# ⚙️ Hyperparameter Tuning
# =========================
params = {
    'n_estimators': [50, 100],
    'max_depth': [None, 5, 10]
}

grid = GridSearchCV(RandomForestClassifier(random_state=42), params, cv=3)
grid.fit(X_train, y_train)

print("\n🔥 Best Parameters:", grid.best_params_)

best_model = grid.best_estimator_

# =========================
# 📈 ROC Curve
# =========================
y_prob = best_model.predict_proba(X_test)[:, 1]

fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0, 1], [0, 1], '--')
plt.legend()
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.show()

# =========================
# 💥 Feature Importance
# =========================
importances = best_model.feature_importances_

plt.figure()
plt.bar(features, importances)
plt.title("Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance")
plt.show()

# =========================
# 💾 Save Model + Features
# =========================
joblib.dump(best_model, "../model.pkl")
joblib.dump(features, "../features.pkl")

print("\n💾 Model & features saved!")

# =========================
# 🔮 Prediction Function (Fixed)
# =========================
def predict_student(model, studytime, failures, absences, G1, G2):
    data = pd.DataFrame([[studytime, failures, absences, G1, G2]],
                        columns=features)
    
    prediction = model.predict(data)[0]
    prob = model.predict_proba(data)[0][1]

    result = "Pass ✅" if prediction == 1 else "Fail ❌"
    return result, round(prob * 100, 2)

# =========================
# 🧪 Test Example
# =========================
result, prob = predict_student(best_model, 2, 0, 4, 12, 13)

print(f"\n🎯 Test Prediction: {result}")
print(f"📊 Confidence: {prob}%")

print("\n🔥 ML Pipeline Completed Successfully!")