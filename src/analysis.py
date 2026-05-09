import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# 📥 قراءة الداتا
# =========================
df = pd.read_csv("data/cleaned_student.csv")

print("✅ Data Loaded")
print(df.shape)

# =========================
# 📊 1. Correlation Matrix
# =========================
plt.figure(figsize=(12,10))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("🔥 Correlation Matrix")
plt.show()

# =========================
# 📊 2. توزيع الدرجات
# =========================
plt.figure()
df['G3'].hist(bins=20)
plt.title("Final Grade Distribution")
plt.show()

# =========================
# 📊 3. Study Time vs Grade
# =========================
plt.figure()
sns.scatterplot(x='studytime', y='G3', data=df)
plt.title("Study Time vs Final Grade")
plt.show()

# =========================
# 📊 4. Absences vs Grade
# =========================
plt.figure()
sns.scatterplot(x='absences', y='G3', data=df)
plt.title("Absences vs Final Grade")
plt.show()

# =========================
# 📊 5. Group Analysis (Gender)
# =========================
print("\n📌 Average Grade by Gender:")
print(df.groupby('sex')['G3'].mean())

plt.figure()
sns.barplot(x='sex', y='G3', data=df)
plt.title("Average Grade by Gender")
plt.show()

# =========================
# 📊 6. Group Analysis (Parents Education)
# =========================
print("\n📌 Average Grade by Mother's Education:")
print(df.groupby('Medu')['G3'].mean())

plt.figure()
sns.barplot(x='Medu', y='G3', data=df)
plt.title("Mother Education vs Grade")
plt.show()

# =========================
# 📊 7. Outliers Detection
# =========================
plt.figure()
sns.boxplot(x=df['G3'])
plt.title("Outliers in Final Grades")
plt.show()

# =========================
# 🧠 8. Feature Engineering
# =========================
df['total_alcohol'] = df['Dalc'] + df['Walc']

plt.figure()
sns.scatterplot(x='total_alcohol', y='G3', data=df)
plt.title("Alcohol Consumption vs Grade")
plt.show()

# =========================
# 📊 9. Failures Impact
# =========================
plt.figure()
sns.barplot(x='failures', y='G3', data=df)
plt.title("Failures vs Final Grade")
plt.show()

# =========================
# 📊 10. Internet Impact
# =========================
plt.figure()
sns.barplot(x='internet', y='G3', data=df)
plt.title("Internet Access vs Grade")
plt.show()

# =========================
# 🧠 Insights (مهم جدًا)
# =========================
print("\n🔥 KEY INSIGHTS:")

print("✔ Average Grade:", df['G3'].mean())
print("✔ Students with high absences tend to have lower grades")
print("✔ Study time positively affects grades")
print("✔ Failures negatively affect performance")
print("✔ Alcohol consumption may reduce performance")

print("\n💪 Analysis Completed Successfully!")