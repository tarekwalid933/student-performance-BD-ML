import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# 📥 قراءة الداتا (بشكل صحيح)
# =========================
df = pd.read_csv("data/student-por.csv", sep=',')

print("✅ Columns:")
print(df.columns)

print("\n✅ First 5 rows:")
print(df.head())

# =========================
# 🧹 تنظيف البيانات
# =========================

# تحويل الأعمدة الرقمية
numeric_cols = ['age','Medu','Fedu','traveltime','studytime','failures',
                'famrel','freetime','goout','Dalc','Walc','health',
                'absences','G1','G2','G3']

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df = df.dropna()
df = df.drop_duplicates()

print("\n✅ Shape:", df.shape)

# =========================
# 📊 تحليل البيانات
# =========================

plt.figure()
df['G3'].hist()
plt.title("Final Grade Distribution")
plt.show()

plt.figure()
sns.scatterplot(x=df['studytime'], y=df['G3'])
plt.title("Study Time vs Grade")
plt.show()

plt.figure()
sns.scatterplot(x=df['absences'], y=df['G3'])
plt.title("Absences vs Grade")
plt.show()

# =========================
# 🧠 Insights
# =========================
print("\n📌 Average:", df['G3'].mean())
print("📌 Max:", df['G3'].max())
print("📌 Min:", df['G3'].min())

# =========================
# 💾 حفظ
# =========================
df.to_csv("../data/cleaned_student.csv", index=False)

print("\n🔥 Done successfully!")