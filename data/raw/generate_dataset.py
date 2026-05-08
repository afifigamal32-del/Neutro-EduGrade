import pandas as pd
import numpy as np

np.random.seed(42)
n = 200  # عدد الطلاب

# ==============================
# توليد البيانات الخام
# ==============================
student_ids = [f"S{str(i).zfill(3)}" for i in range(1, n + 1)]

# الدرجة من 100
scores = np.concatenate([
    np.random.normal(85, 8, 80),   # طلاب متفوقون
    np.random.normal(65, 10, 80),  # طلاب متوسطون
    np.random.normal(42, 10, 40),  # طلاب متعثرون
])
scores = np.clip(scores, 0, 100).round(1)

# نسبة الغياب من 0 إلى 1
absence = np.concatenate([
    np.random.uniform(0.0, 0.10, 80),  # منتظمون
    np.random.uniform(0.05, 0.40, 80), # متذبذبون
    np.random.uniform(0.10, 0.60, 40), # كثيرو الغياب
])
absence = np.clip(absence, 0, 1).round(2)

# تذبذب الدرجات بين المواد (Standard Deviation للطالب)
grade_variance = np.concatenate([
    np.random.uniform(2, 8, 80),   # مستقرون
    np.random.uniform(5, 20, 80),  # متذبذبون
    np.random.uniform(10, 30, 40), # غير مستقرين
])
grade_variance = np.clip(grade_variance, 0, 30).round(1)

# Label الحقيقي (Pass/Fail)
labels = []
for s, a in zip(scores, absence):
    if s >= 60 and a <= 0.30:
        labels.append("Pass")
    else:
        labels.append("Fail")

# ==============================
# تجميع الـ DataFrame
# ==============================
df = pd.DataFrame({
    "student_id":     student_ids,
    "score":          scores,
    "absence_rate":   absence,
    "grade_variance": grade_variance,
    "label":          labels
})

df.to_csv("data/raw/students.csv", index=False)

print(f"✅ تم إنشاء الـ Dataset بنجاح!")
print(f"📊 عدد الطلاب: {len(df)}")
print(f"✔️  ناجحون: {(df['label']=='Pass').sum()}")
print(f"❌ راسبون: {(df['label']=='Fail').sum()}")
print()
print(df.head(10).to_string())