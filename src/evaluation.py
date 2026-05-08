import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'

from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score,
                              confusion_matrix, ConfusionMatrixDisplay)
from sklearn.preprocessing import LabelEncoder
import sys
import os
sys.path.append(os.path.dirname(__file__))

from neutrosophic import neutrosophicate
from nknn import NeutrosophicKNN


# ============================================================
# 1. تحميل وتجهيز البيانات
# ============================================================

df_raw = pd.read_csv("../data/raw/students.csv")
df     = neutrosophicate(df_raw)

# --- مدخلات N-KNN: الثلاثية النيتروسوفيكية ---
X_neutro = df[["T", "I", "F"]].values

# --- مدخلات KNN التقليدي: الدرجة والغياب فقط ---
X_classic = df[["score", "absence_rate"]].values

le = LabelEncoder()
y  = le.fit_transform(df["label"].values)   # Pass=1, Fail=0
ids = df["student_id"].values

# تقسيم موحد لضمان المقارنة العادلة
(X_n_tr, X_n_te,
 X_c_tr, X_c_te,
 y_tr,   y_te,
 ids_tr, ids_te) = train_test_split(
    X_neutro, X_classic, y, ids,
    test_size=0.2, random_state=42
)


# ============================================================
# 2. تدريب النموذجين
# ============================================================

print("=" * 60)
print("🧠 تدريب النموذجين...")
print("=" * 60)

# N-KNN (مشروعك)
nknn = NeutrosophicKNN(k=5)
nknn.fit(X_n_tr, le.inverse_transform(y_tr))
y_pred_neutro_labels = nknn.predict(X_n_te)
y_pred_neutro = le.transform(y_pred_neutro_labels)

# KNN التقليدي
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_c_tr, y_tr)
y_pred_classic = knn.predict(X_c_te)


# ============================================================
# 3. حساب المقاييس
# ============================================================

def get_metrics(y_true, y_pred, name):
    return {
        "النموذج":    name,
        "Accuracy":   round(accuracy_score(y_true, y_pred)  * 100, 2),
        "Precision":  round(precision_score(y_true, y_pred,
                            zero_division=0) * 100, 2),
        "Recall":     round(recall_score(y_true, y_pred,
                            zero_division=0) * 100, 2),
        "F1-Score":   round(f1_score(y_true, y_pred,
                            zero_division=0) * 100, 2),
    }

metrics_neutro  = get_metrics(y_te, y_pred_neutro,  "N-KNN (مشروعك)")
metrics_classic = get_metrics(y_te, y_pred_classic, "KNN التقليدي")

df_compare = pd.DataFrame([metrics_neutro, metrics_classic])
df_compare.to_csv("../data/processed/comparison.csv", index=False)

print("\n📊 جدول المقارنة:\n")
print(df_compare.to_string(index=False))


# ============================================================
# 4. الرسوم البيانية
# ============================================================

os.makedirs("../results/figures", exist_ok=True)

# --- رسم 1: مقارنة المقاييس (Bar Chart) ---
fig, ax = plt.subplots(figsize=(10, 6))

metrics_names = ["Accuracy", "Precision", "Recall", "F1-Score"]
vals_neutro   = [metrics_neutro[m]  for m in metrics_names]
vals_classic  = [metrics_classic[m] for m in metrics_names]

x      = np.arange(len(metrics_names))
width  = 0.35

bars1 = ax.bar(x - width/2, vals_neutro,  width,
               label="N-KNN (Your Model)", color="#2196F3", alpha=0.85)
bars2 = ax.bar(x + width/2, vals_classic, width,
               label="Classic KNN",        color="#FF5722", alpha=0.85)

ax.set_ylim(0, 115)
ax.set_ylabel("Score (%)", fontsize=12)
ax.set_title("N-KNN vs Classic KNN — Performance Comparison",
             fontsize=14, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(metrics_names, fontsize=11)
ax.legend(fontsize=11)

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 1,
            f"{bar.get_height():.1f}%",
            ha="center", va="bottom", fontsize=9, color="#1565C0")
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 1,
            f"{bar.get_height():.1f}%",
            ha="center", va="bottom", fontsize=9, color="#BF360C")

ax.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("../results/figures/comparison_bar.png", dpi=150)
plt.close()
print("\n✅ تم حفظ: results/figures/comparison_bar.png")


# --- رسم 2: Confusion Matrices جنب بعض ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, y_pred, title, color in zip(
    axes,
    [y_pred_neutro, y_pred_classic],
    ["N-KNN (Your Model)", "Classic KNN"],
    ["Blues", "Oranges"]
):
    cm = confusion_matrix(y_te, y_pred)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=le.classes_
    )
    disp.plot(ax=ax, colorbar=False, cmap=color)
    ax.set_title(title, fontsize=13, fontweight="bold")

plt.suptitle("Confusion Matrix Comparison", fontsize=15, fontweight="bold")
plt.tight_layout()
plt.savefig("../results/figures/confusion_matrices.png", dpi=150)
plt.close()
print("✅ تم حفظ: results/figures/confusion_matrices.png")


# --- رسم 3: توزيع قيمة I للطلاب المحذّرين vs الطبيعيين ---
df_results = nknn.predict_detailed(X_n_te, list(ids_te))
df_results["actual"] = le.inverse_transform(y_te)

fig, ax = plt.subplots(figsize=(9, 5))

warned     = df_results[df_results["warning"] == True]["I"]
not_warned = df_results[df_results["warning"] == False]["I"]

ax.hist(not_warned, bins=12, alpha=0.7,
        color="#4CAF50", label="Normal Students")
ax.hist(warned,     bins=8,  alpha=0.8,
        color="#F44336", label="Warning Students (High I)")

ax.axvline(x=0.35, color="black", linestyle="--",
           linewidth=1.5, label="Warning Threshold (I = 0.35)")
ax.set_xlabel("Indeterminacy Value (I)", fontsize=12)
ax.set_ylabel("Number of Students",     fontsize=12)
ax.set_title("Distribution of Indeterminacy (I) Values",
             fontsize=13, fontweight="bold")
ax.legend(fontsize=11)
ax.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig("../results/figures/indeterminacy_distribution.png", dpi=150)
plt.close()
print("✅ تم حفظ: results/figures/indeterminacy_distribution.png")

print("\n🎉 اكتملت المقارنة! افتح مجلد results/figures لترى الرسوم البيانية")