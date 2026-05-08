import pandas as pd
import numpy as np


# ============================================================
# 1. دوال حساب القيم النيتروسوفيكية (T, I, F) لكل طالب
# ============================================================

def compute_truth(score: float) -> float:
    """
    T (Truth): يمثل مستوى التحصيل الأكاديمي الفعلي.
    ببساطة: الدرجة مقسومة على 100.
    """
    return round(np.clip(score / 100, 0, 1), 4)


def compute_indeterminacy(score: float,
                           absence_rate: float,
                           grade_variance: float) -> float:
    """
    I (Indeterminacy): يمثل درجة الشك وعدم اليقين.
    كلما زاد الغياب وتذبذب الدرجات، زاد الشك.

    المعادلة:
      - عامل الغياب:    absence_rate مباشرة
      - عامل التذبذب:   grade_variance مُعيَّر على 30 (أقصى قيمة)
      - عامل التناقض:   يرتفع لو الدرجة عالية والغياب عالي (حالة سارة)

    النتيجة: متوسط مرجّح للعوامل الثلاثة
    """
    absence_factor   = absence_rate
    variance_factor  = np.clip(grade_variance / 30, 0, 1)
    
    # التناقض: طالب درجته فوق 70 لكن غيابه فوق 30%
    contradiction    = 1.0 if (score > 70 and absence_rate > 0.30) else 0.0

    I = (0.5 * absence_factor +
         0.3 * variance_factor +
         0.2 * contradiction)

    return round(np.clip(I, 0, 1), 4)


def compute_falsity(T: float, I: float) -> float:
    """
    F (Falsity): يمثل احتمالية الإخفاق.
    المعادلة البسيطة: F = 1 - T - (I * 0.5)
    مع ضمان أن F لا تقل عن 0.
    """
    F = 1 - T - (I * 0.5)
    return round(np.clip(F, 0, 1), 4)


# ============================================================
# 2. الدالة الرئيسية: تحويل DataFrame كامل
# ============================================================

def neutrosophicate(df: pd.DataFrame) -> pd.DataFrame:
    """
    تأخذ DataFrame يحتوي على:
        - score          (الدرجة من 100)
        - absence_rate   (نسبة الغياب 0-1)
        - grade_variance (تذبذب الدرجات)

    وترجع DataFrame جديد مضاف إليه أعمدة: T, I, F
    """
    df = df.copy()

    df["T"] = df.apply(
        lambda row: compute_truth(row["score"]), axis=1
    )
    df["I"] = df.apply(
        lambda row: compute_indeterminacy(
            row["score"], row["absence_rate"], row["grade_variance"]
        ), axis=1
    )
    df["F"] = df.apply(
        lambda row: compute_falsity(row["T"], row["I"]), axis=1
    )

    return df


# ============================================================
# 3. دالة حساب الدرجة النيتروسوفيكية النهائية (Ranking Score)
# ============================================================

def neutrosophic_score(T: float, I: float, F: float) -> float:
    """
    معادلة الترتيب النهائي:
    Score = (T + (1 - I) + (1 - F)) / 3

    طالب I عنده منخفضة = ترتيبه أدق وأعلى
    """
    return round((T + (1 - I) + (1 - F)) / 3, 4)


# ============================================================
# 4. تشغيل تجريبي عند تشغيل الملف مباشرة
# ============================================================

if __name__ == "__main__":

    df_raw = pd.read_csv("data/raw/students.csv")

    print("=" * 60)
    print("🔄 تحويل البيانات إلى قيم نيتروسوفيكية...")
    print("=" * 60)

    df_neutro = neutrosophicate(df_raw)

    # إضافة عمود الدرجة النهائية للترتيب
    df_neutro["neutro_score"] = df_neutro.apply(
        lambda row: neutrosophic_score(row["T"], row["I"], row["F"]),
        axis=1
    )

    # حفظ البيانات المعالجة
    df_neutro.to_csv("data/processed/students_neutro.csv", index=False)

    # ============================================================
    # عرض النتائج
    # ============================================================
    print("\n📊 أول 5 طلاب بعد التحويل:\n")
    print(df_neutro[["student_id", "score", "absence_rate",
                      "T", "I", "F", "neutro_score", "label"]].head(5).to_string())

    print("\n" + "=" * 60)
    print("🔍 حالات خاصة: طلاب درجاتهم عالية لكن غيابهم كثير")
    print("=" * 60)
    special = df_neutro[(df_neutro["score"] > 70) &
                        (df_neutro["absence_rate"] > 0.30)]
    print(special[["student_id", "score", "absence_rate",
                   "T", "I", "F", "label"]].to_string())

    print("\n" + "=" * 60)
    print("📈 إحصائيات عامة للقيم النيتروسوفيكية:")
    print("=" * 60)
    print(df_neutro[["T", "I", "F", "neutro_score"]].describe().round(3))