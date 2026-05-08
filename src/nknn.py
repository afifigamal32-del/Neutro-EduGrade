import numpy as np
import pandas as pd
from collections import Counter


# ============================================================
# 1. دالة المسافة النيتروسوفيكية الإقليدية
# ============================================================

def neutrosophic_distance(a: np.ndarray, b: np.ndarray) -> float:
    """
    المسافة الإقليدية النيتروسوفيكية بين طالبين.
    a, b: مصفوفات [T, I, F]

    d = sqrt( (1/3) * ( (Ta-Tb)² + (Ia-Ib)² + (Fa-Fb)² ) )
    """
    return float(np.sqrt(np.sum(np.square(a - b)) / 3))


# ============================================================
# 2. كلاس N-KNN الكامل
# ============================================================

class NeutrosophicKNN:
    """
    Neutrosophic K-Nearest Neighbors Classifier
    -------------------------------------------
    بيختلف عن KNN العادي في:
      1. المدخلات: ثلاثية (T, I, F) بدل رقم واحد
      2. المسافة: Neutrosophic Euclidean Distance
      3. القرار: مرجّح بعامل اليقين (1 - I) لكل جار
    """

    def __init__(self, k: int = 5):
        self.k = k
        self.X_train = None
        self.y_train = None

    # ----------------------------------------------------------
    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """تخزين بيانات التدريب"""
        self.X_train = np.array(X_train)
        self.y_train = np.array(y_train)
        print(f"✅ تم تدريب النموذج على {len(X_train)} طالب | K = {self.k}")

    # ----------------------------------------------------------
    def _predict_one(self, x: np.ndarray) -> dict:
        """
        التنبؤ بحالة طالب واحد.
        يرجع dict يحتوي على:
          - prediction : القرار النهائي (Pass/Fail)
          - confidence : درجة الثقة في القرار
          - avg_I      : متوسط عدم اليقين للجيران
          - warning    : تحذير لو avg_I مرتفع
        """
        # 1. حساب المسافة مع كل طلاب التدريب
        distances = np.array([
            neutrosophic_distance(x, x_train)
            for x_train in self.X_train
        ])

        # 2. أقرب K جيران
        k_indices = np.argsort(distances)[:self.k]
        k_distances = distances[k_indices]
        k_labels = self.y_train[k_indices]
        k_I_values = self.X_train[k_indices, 1]  # عمود I للجيران

        # 3. أوزان مرجّحة بـ (1 - I) — الجار الواثق يؤثر أكتر
        weights = 1 - k_I_values
        weights = np.clip(weights, 0.01, 1)  # تجنب الصفر

        # 4. حساب الأصوات المرجّحة
        weighted_votes = {}
        for label, weight in zip(k_labels, weights):
            weighted_votes[label] = weighted_votes.get(label, 0) + weight

        # 5. القرار النهائي
        prediction = max(weighted_votes, key=weighted_votes.get)
        total_weight = sum(weighted_votes.values())
        confidence = round(weighted_votes[prediction] / total_weight, 4)

        # 6. متوسط I للجيران
        avg_I = round(float(np.mean(k_I_values)), 4)

        # 7. تحذير لو عدم اليقين مرتفع
        warning = avg_I > 0.35

        return {
            "prediction": prediction,
            "confidence": confidence,
            "avg_I": avg_I,
            "warning": warning
        }

    # ----------------------------------------------------------
    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """التنبؤ لمجموعة طلاب — يرجع array من Labels فقط"""
        return np.array([self._predict_one(x)["prediction"]
                         for x in X_test])

    # ----------------------------------------------------------
    def predict_detailed(self, X_test: np.ndarray,
                          student_ids: list = None) -> pd.DataFrame:
        """
        التنبؤ المفصّل — يرجع DataFrame كامل بكل التفاصيل
        مفيد جداً لعرض النتائج في كتاب التخرج
        """
        results = []
        for i, x in enumerate(X_test):
            result = self._predict_one(x)
            result["T"] = round(x[0], 4)
            result["I"] = round(x[1], 4)
            result["F"] = round(x[2], 4)
            if student_ids is not None:
                result["student_id"] = student_ids[i]
            results.append(result)

        df = pd.DataFrame(results)

        # ترتيب الأعمدة
        cols = ["student_id", "T", "I", "F",
                "prediction", "confidence", "avg_I", "warning"] \
               if student_ids is not None else \
               ["T", "I", "F", "prediction",
                "confidence", "avg_I", "warning"]

        return df[cols]


# ============================================================
# 3. تشغيل تجريبي
# ============================================================

if __name__ == "__main__":
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report
    from neutrosophic import neutrosophicate

    # --- تحميل البيانات ---
    df_raw = pd.read_csv("../data/raw/students.csv")
    df = neutrosophicate(df_raw)

    X = df[["T", "I", "F"]].values
    y = df["label"].values
    ids = df["student_id"].values

    # --- تقسيم البيانات ---
    X_train, X_test, y_train, y_test, ids_train, ids_test = \
        train_test_split(X, y, ids, test_size=0.2, random_state=42)

    print("=" * 60)
    print("🧠 تدريب نموذج N-KNN")
    print("=" * 60)

    model = NeutrosophicKNN(k=5)
    model.fit(X_train, y_train)

    # --- التنبؤ ---
    y_pred = model.predict(X_test)

    # --- دقة النموذج ---
    acc = accuracy_score(y_test, y_pred)
    print(f"\n🎯 دقة النموذج: {acc * 100:.2f}%\n")
    print(classification_report(y_test, y_pred))

    # --- النتائج المفصّلة ---
    df_results = model.predict_detailed(X_test, list(ids_test))
    df_results["actual"] = y_test

    print("=" * 60)
    print("⚠️  الحالات التي أطلق عليها النظام تحذير (Warning):")
    print("=" * 60)
    warnings = df_results[df_results["warning"] == True]
    print(warnings[["student_id", "T", "I", "F",
                     "prediction", "actual", "confidence"]].to_string())

    # حفظ النتائج
    df_results.to_csv("../data/processed/nknn_results.csv", index=False)
    print("\n✅ تم حفظ النتائج في data/processed/nknn_results.csv")