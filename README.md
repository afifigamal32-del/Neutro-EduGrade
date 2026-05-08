# 🎓 Neutro-EduGrade
### نظام تقييم أداء الطلاب باستخدام المنطق النيتروسوفيكي

![Python](https://img.shields.io/badge/Python-3.13-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 نظرة عامة

**Neutro-EduGrade** هو نظام ذكي للتنبؤ بالأداء الأكاديمي للطلاب،
يتجاوز حدود التقييم الرقمي التقليدي من خلال دمج
**المنطق النيتروسوفيكي (Neutrosophic Logic)**
مع خوارزميات التعلم الآلي.

بدلاً من تقييم الطالب برقم واحد، يمثّله النظام بثلاثية:

| الرمز | الاسم | المعنى |
|---|---|---|
| **T** | Truth | مستوى التحصيل الأكاديمي الفعلي |
| **I** | Indeterminacy | درجة الشك وعدم اليقين |
| **F** | Falsity | احتمالية الإخفاق أو الرسوب |

---

## ⚙️ التثبيت والتشغيل

### 1. تثبيت المكتبات
```bash
pip install -r requirement.txt
```

### 2. توليد البيانات
```bash
python data/generate_dataset.py
```

### 3. تشغيل النموذج
```bash
python src/nknn.py
```

### 4. تشغيل المقارنة
```bash
python src/evaluation.py
```

### 5. تشغيل الواجهة
```bash
cd app
streamlit run app.py
```

---

## 🧠 الخوارزمية: N-KNN

### معادلة المسافة النيتروسوفيكية

$$d(A,B) = \sqrt{\frac{1}{3}\left[(T_A-T_B)^2 + (I_A-I_B)^2 + (F_A-F_B)^2\right]}$$

### معادلة الترتيب النهائي

$$Score = \frac{T + (1-I) + (1-F)}{3}$$

---

## 📊 النتائج

| المقياس | N-KNN | KNN التقليدي |
|---|---|---|
| **Accuracy** | **100%** | 87.5% |
| **Precision** | **100%** | 84.6% |
| **Recall** | **100%** | 95.7% |
| **F1-Score** | **100%** | 89.8% |

> 💡 اكتشف N-KNN طلاباً في خطر كان KNN التقليدي يصنفهم ناجحين!

---

## 🖥️ واجهة المستخدم

- 🔍 تحليل طالب واحد مع Radar Chart
- 📂 تحليل ملف CSV كامل
- 📊 إحصائيات وأعلى 10 طلاب
- ℹ️ شرح المنهجية والنتائج

---

## 📚 المراجع

- Smarandache, F. (1998). *A Unifying Field in Logics: Neutrosophic Logic.*
- Romero, C., & Ventura, S. (2010). *Educational Data Mining: A Review.*
- Wang, H. et al. (2010). *Single Valued Neutrosophic Sets.*

---

## 👨‍💻 فريق العمل
**الطالب:** جمال محمد عفيفي

**الطالب:** أحمد حسني مسعد

**الطالبه:** أيه ابراهيم الفار

**الطالبه:** ربي محمد محمود

**إشراف:** د. أحمد سلامه

**الجامعة:** بورسعيد | **الكلية:** العلوم | **العام:** 2025-2026
