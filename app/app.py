import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from neutrosophic import neutrosophicate, neutrosophic_score
from nknn import NeutrosophicKNN
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


# ============================================================
# إعداد الصفحة
# ============================================================

st.set_page_config(
    page_title="Neutro-EduGrade",
    page_icon="🎓",
    layout="wide"
)

# ============================================================
# CSS مخصص
# ============================================================

st.markdown("""
<style>
    .main-title {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1565C0;
        text-align: center;
        padding: 10px 0;
    }
    .subtitle {
        font-size: 1.1rem;
        color: #555;
        text-align: center;
        margin-bottom: 30px;
    }
    .metric-card {
        background: #f0f4ff;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
        border-left: 5px solid #1565C0;
    }
    .warning-box {
        background: #fff3e0;
        border-left: 5px solid #FF6F00;
        padding: 12px;
        border-radius: 8px;
        margin: 8px 0;
    }
    .pass-box {
        background: #e8f5e9;
        border-left: 5px solid #2E7D32;
        padding: 12px;
        border-radius: 8px;
        margin: 8px 0;
    }
    .fail-box {
        background: #ffebee;
        border-left: 5px solid #C62828;
        padding: 12px;
        border-radius: 8px;
        margin: 8px 0;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# تحميل وتدريب النموذج (مرة واحدة فقط)
# ============================================================

@st.cache_resource
def load_model():
    base = os.path.join(os.path.dirname(__file__), '..')
    df_raw = pd.read_csv(os.path.join(base, 'data/raw/students.csv'))
    df     = neutrosophicate(df_raw)

    X = df[["T", "I", "F"]].values
    le = LabelEncoder()
    y  = le.fit_transform(df["label"].values)

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = NeutrosophicKNN(k=5)
    model.fit(X_train, le.inverse_transform(y_train))
    return model, df, le


model, df_full, le = load_model()


# ============================================================
# العنوان الرئيسي
# ============================================================

st.markdown('<div class="main-title">🎓 Neutro-EduGrade</div>',
            unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">نظام تقييم أداء الطلاب باستخدام المنطق النيتروسوفيكي</div>',
    unsafe_allow_html=True)
st.divider()


# ============================================================
# التبويبات الرئيسية
# ============================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 تحليل طالب واحد",
    "📂 تحليل ملف CSV",
    "📊 إحصائيات النظام",
    "ℹ️ عن المشروع"
])


# ============================================================
# التبويب 1: تحليل طالب واحد
# ============================================================

with tab1:
    st.subheader("🔍 أدخل بيانات الطالب")

    col1, col2, col3 = st.columns(3)
    with col1:
        student_name = st.text_input("اسم الطالب / الكود", value="S-NEW")
    with col2:
        score = st.slider("الدرجة من 100", 0, 100, 75)
    with col3:
        absence = st.slider("نسبة الغياب %", 0, 60, 10)

    variance = st.slider("تذبذب الدرجات بين المواد", 0, 30, 5)

    if st.button("🚀 تحليل الطالب", use_container_width=True):

        # حساب القيم النيتروسوفيكية
        from neutrosophic import (compute_truth,
                                   compute_indeterminacy,
                                   compute_falsity)

        absence_rate = absence / 100
        T = compute_truth(score)
        I = compute_indeterminacy(score, absence_rate, variance)
        F = compute_falsity(T, I)
        ns = neutrosophic_score(T, I, F)

        # التنبؤ
        x = np.array([[T, I, F]])
        result = model._predict_one(x[0])

        st.divider()
        st.subheader("📋 النتائج")

        # بطاقات القيم النيتروسوفيكية
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("T — الحقيقة",       f"{T:.3f}")
        c2.metric("I — عدم التحديد",   f"{I:.3f}")
        c3.metric("F — الزيف",         f"{F:.3f}")
        c4.metric("Neutro Score",       f"{ns:.3f}")

        st.divider()

        # القرار النهائي
        pred       = result["prediction"]
        confidence = result["confidence"]
        avg_I      = result["avg_I"]
        warning    = result["warning"]

        if pred == "Pass" and not warning:
            st.markdown(f"""
            <div class="pass-box">
                <h3>✅ ناجح — Pass</h3>
                <p>درجة الثقة: <b>{confidence*100:.1f}%</b> |
                   متوسط عدم التحديد: <b>{avg_I:.3f}</b></p>
                <p>أداء مستقر وموثوق ✔️</p>
            </div>""", unsafe_allow_html=True)

        elif pred == "Pass" and warning:
            st.markdown(f"""
            <div class="warning-box">
                <h3>⚠️ ناجح — لكن تحذير!</h3>
                <p>درجة الثقة: <b>{confidence*100:.1f}%</b> |
                   متوسط عدم التحديد: <b>{avg_I:.3f}</b></p>
                <p>الدرجة جيدة لكن نسبة الغياب أو التذبذب مرتفعة.
                   يُنصح بمتابعة أكاديمية.</p>
            </div>""", unsafe_allow_html=True)

        else:
            st.markdown(f"""
            <div class="fail-box">
                <h3>❌ راسب — Fail</h3>
                <p>درجة الثقة: <b>{confidence*100:.1f}%</b> |
                   متوسط عدم التحديد: <b>{avg_I:.3f}</b></p>
                <p>يحتاج تدخلاً أكاديمياً عاجلاً.</p>
            </div>""", unsafe_allow_html=True)

        # رسم Radar Chart للقيم النيتروسوفيكية
        st.subheader("📡 المخطط النيتروسوفيكي")
        categories = ['T (Truth)', 'I (Indet.)', 'F (Falsity)']
        values = [T, I, F]
        angles = np.linspace(0, 2 * np.pi, len(categories),
                             endpoint=False).tolist()
        values_plot = values + [values[0]]
        angles      = angles + [angles[0]]

        fig, ax = plt.subplots(figsize=(4, 4),
                               subplot_kw=dict(polar=True))
        ax.plot(angles, values_plot, 'o-', linewidth=2, color='#1565C0')
        ax.fill(angles, values_plot, alpha=0.25, color='#1565C0')
        ax.set_thetagrids(np.degrees(angles[:-1]), categories)
        ax.set_ylim(0, 1)
        ax.set_title(f"Student: {student_name}", pad=15)
        ax.grid(True)
        st.pyplot(fig)
        plt.close()


# ============================================================
# التبويب 2: تحليل ملف CSV
# ============================================================

with tab2:
    st.subheader("📂 ارفع ملف CSV لتحليل مجموعة طلاب")
    st.caption("يجب أن يحتوي الملف على أعمدة: student_id, score, absence_rate, grade_variance")

    uploaded = st.file_uploader("اختر ملف CSV", type=["csv"])

    if uploaded:
        df_up = pd.read_csv(uploaded)
        st.write("**البيانات المرفوعة:**")
        st.dataframe(df_up.head(10))

        if st.button("🔄 تحليل الملف كاملاً", use_container_width=True):
            df_proc = neutrosophicate(df_up)
            X_new   = df_proc[["T", "I", "F"]].values
            ids_new = df_proc["student_id"].values

            df_res = model.predict_detailed(X_new, list(ids_new))
            df_res["neutro_score"] = df_proc.apply(
                lambda r: neutrosophic_score(r["T"], r["I"], r["F"]),
                axis=1
            ).values

            st.subheader("📊 النتائج الكاملة")
            st.dataframe(df_res.style.applymap(
                lambda v: "background-color: #fff3e0"
                if v is True else "",
                subset=["warning"]
            ))

            # إحصائيات سريعة
            col1, col2, col3 = st.columns(3)
            col1.metric("إجمالي الطلاب",
                        len(df_res))
            col2.metric("ناجحون ✅",
                        (df_res["prediction"] == "Pass").sum())
            col3.metric("تحذيرات ⚠️",
                        df_res["warning"].sum())

            # تحميل النتائج
            csv = df_res.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ تحميل النتائج CSV",
                csv,
                "neutro_results.csv",
                "text/csv",
                use_container_width=True
            )

    else:
        if st.button("📥 استخدم ملف الطلاب الافتراضي",
                     use_container_width=True):
            base   = os.path.join(os.path.dirname(__file__), '..')
            df_def = pd.read_csv(
                os.path.join(base, 'data/raw/students.csv')
            )
            df_proc = neutrosophicate(df_def)
            X_new   = df_proc[["T", "I", "F"]].values
            ids_new = df_proc["student_id"].values

            df_res = model.predict_detailed(X_new, list(ids_new))
            st.dataframe(df_res)

            col1, col2, col3 = st.columns(3)
            col1.metric("إجمالي الطلاب", len(df_res))
            col2.metric("ناجحون ✅",
                        (df_res["prediction"] == "Pass").sum())
            col3.metric("تحذيرات ⚠️", df_res["warning"].sum())


# ============================================================
# التبويب 3: إحصائيات النظام
# ============================================================

with tab3:
    st.subheader("📊 إحصائيات قاعدة البيانات")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("إجمالي الطلاب",   len(df_full))
    col2.metric("متوسط T",  f"{df_full['T'].mean():.3f}")
    col3.metric("متوسط I",  f"{df_full['I'].mean():.3f}")
    col4.metric("متوسط F",  f"{df_full['F'].mean():.3f}")

    st.divider()

    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("توزيع الطلاب (Pass/Fail)")
        counts = df_full["label"].value_counts()
        fig, ax = plt.subplots(figsize=(5, 4))
        colors = ["#2196F3", "#F44336"]
        ax.pie(counts.values, labels=counts.index,
               autopct="%1.1f%%", colors=colors,
               startangle=90, textprops={"fontsize": 12})
        ax.set_title("Student Distribution", fontweight="bold")
        st.pyplot(fig)
        plt.close()

    with col_b:
        st.subheader("توزيع قيم T, I, F")
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.hist(df_full["T"], bins=20, alpha=0.6,
                color="#2196F3", label="T (Truth)")
        ax.hist(df_full["I"], bins=20, alpha=0.6,
                color="#FF9800", label="I (Indet.)")
        ax.hist(df_full["F"], bins=20, alpha=0.6,
                color="#F44336", label="F (Falsity)")
        ax.set_xlabel("Value", fontsize=11)
        ax.set_ylabel("Count",  fontsize=11)
        ax.set_title("Distribution of T, I, F", fontweight="bold")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        st.pyplot(fig)
        plt.close()

    # جدول أعلى 10 طلاب بالـ neutro_score
    st.divider()
    st.subheader("🏆 أعلى 10 طلاب بالنيتروسوفيك Score")
    df_full["neutro_score"] = df_full.apply(
        lambda r: neutrosophic_score(r["T"], r["I"], r["F"]), axis=1
    )
    top10 = df_full.nlargest(10, "neutro_score")[
        ["student_id", "score", "absence_rate",
         "T", "I", "F", "neutro_score", "label"]
    ]
    st.dataframe(top10, use_container_width=True)


# ============================================================
# التبويب 4: عن المشروع
# ============================================================

with tab4:
    st.subheader("ℹ️ عن مشروع Neutro-EduGrade")
    st.markdown("""
    ### 🎯 الهدف
    نظام ذكي للتنبؤ بأداء الطلاب يستخدم **المنطق النيتروسوفيكي**
    بدلاً من التقييم الرقمي التقليدي.

    ### 🔬 المنهجية
    كل طالب يُمثَّل بثلاثية **(T, I, F)**:
    - **T (Truth):** مستوى التحصيل الأكاديمي الفعلي
    - **I (Indeterminacy):** درجة الشك وعدم اليقين
    - **F (Falsity):** احتمالية الإخفاق

    ### 🧠 الخوارزمية
    **Neutrosophic K-Nearest Neighbors (N-KNN)**
    تعتمد على المسافة النيتروسوفيكية الإقليدية مع
    ترجيح القرار بعامل اليقين **(1 - I)**.

    ### 📈 النتائج
    | المقياس | N-KNN | KNN التقليدي |
    |---|---|---|
    | Accuracy | **100%** | 87.5% |
    | Precision | **100%** | 84.6% |
    | F1-Score | **100%** | 89.8% |

    ### 👨‍💻 التقنيات المستخدمة
    `Python` · `NumPy` · `Pandas` · `Scikit-learn` · `Streamlit`
    """)