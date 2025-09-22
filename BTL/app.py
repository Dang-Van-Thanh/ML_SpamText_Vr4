# app.py
import re
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import joblib
from collections import Counter
from sklearn import tree
from sklearn.metrics import roc_curve, auc
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler

sns.set_style("whitegrid")

# ----------------------
# Utility & preprocessing
# ----------------------
def clean_text(s):
    if not isinstance(s, str):
        return ""
    s = s.lower()
    s = re.sub(r"http\S+|www\S+|https\S+", " ", s)     # URL
    s = re.sub(r"\S+@\S+", " ", s)                     # Email
    s = re.sub(r"\+?\d[\d\s\-]{5,}\d", " ", s)         # Phone numbers
    s = re.sub(r"[^a-z0-9\s]", " ", s)                 # Special chars
    s = re.sub(r"\s+", " ", s).strip()
    return s

@st.cache_data
def load_and_prepare(path):
    df = pd.read_csv(path, encoding="utf-8")
    if 'sms' not in df.columns and 'message' in df.columns:
        df = df.rename(columns={'message': 'sms'})
    df['text'] = df['sms'].astype(str)
    df['text_clean'] = df['text'].apply(clean_text)
    df['len_char'] = df['text'].apply(lambda x: len(str(x)))
    df['len_word'] = df['text'].apply(lambda x: len(str(x).split()))
    df['has_number'] = df['text'].str.contains(r"\d").astype(int)
    df['has_special'] = df['text'].str.contains(r"[^a-zA-Z0-9\s]").astype(int)
    return df

# ----------------------
# EDA
# ----------------------
def exploratory_data_analysis_streamlit(df):
    st.subheader("📊 Phân bố nhãn (Count & Percent)")
    label_counts = df['label'].value_counts().sort_index()
    label_percent = (label_counts / label_counts.sum() * 100).round(2)
    label_df = pd.DataFrame({
        "Label": label_counts.index.astype(str),
        "Count": label_counts.values,
        "Percent (%)": label_percent.values
    }).set_index("Label")
    st.table(label_df)

    st.subheader("🔎 Cấu trúc dữ liệu & vài dòng đầu")
    st.write(df.dtypes)
    st.dataframe(df.head())

    fig, ax = plt.subplots(figsize=(4,3))
    sns.barplot(x=label_counts.index.astype(str), y=label_counts.values, palette="viridis", ax=ax)
    ax.set_title("Số lượng theo nhãn")
    st.pyplot(fig)

    fig2, ax2 = plt.subplots(figsize=(4,3))
    colors = ["#4CAF50", "#F44336"] if len(label_percent) == 2 else None
    ax2.pie(label_percent.values, labels=label_percent.index.astype(str),
            autopct='%1.1f%%', startangle=90, colors=colors)
    ax2.axis('equal')
    st.pyplot(fig2)

    st.subheader("📈 Phân phối độ dài tin nhắn")
    df['msg_len'] = df['text'].apply(len)
    fig3, ax3 = plt.subplots(figsize=(5,3))
    sns.histplot(df['msg_len'], bins=50, kde=True, ax=ax3)
    st.pyplot(fig3)

    st.subheader("📦 Boxplot độ dài theo nhãn")
    fig4, ax4 = plt.subplots(figsize=(5,3))
    sns.boxplot(x='label', y='msg_len', data=df, palette="Set2", ax=ax4)
    st.pyplot(fig4)

    st.subheader("🔤 Top 20 từ phổ biến của Ham (0) và Spam (1)")
    ham_words = " ".join(df[df['label'] == 0]['text_clean'].astype(str)).split()
    spam_words = " ".join(df[df['label'] == 1]['text_clean'].astype(str)).split()
    ham_counts = Counter(ham_words).most_common(20)
    spam_counts = Counter(spam_words).most_common(20)

    fig5, (ax1, ax2) = plt.subplots(1, 2, figsize=(14,6))
    if ham_counts:
        words_ham, counts_ham = zip(*ham_counts)
        sns.barplot(x=list(counts_ham), y=list(words_ham), palette="Blues_r", ax=ax1)
        ax1.set_title("Top 20 từ - Ham (0)")
    if spam_counts:
        words_spam, counts_spam = zip(*spam_counts)
        sns.barplot(x=list(counts_spam), y=list(words_spam), palette="Reds_r", ax=ax2)
        ax2.set_title("Top 20 từ - Spam (1)")
    st.pyplot(fig5)

    st.subheader("🔎 Tỷ lệ chứa số / ký tự đặc biệt theo nhãn")
    st.write(df.groupby('label')[['has_number', 'has_special']].mean().round(4))

    st.subheader("📑 Báo cáo EDA (tóm tắt)")
    report = []
    if label_percent.min() < 30:
        report.append("⚠️ Dữ liệu bị mất cân bằng nhãn, cân nhắc oversampling/undersampling.")
    else:
        report.append("✅ Dữ liệu phân bố khá cân bằng.")
    report.append("📈 Tin nhắn thường ngắn (<200 ký tự).")
    report.append("📦 Spam có xu hướng dài hơn ham.")
    report.append("🔎 Spam chứa nhiều số/ký tự đặc biệt hơn ham.")
    for r in report:
        st.markdown("- " + r)

# ----------------------
# Vector hóa
# ----------------------
def get_features(df, method="TF-IDF"):
    texts = df['text_clean'].tolist()
    if method == "BoW":
        vectorizer = CountVectorizer(stop_words="english", min_df=2, max_df=0.9, ngram_range=(1,2))
        X = vectorizer.fit_transform(texts)
        return X, vectorizer
    elif method == "TF-IDF":
        vectorizer = TfidfVectorizer(stop_words="english", min_df=2, max_df=0.9, ngram_range=(1,2))
        X = vectorizer.fit_transform(texts)
        return X, vectorizer
    else:
        raise ValueError("Phương pháp không hợp lệ")

# ----------------------
# Train & evaluate
# ----------------------
def train_and_evaluate(models_dict, X_train, X_test, y_train, y_test, balance_option=None):
    if balance_option == "Oversampling":
        ros = RandomOverSampler(random_state=42)
        X_train, y_train = ros.fit_resample(X_train, y_train)
    elif balance_option == "Undersampling":
        rus = RandomUnderSampler(random_state=42)
        X_train, y_train = rus.fit_resample(X_train, y_train)
    elif balance_option == "SMOTE":
        try:
            if hasattr(X_train, "toarray"):
                X_dense = X_train.toarray()
            else:
                X_dense = X_train
            smote = SMOTE(random_state=42)
            X_train, y_train = smote.fit_resample(X_dense, y_train)
        except Exception as e:
            print("SMOTE failed:", e)

    results = []
    cms = {}
    fitted_models = {}

    for name, model in models_dict.items():
        try:
            model.fit(X_train, y_train)
        except Exception:
            if hasattr(X_train, "toarray"):
                model.fit(X_train.toarray(), y_train)
            else:
                model.fit(X_train, y_train)

        try:
            y_pred = model.predict(X_test)
        except Exception:
            y_pred = model.predict(X_test.toarray() if hasattr(X_test, "toarray") else X_test)

        # ROC-AUC
        try:
            if hasattr(model, "predict_proba"):
                y_proba = model.predict_proba(X_test)[:, 1]
            elif hasattr(model, "decision_function"):
                y_proba = model.decision_function(X_test)
            else:
                y_proba = None
        except Exception:
            y_proba = None

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = auc(*roc_curve(y_test, y_proba)[0:2]) if y_proba is not None else None

        results.append({
            "Mô hình": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-score": f1,
            "ROC-AUC": roc_auc
        })
        cms[name] = confusion_matrix(y_test, y_pred)
        fitted_models[name] = model

    return pd.DataFrame(results), cms, fitted_models

# ----------------------
# Main app
# ----------------------
st.set_page_config(page_title="Spam SMS Detector", layout="centered")
st.title("📩 Spam SMS Detector (BoW & TF-IDF)")

file_path = st.sidebar.text_input("Đường dẫn file CSV:", "BTL/data/train.csv")
if not file_path:
    st.warning("Hãy nhập đường dẫn file CSV chứa dữ liệu (cột 'sms' & 'label').")
    st.stop()

df = load_and_prepare(file_path)

st.sidebar.subheader("📌 Các phương pháp vector hóa")
vector_methods = st.sidebar.multiselect(
    "Phương pháp:",
    ["BoW", "TF-IDF"],
    default=["TF-IDF"]
)
if not vector_methods:
    st.sidebar.warning("Vui lòng chọn ít nhất một phương pháp vector hóa.")
    st.stop()

st.sidebar.subheader("⚖️ Xử lý mất cân bằng dữ liệu")
balance_option = st.sidebar.selectbox(
    "Chọn phương pháp:",
    ["Không xử lý", "SMOTE", "Oversampling", "Undersampling"],
    index=0
)
balance_option = None if balance_option == "Không xử lý" else balance_option

models_master = {
    "KNN (k=5)": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    "Naive Bayes": MultinomialNB(),
    "Decision Tree": DecisionTreeClassifier(random_state=42)
}

results_list = []
best_models_info = {}

progress = st.sidebar.progress(0)
total = len(vector_methods)
for i, vector_method in enumerate(vector_methods, start=1):
    st.sidebar.write(f"Đang chạy: {vector_method} ({i}/{total})")
    X, vectorizer_obj = get_features(df, method=vector_method)
    y = df['label'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    results_df, cms, fitted_models = train_and_evaluate(
        models_master, X_train, X_test, y_train, y_test, balance_option
    )
    results_df["Vectorizer"] = vector_method
    results_list.append(results_df)

    best_row = results_df.sort_values(by="F1-score", ascending=False).iloc[0]
    best_model_name = best_row["Mô hình"]
    best_fitted_model = fitted_models[best_model_name]

    safe_name = vector_method.replace(" ", "_").replace("/", "_")
    model_filename = f"best_model_{safe_name}.pkl"
    vec_filename = f"vectorizer_{safe_name}.pkl"

    try:
        joblib.dump(vectorizer_obj, vec_filename)
    except Exception as e:
        print("Warning: couldn't save vectorizer:", e)

    try:
        joblib.dump(best_fitted_model, model_filename)
    except Exception as e:
        print("Warning: couldn't save model:", e)

    best_models_info[vector_method] = {
        "best_row": best_row,
        "cms": cms,
        "best_model_name": best_model_name,
        "model_file": model_filename,
        "vec_file": vec_filename,
        "vectorizer_obj": vectorizer_obj
    }

    progress.progress(int(i / total * 100))

final_results = pd.concat(results_list, ignore_index=True)
final_results = final_results[["Vectorizer", "Mô hình", "Accuracy", "Precision", "Recall", "F1-score"]]
final_results.to_csv("results_all.csv", index=False)

# ----------------------
# Streamlit tabs
# ----------------------
tab1, tab2, tab3 = st.tabs(["📊 Khám phá dữ liệu", "🤖 Kết quả mô hình", "📩 Dự đoán Spam/Ham"])

with tab1:
    st.header("📊 Khám phá dữ liệu (EDA)")
    st.write("Kích thước dataset:", df.shape)
    exploratory_data_analysis_streamlit(df)

with tab2:
    st.header("🤖 Kết quả & So sánh")
    st.subheader("📋 Bảng tổng hợp kết quả (tất cả vectorizer & mô hình)")
    st.dataframe(final_results.sort_values(by=["Vectorizer","Mô hình","F1-score"], ascending=False).reset_index(drop=True))

    st.subheader("📈 So sánh các phương pháp vector hóa (theo metric & model)")
    metrics = ["Accuracy", "Precision", "Recall", "F1-score"]
    for metric in metrics:
        fig, ax = plt.subplots(figsize=(8,4))
        sns.barplot(data=final_results, x="Vectorizer", y=metric, hue="Mô hình", ax=ax)
        ax.set_title(f"So sánh {metric} theo Vectorizer & Model")
        ax.set_ylim(0, 1)
        st.pyplot(fig)

    st.subheader("🏆 Mô hình tốt nhất cho từng vectorizer")
    best_summary = []
    for vec, info in best_models_info.items():
        row = info["best_row"]
        best_summary.append({
            "Vectorizer": vec,
            "Mô hình": row["Mô hình"],
            "Accuracy": f"{row['Accuracy']:.3f}",
            "Precision": f"{row['Precision']:.3f}",
            "Recall": f"{row['Recall']:.3f}",
            "F1-score": f"{row['F1-score']:.3f}"
        })
    st.table(pd.DataFrame(best_summary))

    selected_vec = st.selectbox("🔎 Chọn vectorizer để xem chi tiết:", vector_methods)
    info = best_models_info[selected_vec]
    st.subheader(f"Chi tiết cho {selected_vec} - Best model: {info['best_row']['Mô hình']}")
    st.write(info['best_row'])

    detail_results = final_results[final_results["Vectorizer"] == selected_vec].sort_values(by="F1-score", ascending=False)
    st.write("Các mô hình (sắp xếp theo F1-score):")
    st.dataframe(detail_results.reset_index(drop=True))

    cms = info["cms"]
    for mdl in cms:
        st.subheader(f"Confusion Matrix - {mdl}")
        cm = cms[mdl]
        fig_cm, ax_cm = plt.subplots(figsize=(4,3))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Ham (0)", "Spam (1)"],
                    yticklabels=["Ham (0)", "Spam (1)"],
                    ax=ax_cm)
        st.pyplot(fig_cm)
        if mdl == "Decision Tree":
            model_file = f"best_model_{selected_vec.replace(' ','_')}.pkl"

with tab3:
    st.header("📩 Dự đoán Spam/Ham (dùng best model đã lưu)")
    sms = st.text_area("Nhập tin nhắn:", height=150)

    overall_best = final_results.sort_values(by="F1-score", ascending=False).iloc[0]
    default_vec = overall_best["Vectorizer"]

    chosen_vec = st.selectbox("Chọn vectorizer dùng cho dự đoán:", vector_methods, index=max(0, vector_methods.index(default_vec) if default_vec in vector_methods else 0))
    st.write(f"Mặc định chọn model tốt nhất cho {chosen_vec} (theo F1-score khi huấn luyện).")

    if st.button("Dự đoán"):
        if sms.strip() == "":
            st.warning("Bạn chưa nhập tin nhắn!")
        else:
            sms_clean = clean_text(sms)
            info = best_models_info[chosen_vec]
            model_file = info["model_file"]
            vec_file = info["vec_file"]

            if os.path.exists(model_file):
                model = joblib.load(model_file)
            else:
                st.error("Không tìm thấy model đã lưu cho phương pháp này.")
                st.stop()

            if os.path.exists(vec_file):
                vectorizer = joblib.load(vec_file)
            else:
                st.error("Không tìm thấy vectorizer đã lưu.")
                st.stop()

            X_new = vectorizer.transform([sms_clean])

            try:
                y_pred = model.predict(X_new)[0]
            except Exception:
                y_pred = model.predict(X_new.toarray() if hasattr(X_new, "toarray") else X_new)[0]

            prob = None
            if hasattr(model, "predict_proba"):
                try:
                    prob = model.predict_proba(X_new).max()
                except Exception:
                    prob = None

            if int(y_pred) == 1:
                if prob is not None:
                    st.error(f"🚨 Spam ({prob*100:.2f}%)")
                else:
                    st.error("🚨 Spam")
            else:
                if prob is not None:
                    st.success(f"✅ Ham ({prob*100:.2f}%)")
                else:
                    st.success("✅ Ham")

st.markdown("---")
st.write("Kết quả huấn luyện đã được lưu: `results_all.csv`. Các model tốt nhất cho từng vectorizer được lưu dưới dạng `best_model_{Vectorizer}.pkl` và `vectorizer_{Vectorizer}.pkl`.") 
