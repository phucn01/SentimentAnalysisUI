import streamlit as st
import joblib
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from tensorflow.keras.models import load_model
import numpy as np
import pandas as pd

# ====== Mapping nhãn ======
label_map = {
    0: "Tiêu cực",
    1: "Trung lập",
    2: "Tích cực"
}
# @st.cache_resource
# def load_all_models():
#     from huggingface_hub import snapshot_download
#     local_dir = snapshot_download(
#         repo_id="phucn001/SentimentAnalysisModels",
#         local_dir="./Models"
#     )
#
#     # Load RandomForest
#     rf_model = joblib.load(f"{local_dir}/RandomForest/model_random_forest_with_accent.pkl")
#     tfidf = joblib.load(f"{local_dir}/RandomForest/tfidf_vectorizer_with_accent.pkl")
#
#     # Load PhoBERT
#     phobert_tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base", use_fast=False)
#     phobert_model = AutoModelForSequenceClassification.from_pretrained(
#         "vinai/phobert-base",
#         num_labels=3,
#     )
#     state_dict = torch.load(f"{local_dir}/Phobert_Train/phobert_model_KD.pt", map_location="cpu")
#     phobert_model.load_state_dict(state_dict)
#     phobert_model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
#     phobert_model.eval()
#
#     # Load CNN-LSTM
#     cnn_lstm_model = load_model(f"{local_dir}/CNNLSTM/best_model.h5", compile=False)
#     cnn_lstm_tokenizer = joblib.load(f"{local_dir}/CNNLSTM/tokenizer.pkl")
#     cnn_label_encoder = joblib.load(f"{local_dir}/CNNLSTM/label_encoder.pkl")
#
#     return rf_model, tfidf, phobert_tokenizer, phobert_model, cnn_lstm_model, cnn_lstm_tokenizer, cnn_label_encoder
@st.cache_resource
def load_all_models():
    from huggingface_hub import snapshot_download
    import os
    import time

    status_box = st.empty()

    try:
        status_box.info("Đang tải model từ HuggingFace, vui lòng chờ...")

        local_dir = snapshot_download(
            repo_id="phucn001/SentimentAnalysisModels",
            local_dir="./Models"
        )

        # Kiểm tra file bắt buộc
        required_files = [
            "RandomForest/model_random_forest_with_accent.pkl",
            "RandomForest/tfidf_vectorizer_with_accent.pkl",
            "Phobert_Train/phobert_model_KD.pt",
            "CNNLSTM/best_model.h5",
            "CNNLSTM/tokenizer.pkl",
            "CNNLSTM/label_encoder.pkl"
        ]
        for f in required_files:
            path = os.path.join(local_dir, f)
            if not os.path.exists(path):
                st.error(f"Thiếu file: {f} trong repo HuggingFace")
                st.stop()

        # Load RandomForest
        rf_model = joblib.load(f"{local_dir}/RandomForest/model_random_forest_with_accent.pkl")
        tfidf = joblib.load(f"{local_dir}/RandomForest/tfidf_vectorizer_with_accent.pkl")

        # Load PhoBERT
        phobert_tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base", use_fast=False)
        phobert_model = AutoModelForSequenceClassification.from_pretrained(
            "vinai/phobert-base",
            num_labels=3,
        )
        try:
            state_dict = torch.load(f"{local_dir}/Phobert_Train/phobert_model_KD.pt", map_location="cpu")
            phobert_model.load_state_dict(state_dict)
        except RuntimeError as e:
            st.error(f"Lỗi load state_dict PhoBERT: {e}")
            st.stop()

        phobert_model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        phobert_model.eval()

        # Load CNN-LSTM
        cnn_lstm_model = load_model(f"{local_dir}/CNNLSTM/best_model.h5", compile=False)
        cnn_lstm_tokenizer = joblib.load(f"{local_dir}/CNNLSTM/tokenizer.pkl")
        cnn_label_encoder = joblib.load(f"{local_dir}/CNNLSTM/label_encoder.pkl")

        status_box.success("Tải model thành công!")
        time.sleep(2)
        # Xóa thông báo
        status_box.empty()
        return rf_model, tfidf, phobert_tokenizer, phobert_model, cnn_lstm_model, cnn_lstm_tokenizer, cnn_label_encoder

    except Exception as e:
        status_box.error(f"Lỗi khi tải hoặc load model: {e}")
        status_box.stop()
rf_model, tfidf, phobert_tokenizer, phobert_model, cnn_lstm_model, cnn_lstm_tokenizer, cnn_label_encoder = load_all_models()

MAX_LEN = 200
# --- Hàm dự đoán Random Forest ---
def predict_rf(text):
    vec = tfidf.transform([text])
    pred = rf_model.predict(vec)[0]
    proba = rf_model.predict_proba(vec)[0]
    return pred, proba

# --- Hàm dự đoán PhoBert ---
def predict_phobert(text):
    inputs = phobert_tokenizer(text, return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        outputs = phobert_model(**inputs)
        probs = F.softmax(outputs.logits, dim=1)[0]
    pred = torch.argmax(probs).item()
    return pred, probs.numpy()


# --- Hàm dự đoán CNN-LSTM ---
def predict_cnn_lstm(text):
    seq = cnn_lstm_tokenizer.texts_to_sequences([text])
    padded = np.zeros((1, MAX_LEN))
    padded[0, -len(seq[0]):] = seq[0][:MAX_LEN]

    probs = cnn_lstm_model.predict(padded, verbose=0)[0]

    # Lấy pred_index và pred_label từ encoder
    pred_index = np.argmax(probs)
    pred_label = cnn_label_encoder.inverse_transform([pred_index])[0]

    # Chuẩn hóa text
    import unicodedata
    def normalize_text(text):
        return unicodedata.normalize("NFC", text).strip().lower()

    # Mapping label -> index theo label_map
    # và sắp xếp probs theo label_map
    reverse_label_map = {normalize_text(v): k for k, v in label_map.items()}
    probs_reordered = np.zeros_like(probs)
    for i, label in enumerate(cnn_label_encoder.classes_):
        norm_label = normalize_text(label)
        new_index = reverse_label_map[norm_label]
        probs_reordered[new_index] = probs[i]

    # Lấy index dự đoán theo label_map
    pred_index_from_label = reverse_label_map[normalize_text(pred_label)]

    return pred_index_from_label, probs_reordered

def create_chart_data(proba):
    proba = np.asarray(proba).flatten()
    labels = [label_map.get(i, f"Class {i}") for i in range(len(proba))]
    return pd.DataFrame(
        {"Phần trăm (%)": np.round(proba * 100, 2)},
        index=labels
    )

# ====== Giao diện ======
st.set_page_config(page_title="So sánh RF - PhoBERT - CNN-LSTM", layout="wide")
st.title("So sánh dự đoán: RandomForest vs PhoBERT vs CNN-LSTM")

text_input = st.text_area("Nhập câu bình luận:")

if st.button("Dự đoán"):
    if not text_input.strip():
        st.warning("Vui lòng nhập câu!")
    else:
        rf_pred, rf_proba = predict_rf(text_input)
        phobert_pred, phobert_proba = predict_phobert(text_input)
        cnn_pred, cnn_proba = predict_cnn_lstm(text_input)
        # cnn_pred, cnn_label, cnn_proba = predict_cnn_lstm(text_input)

        col1, col2, col3 = st.columns(3)

        with col1:
            rf_percent = round(rf_proba[rf_pred] * 100, 2)
            st.subheader("RandomForest")
            st.write(f"**Kết quả:** {label_map[rf_pred]} ({rf_percent}%)")
            st.bar_chart(create_chart_data(rf_proba))

        with col2:
            phobert_percent = round(phobert_proba[phobert_pred] * 100, 2)
            st.subheader("PhoBERT")
            st.write(f"**Kết quả:** {label_map[phobert_pred]} ({phobert_percent}%)")
            st.bar_chart(create_chart_data(phobert_proba))

        with col3:
            cnn_percent = round(cnn_proba[cnn_pred] * 100, 2)
            st.subheader("CNN-LSTM")
            st.write(f"**Kết quả:** {label_map[cnn_pred]} ({cnn_percent}%)")
            st.bar_chart(create_chart_data(cnn_proba))