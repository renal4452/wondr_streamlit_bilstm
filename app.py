import re
import pickle
from pathlib import Path
from functools import lru_cache

import numpy as np
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
BILSTM_MODEL_PATH = BASE_DIR / "models" / "bilstm" / "bilstm_word2vec_attention_wondr_improved.keras"
BILSTM_TOKENIZER_PATH = BASE_DIR / "models" / "bilstm" / "tokenizer_bilstm_wondr_improved.pkl"

MAX_LEN_BILSTM = 120
LABELS = {0: "Negatif", 1: "Netral", 2: "Positif"}
SLANGWORDS = {
    "gak": "tidak", "ga": "tidak", "gk": "tidak", "nggak": "tidak",
    "ngga": "tidak", "yg": "yang", "udah": "sudah", "udh": "sudah",
    "aja": "saja", "bgt": "banget", "pake": "pakai", "gmna": "gimana",
    "knp": "kenapa", "kalo": "kalau", "blm": "belum", "tp": "tapi",
    "utk": "untuk", "dgn": "dengan", "krn": "karena", "dr": "dari",
    "doang": "saja", "cuman": "cuma", "gaada": "tidak ada",
    "gada": "tidak ada", "apk": "aplikasi", "tf": "transfer",
    "eror": "error", "makasi": "terima kasih", "makasih": "terima kasih",
    "skrg": "sekarang"
}
NEGATIONS = {"tidak", "bukan", "belum", "jangan", "kurang", "tanpa"}
CUSTOM_KEEP = {"iya", "ya", "sih", "nya"}
SLANG_PATTERN = re.compile(r"\b(" + "|".join(map(re.escape, SLANGWORDS)) + r")\b")


def normalize_slang(text):
    return SLANG_PATTERN.sub(lambda match: SLANGWORDS[match.group(0)], str(text).lower())


def clean_common(text):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@[a-z0-9_]+", " ", text)
    return normalize_slang(re.sub(r"\s+", " ", text).strip())


@lru_cache(maxsize=1)
def get_stopwords():
    import nltk
    from nltk.corpus import stopwords
    try:
        return set(stopwords.words("indonesian")) | set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return set(stopwords.words("indonesian")) | set(stopwords.words("english"))


def preprocess_bilstm(text):
    text = clean_common(text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    stop_words = get_stopwords() - NEGATIONS - CUSTOM_KEEP
    return " ".join(token for token in text.split() if token not in stop_words)


@st.cache_resource(show_spinner="Memuat model BiLSTM...")
def load_bilstm():
    import tensorflow as tf
    from tensorflow.keras.layers import Layer
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    class TemporalAttention(Layer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.supports_masking = True

        def build(self, input_shape):
            self.W = self.add_weight(
                name="att_weight", shape=(input_shape[-1], 1),
                initializer="glorot_uniform", trainable=True
            )
            self.b = self.add_weight(
                name="att_bias", shape=(1,), initializer="zeros", trainable=True
            )
            super().build(input_shape)

        def call(self, inputs, mask=None):
            scores = tf.squeeze(tf.tanh(tf.matmul(inputs, self.W) + self.b), axis=-1)
            if mask is not None:
                mask = tf.cast(mask, tf.bool)
                scores = tf.where(mask, scores, tf.cast(-1e9, scores.dtype))
            weights = tf.nn.softmax(scores, axis=1)
            context = tf.reduce_sum(inputs * tf.expand_dims(weights, -1), axis=1)
            return context, weights

        def compute_mask(self, inputs, mask=None):
            return (None, None)

        def get_config(self):
            return super().get_config()

    missing = [
        str(path) for path in (BILSTM_MODEL_PATH, BILSTM_TOKENIZER_PATH)
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "File model BiLSTM belum ditemukan: " + ", ".join(missing)
        )

    with open(BILSTM_TOKENIZER_PATH, "rb") as file:
        tokenizer = pickle.load(file)

    load_kwargs = {
        "custom_objects": {"TemporalAttention": TemporalAttention},
        "compile": False
    }
    try:
        model = tf.keras.models.load_model(
            BILSTM_MODEL_PATH, safe_mode=False, **load_kwargs
        )
    except TypeError:
        model = tf.keras.models.load_model(BILSTM_MODEL_PATH, **load_kwargs)

    # Hindari jalur cuDNN yang dapat bermasalah dengan masking/padding tertentu.
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Bidirectional):
            for recurrent_layer in (layer.forward_layer, layer.backward_layer):
                if hasattr(recurrent_layer, "use_cudnn"):
                    recurrent_layer.use_cudnn = False

    return model, tokenizer, pad_sequences


def predict_sentiment(review):
    model, tokenizer, pad_sequences = load_bilstm()
    processed = preprocess_bilstm(review)
    sequences = tokenizer.texts_to_sequences([processed])

    if not sequences[0]:
        raise ValueError(
            "Tidak ada kata yang dikenali model setelah preprocessing. "
            "Coba masukkan ulasan yang lebih lengkap."
        )

    padded = pad_sequences(
        sequences,
        maxlen=MAX_LEN_BILSTM,
        padding="post",
        truncating="post"
    )
    probabilities = np.asarray(model.predict(padded, verbose=0)[0], dtype=float)
    predicted_id = int(np.argmax(probabilities))

    return {
        "label": LABELS[predicted_id],
        "confidence": float(probabilities[predicted_id]),
        "probabilities": probabilities,
        "processed": processed
    }


st.set_page_config(
    page_title="Wondr Sentiment Analyzer",
    page_icon="💬",
    layout="centered"
)

st.title("💬 Wondr Sentiment Analyzer")
st.write(
    "Analisis sentimen ulasan pengguna aplikasi **Wondr by BNI** "
    "menggunakan model BiLSTM + Word2Vec + TemporalAttention."
)
st.caption("Demo akademik, bukan layanan resmi BNI.")

with st.container(border=True):
    review = st.text_area(
        "Masukkan teks ulasan",
        height=150,
        placeholder="Contoh: Aplikasi sering error saat melakukan transfer..."
    )
    predict_clicked = st.button(
        "Prediksi Sentimen",
        type="primary",
        use_container_width=True
    )

if predict_clicked:
    if not review.strip():
        st.warning("Masukkan teks ulasan terlebih dahulu.")
    else:
        try:
            with st.spinner("Sedang menganalisis ulasan..."):
                result = predict_sentiment(review)

            st.subheader("Hasil Prediksi")
            sentiment = result["label"]
            if sentiment == "Positif":
                st.success(f"Sentimen: **{sentiment}**")
            elif sentiment == "Negatif":
                st.error(f"Sentimen: **{sentiment}**")
            else:
                st.info(f"Sentimen: **{sentiment}**")

            metric_col1, metric_col2 = st.columns(2)
            metric_col1.metric("Confidence", f'{result["confidence"]:.2%}')
            metric_col2.metric("Panjang sequence", f"{MAX_LEN_BILSTM} token")

            st.subheader("Probabilitas Setiap Kelas")
            probability_data = {
                LABELS[index]: float(result["probabilities"][index])
                for index in range(3)
            }
            st.bar_chart(probability_data, horizontal=True)

            st.subheader("Teks Setelah Preprocessing")
            st.code(result["processed"] or "(kosong)", language=None)

        except Exception as error:
            st.error(f"Gagal melakukan prediksi: {type(error).__name__}: {error}")

with st.expander("Informasi Model"):
    st.markdown(
        """
        - **Arsitektur:** BiLSTM + Word2Vec + TemporalAttention
        - **Panjang sequence:** 120
        - **Label 0:** Negatif
        - **Label 1:** Netral
        - **Label 2:** Positif
        - **Input:** satu ulasan dalam Bahasa Indonesia
        """
    )

st.divider()
st.caption("Wondr Sentiment Analyzer | Demo penelitian akademik")
