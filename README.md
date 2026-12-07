# Wondr Sentiment Analyzer — Streamlit

Aplikasi analisis sentimen ulasan Wondr by BNI menggunakan satu model:
**BiLSTM + Word2Vec + TemporalAttention**.

## Struktur repository

```text
wondr-sentiment/
├── app.py
├── requirements.txt
└── models/
    └── bilstm/
        ├── bilstm_word2vec_attention_wondr_improved.keras
        └── tokenizer_bilstm_wondr_improved.pkl
```

Letakkan dua artefak model pada folder `models/bilstm/` dengan nama persis seperti di atas.

## Menjalankan secara lokal

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Buat repository GitHub dan unggah `app.py`, `requirements.txt`, serta folder model.
2. Buka https://share.streamlit.io/ dan masuk dengan akun GitHub.
3. Pilih repository, branch, dan file utama `app.py`.
4. Klik **Deploy**.

### Jika ukuran model terlalu besar

GitHub membatasi ukuran file biasa. Gunakan Git LFS untuk file model besar, atau simpan artefak di Hugging Face Hub lalu unduh saat aplikasi berjalan. Jangan mengunggah token akses atau kredensial ke repository publik.

## Catatan

- Aplikasi ini hanya menggunakan BiLSTM; dependensi IndoBERT, PyTorch, dan Gradio sudah dihilangkan.
- Model dimuat sekali menggunakan `st.cache_resource`.
- Preprocessing mengikuti fungsi dan kamus pada aplikasi Gradio yang diberikan.
- Streamlit Community Cloud menggunakan resource terbatas. Uji proses pemuatan model dan prediksi pada deployment sebelum digunakan untuk demo.
