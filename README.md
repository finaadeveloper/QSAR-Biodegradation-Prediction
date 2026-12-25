<div align="center">

# 🧪 QSAR Biodegradation Prediction

**Memprediksi apakah senyawa kimia mudah terurai di alam, hanya dari deskriptor molekulnya.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

---

## 📌 Tentang Proyek

Proyek Machine Learning untuk mengklasifikasikan senyawa kimia menjadi:

- ✅ **RB (Ready Biodegradable)**: mudah terurai
- ❌ **NRB (Not Ready Biodegradable)**: tidak mudah terurai

Model yang dibandingkan: **SVM**, **KNN**, dan **Artificial Neural Network (ANN)**. Hasilnya dibungkus dalam aplikasi **Streamlit** supaya bisa dipakai langsung untuk memprediksi senyawa baru.

## 📸 Tampilan Aplikasi

<!-- Upload screenshot ke repo (misal folder docs/), lalu ganti nama file di bawah -->
![Tampilan aplikasi](docs/screenshot.jpeg)

## 📊 Dataset

| | |
|---|---|
| **Sumber** | [UCI Machine Learning Repository, ID 254](https://archive.ics.uci.edu/dataset/254/qsar+biodegradation) |
| **Jumlah data** | 1.055 senyawa |
| **Fitur** | 41 deskriptor molekul |
| **Kelas** | RB / NRB (sekitar 34:66, tidak seimbang) |

> 📥 Dataset tidak disertakan di repo ini. Unduh dari tautan di atas, ekstrak zip-nya, lalu taruh `biodeg.csv` di folder yang sama dengan file aplikasi.

## 🔄 Alur Pengerjaan

1. **EDA dan pembersihan data**: penanganan error dan outlier (1.055 → 1.026 senyawa)
2. **Seleksi fitur**: 30 dari 41 deskriptor dipilih
3. **Pemodelan**: SVM, KNN, dan ANN
4. **Evaluasi**: 5-fold cross-validation dengan *Balanced Accuracy*, karena kelasnya tidak seimbang

## 🏆 Hasil

| Keterangan | Nilai |
|---|---|
| Model terbaik | **SVM** (kernel RBF, C = 10) |
| Balanced Accuracy (5-fold CV) | **86,6%** |
| Fitur terpilih | 30 dari 41 |

> 💡 Dengan proporsi kelas 34:66, model yang selalu menebak kelas mayoritas sudah mendapat akurasi sekitar 66%. Karena itu evaluasi memakai Balanced Accuracy, bukan akurasi biasa.

## 📁 Isi Repo

| File | Keterangan |
|---|---|
| 📓 `Tubes_QSAR_Biodegradation.ipynb` | Notebook analisis dan pemodelan lengkap |
| 🖥️ `prediksi.py` | Aplikasi untuk memasukkan deskriptor senyawa dan mendapat prediksi RB/NRB |
| 🛠️ `app.py` | Aplikasi pipeline: unggah data, bersihkan, seleksi fitur, latih, dan evaluasi |
| 📦 `requirements.txt` | Daftar library Python |

## 🚀 Cara Menjalankan

```bash
# 1. Install library
pip install -r requirements.txt

# 2. Taruh biodeg.csv di folder yang sama, lalu jalankan
streamlit run prediksi.py
```

Saat pertama kali dibuka, model dilatih dari `biodeg.csv` (sekitar 1-2 menit) lalu disimpan sebagai `model_biodeg.joblib`, sehingga pembukaan berikutnya jauh lebih cepat.

## 👩‍💻 Penulis

**Ikfina Arzaqi**
Teknik Informatika, Politeknik Negeri Semarang
