import io
import os

os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (accuracy_score, adjusted_rand_score, balanced_accuracy_score,
                             calinski_harabasz_score, classification_report, confusion_matrix,
                             davies_bouldin_score, f1_score, normalized_mutual_info_score,
                             roc_auc_score, silhouette_score)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=ConvergenceWarning)
sns.set_theme(style="whitegrid")

st.set_page_config(page_title="QSAR Biodegradation", page_icon="🧪", layout="wide")

NAMA_KOLOM = [
    "SpMax_L", "J_Z", "nHM", "F01[N-N]", "F04[C-N]", "NssssC", "nCb-", "C%", "nCp", "nO",
    "F03[C-N]", "SdssC", "HyWi_B", "LOC", "SM6_L", "F03[C-O]", "Me", "Mi", "nN-N", "nArNO2",
    "nCRX3", "SpPosA_B", "nCIR", "B01[C-Br]", "B03[C-Cl]", "N-073", "SpMax_A", "Psi_i_1d", "B04[C-Br]", "SdO",
    "TI2_L", "nCrt", "C-026", "F02[C-N]", "nHDon", "SpMax_B", "Psi_i_A", "nN", "SM6_B", "nArCOOR",
    "nX", "class",
]
TARGET = "biodegradable"
LABEL = {0: "NRB", 1: "RB"}
NAMA_LABEL = {0: "Tidak mudah terurai (NRB)", 1: "Mudah terurai (RB)"}
FITUR = NAMA_KOLOM[:-1]
KOLOM_HITUNG = [
    "nHM", "F01[N-N]", "F04[C-N]", "NssssC", "nCb-", "nCp", "nO", "F03[C-N]",
    "F03[C-O]", "nN-N", "nArNO2", "nCRX3", "nCIR", "B01[C-Br]", "B03[C-Cl]", "N-073",
    "B04[C-Br]", "nCrt", "C-026", "F02[C-N]", "nHDon", "nN", "nArCOOR", "nX",
]
KOLOM_KONTINU = [c for c in FITUR if c not in KOLOM_HITUNG]

CV_KLF = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
CV_KLASTER = KFold(n_splits=5, shuffle=True, random_state=42)


def gambar(fig):
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


@st.cache_data(show_spinner=False)
def baca_csv(isi):
    d = pd.read_csv(io.BytesIO(isi), sep=";", header=None)
    if d.shape[1] != 42:
        raise ValueError(f"Kolom harusnya 42, tapi kebaca {d.shape[1]}. Cek separator dan isi file.")
    d.columns = NAMA_KOLOM
    d[TARGET] = d["class"].map({"NRB": 0, "RB": 1})
    if d[TARGET].isna().any():
        raise ValueError("Isi kolom class harusnya cuma RB atau NRB.")
    d[TARGET] = d[TARGET].astype(int)
    return d.drop(columns="class")


@st.cache_data(show_spinner=False)
def bersihkan(df, batas_anomali):
    neg = (df[KOLOM_HITUNG] < 0).any(axis=1)
    c_salah = (df["C%"] < 0) | (df["C%"] > 100)
    kosong = df.isna().any(axis=1)
    duplikat = df.duplicated()
    error = neg | c_salah | kosong | duplikat

    q1 = df[KOLOM_KONTINU].quantile(0.25)
    q3 = df[KOLOM_KONTINU].quantile(0.75)
    iqr = q3 - q1
    kolom_cek = [c for c in KOLOM_KONTINU if iqr[c] > 0]
    dilewati = [c for c in KOLOM_KONTINU if iqr[c] == 0]
    bawah = q1[kolom_cek] - 3 * iqr[kolom_cek]
    atas = q3[kolom_cek] + 3 * iqr[kolom_cek]
    ekstrem = (df[kolom_cek] < bawah) | (df[kolom_cek] > atas)
    jumlah = ekstrem.sum(axis=1)
    anomali = jumlah >= batas_anomali
    buang = error | anomali

    ringkas = pd.DataFrame({
        "ekstrem di >= ... fitur": range(1, 7),
        "baris terbuang": [int((jumlah >= b).sum()) for b in range(1, 7)],
    })
    ringkas["persen"] = (ringkas["baris terbuang"] / len(df) * 100).round(1)

    info = {
        "kosong": int(kosong.sum()), "duplikat": int(duplikat.sum()),
        "negatif": int(neg.sum()), "c_salah": int(c_salah.sum()),
        "error": int(error.sum()), "anomali": int(anomali.sum()),
        "dibuang": int(buang.sum()), "dilewati": dilewati,
    }
    return df.loc[~buang].reset_index(drop=True), info, ringkas, ekstrem.sum().sort_values(ascending=False)


@st.cache_data(show_spinner=False)
def hitung_korelasi(d):
    korelasi = d[FITUR + [TARGET]].corr(method="pearson")
    spearman = d[FITUR].corrwith(d[TARGET], method="spearman")
    pengaruh = pd.DataFrame({"pearson": korelasi[TARGET].drop(TARGET), "spearman": spearman})
    pengaruh["pengaruh"] = pengaruh[["pearson", "spearman"]].abs().max(axis=1).fillna(0)
    return korelasi, pengaruh.sort_values("pengaruh", ascending=False)


def siapkan_skala(X_latih, X_uji):
    skala = StandardScaler().fit(X_latih)
    return skala.transform(X_latih), skala.transform(X_uji)


def buat_model(jenis, p):
    if jenis == "Baseline":
        return DummyClassifier(strategy="most_frequent")
    if jenis == "SVM":
        kernel, C, gamma = p
        kw = dict(kernel=kernel, C=C, class_weight="balanced")
        if kernel == "rbf":
            kw["gamma"] = gamma
        return SVC(**kw)
    if jenis == "KNN":
        return KNeighborsClassifier(n_neighbors=p)
    return MLPClassifier(hidden_layer_sizes=(p,), activation="logistic",
                         alpha=0.01, max_iter=2000, random_state=42)


def skor_kelas_1(model, X_uji):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_uji)[:, 1]
    return model.decision_function(X_uji)


@st.cache_data(show_spinner=False)
def cv_klasifikasi(X, y, jenis, p):
    acc, bacc, f1, auc, bacc_latih = [], [], [], [], []
    tebakan = np.zeros(len(y), dtype=int)
    for idx_latih, idx_uji in CV_KLF.split(X, y):
        X_latih, X_uji = siapkan_skala(X.iloc[idx_latih], X.iloc[idx_uji])
        y_latih, y_uji = y.iloc[idx_latih], y.iloc[idx_uji]
        model = buat_model(jenis, p)
        model.fit(X_latih, y_latih)
        tebak = model.predict(X_uji)
        tebakan[idx_uji] = tebak
        acc.append(accuracy_score(y_uji, tebak))
        bacc.append(balanced_accuracy_score(y_uji, tebak))
        f1.append(f1_score(y_uji, tebak, average="macro"))
        auc.append(roc_auc_score(y_uji, skor_kelas_1(model, X_uji)))
        bacc_latih.append(balanced_accuracy_score(y_latih, model.predict(X_latih)))
    skor = {
        "accuracy": np.mean(acc), "balanced_accuracy": np.mean(bacc),
        "f1_macro": np.mean(f1), "roc_auc": np.mean(auc),
        "std_balanced_acc": np.std(bacc), "bacc_latih": np.mean(bacc_latih),
    }
    return skor, tebakan


def pilih_terbaik(X, y, jenis, kandidat):
    baris = []
    for label, p in kandidat:
        skor, _ = cv_klasifikasi(X, y, jenis, p)
        baris.append({"setelan": label, "p": p, **{k: skor[k] for k in
                      ("accuracy", "balanced_accuracy", "roc_auc", "bacc_latih")}})
    return pd.DataFrame(baris).sort_values("balanced_accuracy", ascending=False).reset_index(drop=True)


def jalankan_klasifikasi(X, y):
    hasil, prediksi, setelan = {}, {}, {}

    def catat(nama, jenis, p):
        skor, tebakan = cv_klasifikasi(X, y, jenis, p)
        hasil[nama] = {k: v for k, v in skor.items() if k != "bacc_latih"}
        prediksi[nama] = tebakan
        setelan[nama] = (jenis, p)

    catat("Baseline", "Baseline", None)
    catat("SVM", "SVM", ("rbf", 1.0, "scale"))
    kand_svm = [(f"linear | C={C}", ("linear", C, None)) for C in (0.1, 1, 10)]
    kand_svm += [(f"rbf | C={C} | gamma={g}", ("rbf", C, g))
                 for C in (0.1, 1, 10) for g in (0.001, 0.01, 0.1, "scale")]
    tabel_svm = pilih_terbaik(X, y, "SVM", kand_svm)
    catat("SVM (tuned)", "SVM", tabel_svm.loc[0, "p"])

    catat("KNN (k=5)", "KNN", 5)
    tabel_knn = pilih_terbaik(X, y, "KNN", [(k, k) for k in range(1, 31)])
    catat("KNN (k terbaik)", "KNN", int(tabel_knn.loc[0, "p"]))

    tabel_ann = pilih_terbaik(X, y, "ANN", [(f"{n} neuron", n) for n in (3, 5, 7, 10)])
    catat("ANN (MLP)", "ANN", int(tabel_ann.loc[0, "p"]))

    tabel = pd.DataFrame(hasil).T.round(3).sort_values("balanced_accuracy", ascending=False)
    return {"tabel": tabel, "prediksi": prediksi, "setelan": setelan,
            "tabel_svm": tabel_svm, "tabel_knn": tabel_knn, "tabel_ann": tabel_ann}


def skor_klaster(Xk, y_asli, label):
    return {
        "jumlah_klaster": len(np.unique(label)),
        "silhouette": silhouette_score(Xk, label),
        "davies_bouldin": davies_bouldin_score(Xk, label),
        "calinski_harabasz": calinski_harabasz_score(Xk, label),
        "ARI": adjusted_rand_score(y_asli, label),
        "NMI": normalized_mutual_info_score(y_asli, label),
    }


@st.cache_data(show_spinner=False)
def kurva_k(Xk):
    rentang = list(range(2, 11))
    inersia, sil = [], []
    for k in rentang:
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xk)
        inersia.append(km.inertia_)
        sil.append(silhouette_score(Xk, km.labels_))
    return rentang, inersia, sil


@st.cache_data(show_spinner=False)
def cv_clustering(X, jenis, K, link):
    sil_latih, sil_uji, db_uji = [], [], []
    for idx_latih, idx_uji in CV_KLASTER.split(X):
        X_latih, X_uji = siapkan_skala(X.iloc[idx_latih], X.iloc[idx_uji])
        if jenis == "K-Means":
            model = KMeans(n_clusters=K, n_init=10, random_state=42)
        else:
            model = AgglomerativeClustering(n_clusters=K, linkage=link)
        lab_latih = model.fit_predict(X_latih)
        nomor = np.unique(lab_latih)
        pusat = np.array([X_latih[lab_latih == c].mean(axis=0) for c in nomor])
        jarak = np.linalg.norm(X_uji[:, None, :] - pusat[None, :, :], axis=2)
        lab_uji = nomor[jarak.argmin(axis=1)]
        if len(np.unique(lab_uji)) < 2:
            continue
        sil_latih.append(silhouette_score(X_latih, lab_latih))
        sil_uji.append(silhouette_score(X_uji, lab_uji))
        db_uji.append(davies_bouldin_score(X_uji, lab_uji))
    return {
        "silhouette_latih": np.mean(sil_latih), "silhouette_uji": np.mean(sil_uji),
        "std_silhouette_uji": np.std(sil_uji), "davies_bouldin_uji": np.mean(db_uji),
    }


def jalankan_klaster(X, y, mode_k, k_manual):
    Xk = StandardScaler().fit_transform(X)
    y_asli = y.to_numpy()
    rentang, inersia, sil = kurva_k(Xk)
    k_terbaik = rentang[int(np.argmax(sil))]
    K = k_terbaik if mode_k == "Otomatis (silhouette tertinggi)" else int(k_manual)

    hasil, label = {}, {}
    label_km = KMeans(n_clusters=K, n_init=10, random_state=42).fit_predict(Xk)
    hasil["K-Means"], label["K-Means"] = skor_klaster(Xk, y_asli, label_km), label_km

    baris = []
    for link in ["ward", "complete", "average", "single"]:
        lab = AgglomerativeClustering(n_clusters=K, linkage=link).fit_predict(Xk)
        ukuran = np.bincount(lab)
        baris.append({
            "linkage": link,
            "silhouette": silhouette_score(Xk, lab),
            "davies_bouldin": davies_bouldin_score(Xk, lab),
            "ukuran_klaster": ukuran.tolist(),
            "terkecil_%": ukuran.min() / len(lab) * 100,
        })
    tabel_link = pd.DataFrame(baris).sort_values("silhouette", ascending=False).reset_index(drop=True)
    layak = tabel_link[tabel_link["terkecil_%"] >= 5]
    if layak.empty:
        layak = tabel_link
    link_terbaik = layak.iloc[0]["linkage"]
    label_agg = AgglomerativeClustering(n_clusters=K, linkage=link_terbaik).fit_predict(Xk)
    nama_agg = f"Agglomerative ({link_terbaik})"
    hasil[nama_agg], label[nama_agg] = skor_klaster(Xk, y_asli, label_agg), label_agg

    label_acak = np.random.default_rng(42).integers(0, K, size=len(Xk))
    hasil["Baseline (acak)"], label["Baseline (acak)"] = skor_klaster(Xk, y_asli, label_acak), label_acak

    tabel = pd.DataFrame(hasil).T.round(3).sort_values("silhouette", ascending=False)
    tabel["jumlah_klaster"] = tabel["jumlah_klaster"].astype(int)

    pca = PCA(n_components=2, random_state=42)
    titik = pca.fit_transform(Xk)

    cv = pd.DataFrame({
        "K-Means": cv_clustering(X, "K-Means", K, None),
        nama_agg: cv_clustering(X, "Agglomerative", K, link_terbaik),
    }).T.round(3)

    return {
        "K": K, "k_terbaik": k_terbaik, "rentang": rentang, "inersia": inersia, "sil": sil,
        "tabel": tabel, "tabel_link": tabel_link, "link_terbaik": link_terbaik, "nama_agg": nama_agg,
        "label_km": label_km, "label_agg": label_agg, "titik": titik,
        "varians": pca.explained_variance_ratio_ * 100, "cv": cv, "Xk": Xk, "y_asli": y_asli,
    }


def crosstab(label, y_asli):
    return pd.crosstab(pd.Series(label, name="klaster"), pd.Series(y_asli, name="label asli").map(LABEL))


st.title("Biodegradabilitas senyawa kimia")
st.caption("Tubes AI · QSAR Biodegradation (UCI ID 254) · Ikfina Arzaqi · IK-2D")

with st.sidebar:
    st.header("Data")
    unggahan = st.file_uploader("File biodeg.csv", type=["csv"],
                                help="Pemisah titik koma, tanpa baris judul, 42 kolom.")
    jalur = st.text_input("Atau alamat file di komputer", value="biodeg.csv")

    st.header("Pembersihan")
    batas_anomali = st.slider("Buang baris yang ekstrem di minimal ... fitur", 1, 6, 3)

    st.header("Seleksi fitur")
    batas_pengaruh = st.slider("Batas pengaruh ke target", 0.00, 0.30, 0.10, 0.01)
    min_fitur = st.number_input("Minimal fitur dipakai", 5, 41, 20)

if unggahan is not None:
    isi = unggahan.getvalue()
elif os.path.exists(jalur):
    with open(jalur, "rb") as f:
        isi = f.read()
else:
    st.info("Unggah file `biodeg.csv` di panel kiri untuk mulai. "
            "Datanya ada di zip yang diunduh dari halaman UCI QSAR Biodegradation.")
    st.stop()

try:
    df = baca_csv(isi)
except ValueError as e:
    st.error(str(e))
    st.stop()

df_bersih, info_bersih, ringkas_buang, ekstrem_per_fitur = bersihkan(df, batas_anomali)
korelasi, pengaruh = hitung_korelasi(df_bersih)

terpilih = pengaruh.index[pengaruh["pengaruh"] >= batas_pengaruh].tolist()
kurang = len(terpilih) < min_fitur
if kurang:
    terpilih = pengaruh.index[:min_fitur].tolist()
FITUR_TERPILIH = [c for c in FITUR if c in terpilih]
FITUR_DIBUANG = [c for c in FITUR if c not in terpilih]

y = df_bersih[TARGET]
X = df_bersih[FITUR_TERPILIH]
sig = (tuple(FITUR_TERPILIH), len(df_bersih))

m1, m2, m3, m4 = st.columns(4)
m1.metric("Senyawa (mentah)", f"{len(df):,}".replace(",", "."))
m2.metric("Senyawa (bersih)", f"{len(df_bersih):,}".replace(",", "."))
m3.metric("Fitur dipakai", f"{len(FITUR_TERPILIH)} dari {len(FITUR)}")
m4.metric("Mudah terurai (RB)", f"{y.mean() * 100:.1f}%")

tab_data, tab_eda, tab_bersih, tab_kor, tab_klf, tab_klaster, tab_prediksi = st.tabs(
    ["Data", "EDA", "Pembersihan", "Korelasi dan seleksi fitur", "Klasifikasi", "Clustering", "Prediksi"])

with tab_data:
    st.subheader("Contoh data")
    st.dataframe(df.head(20))

    kiri, kanan = st.columns([1, 1])
    with kiri:
        st.subheader("Komposisi kelas")
        label_teks = df[TARGET].map(LABEL)
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        sns.countplot(x=label_teks, order=["NRB", "RB"], ax=ax)
        ax.set_xlabel("Kelas")
        ax.set_ylabel("Jumlah senyawa")
        gambar(fig)
    with kanan:
        st.subheader("Ringkasan")
        st.write(f"Ukuran data: **{df.shape[0]} baris, {df.shape[1]} kolom** (41 fitur + 1 target).")
        st.write(f"Sel kosong: **{int(df.isna().sum().sum())}**. Baris kembar: **{int(df.duplicated().sum())}**.")
        st.write(f"Fitur hitungan: **{len(KOLOM_HITUNG)}**. Fitur kontinu: **{len(KOLOM_KONTINU)}**.")
        st.warning("Kelasnya tidak seimbang (sekitar 34 : 66). Accuracy saja menipu, "
                   "jadi model dinilai pakai balanced accuracy, F1, dan ROC AUC.")

    st.subheader("Statistik tiap fitur")
    st.dataframe(df[FITUR].describe().T.round(3))

with tab_eda:
    st.caption("Dataset ini tidak punya kolom waktu atau lokasi, jadi time series dan maps tidak dibuat.")
    pilih = st.selectbox("Pilih fitur", FITUR)
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        sns.histplot(df[pilih], bins=30, ax=ax)
        ax.set_title(f"Histogram {pilih}")
        ax.set_ylabel("Jumlah senyawa")
        gambar(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        sns.boxplot(x=df[TARGET].map(LABEL), y=df[pilih], order=["NRB", "RB"], ax=ax)
        ax.set_title(f"{pilih} per kelas")
        ax.set_xlabel("")
        gambar(fig)

    with st.expander("Histogram semua fitur"):
        n_kolom = 6
        n_baris = int(np.ceil(len(FITUR) / n_kolom))
        fig, axes = plt.subplots(n_baris, n_kolom, figsize=(20, 3 * n_baris))
        for ax, c in zip(axes.ravel(), FITUR):
            sns.histplot(df[c], bins=30, ax=ax)
            ax.set_title(c, fontsize=10)
            ax.set_xlabel("")
            ax.set_ylabel("")
        for ax in axes.ravel()[len(FITUR):]:
            ax.axis("off")
        plt.tight_layout()
        gambar(fig)

    with st.expander("Box plot semua fitur kontinu (sudah distandarkan)"):
        z = (df[KOLOM_KONTINU] - df[KOLOM_KONTINU].mean()) / df[KOLOM_KONTINU].std()
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.boxplot(data=z, orient="h", fliersize=2, ax=ax)
        ax.set_xlabel("Nilai (sudah distandarkan)")
        gambar(fig)

with tab_bersih:
    st.subheader("Data error")
    e1, e2, e3, e4, e5 = st.columns(5)
    e1.metric("Sel kosong", info_bersih["kosong"])
    e2.metric("Baris kembar", info_bersih["duplikat"])
    e3.metric("Hitungan negatif", info_bersih["negatif"])
    e4.metric("C% di luar 0-100", info_bersih["c_salah"])
    e5.metric("Total error", info_bersih["error"])

    st.subheader("Outlier ekstrem")
    st.write("Aturan IQR dengan faktor 3. Baris dibuang kalau ekstrem di banyak fitur sekaligus, "
             "karena satu fitur ekstrem di data kimia belum tentu salah.")
    if info_bersih["dilewati"]:
        st.caption("Fitur dilewati karena IQR = 0: " + ", ".join(info_bersih["dilewati"]))
    t1, t2 = st.columns(2)
    with t1:
        st.write("Baris terbuang kalau batasnya diganti")
        st.dataframe(ringkas_buang, hide_index=True)
    with t2:
        st.write("Jumlah nilai ekstrem per fitur")
        st.dataframe(ekstrem_per_fitur.rename("jumlah"), height=250)

    st.subheader("Hasil pembersihan")
    persen = info_bersih["dibuang"] / len(df) * 100
    st.write(f"Sebelum **{len(df)}** baris, dibuang **{info_bersih['dibuang']}** baris ({persen:.1f}%) "
             f"[error: {info_bersih['error']}, anomali: {info_bersih['anomali']}], "
             f"sesudah **{len(df_bersih)}** baris.")
    if persen > 10:
        st.warning("Lebih dari 10% data terbuang. Pertimbangkan batas yang lebih besar di panel kiri.")
    st.write("Komposisi kelas setelah dibersihkan")
    st.dataframe(df_bersih[TARGET].map(LABEL).value_counts().rename("jumlah"))

with tab_kor:
    st.subheader("Korelasi fitur dengan target")
    if kurang:
        st.warning(f"Yang lolos batas cuma kurang dari {min_fitur} fitur, jadi diambil "
                   f"{min_fitur} fitur dengan pengaruh terbesar.")
    st.write(f"Fitur dipakai: **{len(FITUR_TERPILIH)}**. Fitur dibuang: **{len(FITUR_DIBUANG)}**"
             + (f" ({', '.join(FITUR_DIBUANG)})." if FITUR_DIBUANG else "."))

    k1, k2 = st.columns([1, 1])
    with k1:
        fig, ax = plt.subplots(figsize=(5, 12))
        sns.heatmap(pengaruh[["pearson", "spearman"]], annot=True, fmt=".2f", annot_kws={"size": 8},
                    cmap="coolwarm", center=0, vmin=-0.5, vmax=0.5, cbar_kws={"shrink": 0.5}, ax=ax)
        ax.axhline(len(FITUR_TERPILIH), color="black", linewidth=2.5)
        ax.set_title("Di atas garis = dipakai, di bawah = dibuang")
        ax.tick_params(axis="y", labelsize=8)
        plt.tight_layout()
        gambar(fig)
    with k2:
        fig, ax = plt.subplots(figsize=(9, 8))
        sns.heatmap(df_bersih[FITUR_TERPILIH].corr(), cmap="coolwarm", vmin=-1, vmax=1, center=0,
                    square=True, xticklabels=True, yticklabels=True, cbar_kws={"shrink": 0.7}, ax=ax)
        ax.tick_params(labelsize=7)
        ax.set_title(f"Korelasi antar {len(FITUR_TERPILIH)} fitur terpilih")
        plt.tight_layout()
        gambar(fig)

    st.subheader("Pasangan fitur yang saling berkorelasi tinggi")
    kor_fitur = korelasi.loc[FITUR, FITUR]
    segitiga = kor_fitur.where(np.triu(np.ones(kor_fitur.shape, dtype=bool), k=1))
    pasangan = segitiga.stack().dropna()
    batas_pasangan = st.slider("Batas |r|", 0.5, 0.95, 0.8, 0.05)
    tinggi = pasangan[pasangan.abs() >= batas_pasangan].sort_values(key=abs, ascending=False)
    st.write(f"{len(tinggi)} dari {len(pasangan)} pasangan punya |r| >= {batas_pasangan}.")
    if len(tinggi) > 0:
        st.dataframe(tinggi.rename("r").round(3).head(15))
    st.caption("Pasangan ini tidak dibuang otomatis. Korelasi bukan sebab-akibat.")

with tab_klf:
    st.write("Cross validation 5 putaran (stratified). Scaling dihitung ulang dari data latih di tiap putaran "
             "supaya tidak ada data leakage. Tuning SVM, KNN, dan ANN membutuhkan beberapa detik.")
    if st.button("Jalankan klasifikasi", type="primary"):
        with st.spinner("Melatih Baseline, SVM, KNN, dan ANN..."):
            st.session_state["klf"] = {"sig": sig, **jalankan_klasifikasi(X, y)}

    klf = st.session_state.get("klf")
    if klf is not None and klf["sig"] != sig:
        klf = None
        st.info("Pengaturan data berubah. Jalankan ulang klasifikasi.")

    if klf is None:
        st.info("Tekan tombol di atas untuk mulai.")
    else:
        tabel_klf = klf["tabel"]
        st.subheader("Perbandingan model")
        st.dataframe(tabel_klf)
        fig, ax = plt.subplots(figsize=(10, 4))
        tabel_klf[["accuracy", "balanced_accuracy", "f1_macro", "roc_auc"]].plot(kind="bar", ax=ax)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Skor")
        plt.xticks(rotation=30, ha="right")
        ax.legend(loc="lower right")
        plt.tight_layout()
        gambar(fig)

        terbaik = tabel_klf.drop(index="Baseline").index[0]
        st.success(f"Model terbaik (balanced accuracy): **{terbaik}**")

        a1, a2 = st.columns(2)
        with a1:
            st.subheader("Confusion matrix")
            tebakan = klf["prediksi"][terbaik]
            cm = pd.DataFrame(confusion_matrix(y, tebakan, labels=[0, 1]),
                              index=["asli NRB (0)", "asli RB (1)"],
                              columns=["tebak NRB (0)", "tebak RB (1)"])
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
            ax.set_title(terbaik)
            gambar(fig)
        with a2:
            st.subheader("Laporan per kelas")
            laporan = classification_report(y, tebakan, labels=[0, 1],
                                            target_names=["NRB (0)", "RB (1)"], output_dict=True)
            st.dataframe(pd.DataFrame(laporan).T.round(3))

        with st.expander("Hasil tuning"):
            st.write("SVM (diurutkan dari balanced accuracy)")
            st.dataframe(klf["tabel_svm"].drop(columns="p").round(3).head(8), hide_index=True)
            st.write("KNN")
            tk = klf["tabel_knn"].sort_values("setelan")
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(tk["setelan"], tk["bacc_latih"], marker="*", label="Skor latih")
            ax.plot(tk["setelan"], tk["balanced_accuracy"], marker="v", label="Skor uji (cross validation)")
            ax.set_xlabel("Nilai k")
            ax.set_ylabel("Balanced accuracy")
            ax.legend()
            gambar(fig)
            st.write("ANN")
            st.dataframe(klf["tabel_ann"].drop(columns="p").round(3), hide_index=True)

with tab_klaster:
    st.write("Clustering tidak memakai label untuk belajar. Label RB / NRB cuma dipakai di akhir "
             "buat mengecek kecocokan kelompok (ARI dan NMI).")
    c1, c2 = st.columns([2, 1])
    mode_k = c1.radio("Jumlah klaster (K)", ["Otomatis (silhouette tertinggi)", "Tentukan sendiri"],
                      horizontal=True)
    k_manual = c2.number_input("K manual", 2, 10, 2, disabled=(mode_k != "Tentukan sendiri"))

    if st.button("Jalankan clustering", type="primary"):
        with st.spinner("Menghitung K-Means, Agglomerative, dan cross validation..."):
            st.session_state["klaster"] = {"sig": sig, **jalankan_klaster(X, y, mode_k, k_manual)}

    kl = st.session_state.get("klaster")
    if kl is not None and kl["sig"] != sig:
        kl = None
        st.info("Pengaturan data berubah. Jalankan ulang clustering.")

    if kl is None:
        st.info("Tekan tombol di atas untuk mulai.")
    else:
        K = kl["K"]
        st.subheader("Memilih K")
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        axes[0].plot(kl["rentang"], kl["inersia"], marker="o")
        axes[0].set_title("Elbow method (inertia)")
        axes[0].set_xlabel("Jumlah klaster (K)")
        axes[1].plot(kl["rentang"], kl["sil"], marker="o", color="tab:orange")
        axes[1].set_title("Silhouette")
        axes[1].set_xlabel("Jumlah klaster (K)")
        plt.tight_layout()
        gambar(fig)
        st.write(f"K dengan silhouette tertinggi: **{kl['k_terbaik']}**. K yang dipakai: **{K}**.")

        st.subheader("Perbandingan model (urut silhouette)")
        st.dataframe(kl["tabel"])

        st.subheader("Agglomerative: pilihan linkage")
        st.dataframe(kl["tabel_link"].round(3), hide_index=True)
        st.caption(f"Linkage terpilih: {kl['link_terbaik']} (kelompok terkecil minimal 5% dari data).")

        st.subheader("Visualisasi PCA 2D")
        st.caption(f"PC1 dan PC2 menangkap {kl['varians'][0]:.1f}% dan {kl['varians'][1]:.1f}% varians. "
                   "Clustering tetap dihitung dari semua fitur terpilih.")
        fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
        panel = [("Label asli (0 = NRB, 1 = RB)", kl["y_asli"]),
                 (f"K-Means (K={K})", kl["label_km"]),
                 (kl["nama_agg"], kl["label_agg"])]
        for ax, (judul, lab) in zip(axes, panel):
            ax.scatter(kl["titik"][:, 0], kl["titik"][:, 1], c=lab, s=12, alpha=0.6, cmap="tab10")
            ax.set_title(judul)
            ax.set_xlabel("PC1")
            ax.set_ylabel("PC2")
        plt.tight_layout()
        gambar(fig)

        s1, s2 = st.columns(2)
        with s1:
            st.write("Isi tiap kelompok K-Means menurut label asli")
            st.dataframe(crosstab(kl["label_km"], kl["y_asli"]))
        with s2:
            st.write(f"Isi tiap kelompok {kl['nama_agg']} menurut label asli")
            st.dataframe(crosstab(kl["label_agg"], kl["y_asli"]))

        st.subheader("Clustering dengan cross validation")
        st.dataframe(kl["cv"])
        st.caption("Kalau silhouette_uji hampir sama dengan silhouette_latih, kelompoknya stabil.")

        with st.expander("Dendrogram (ward)"):
            Z = linkage(kl["Xk"], method="ward")
            fig, ax = plt.subplots(figsize=(11, 4.5))
            dendrogram(Z, truncate_mode="lastp", p=20, show_leaf_counts=True,
                       leaf_rotation=90, leaf_font_size=9, ax=ax)
            ax.set_xlabel("Cabang (jumlah senyawa)")
            ax.set_ylabel("Jarak penggabungan")
            plt.tight_layout()
            gambar(fig)

with tab_prediksi:
    klf = st.session_state.get("klf")
    if klf is None or klf["sig"] != sig:
        st.info("Jalankan klasifikasi dulu di tab Klasifikasi. Model yang dipakai di sini adalah "
                "model dengan setelan terbaik dari tab itu.")
    else:
        kandidat = [n for n in klf["tabel"].index if n != "Baseline"]
        model_nama = st.selectbox("Model", kandidat, index=0)

        sumber = st.radio("Isi awal nilai fitur", ["Nilai tengah (median)", "Contoh dari data"], horizontal=True)
        if sumber == "Contoh dari data":
            idx = st.number_input("Nomor baris", 0, len(df_bersih) - 1, 0)
            awal = X.iloc[int(idx)]
            st.caption(f"Label asli senyawa ini: {NAMA_LABEL[int(y.iloc[int(idx)])]}")
        else:
            idx = -1
            awal = X.median()

        st.write(f"Isi {len(FITUR_TERPILIH)} deskriptor molekul:")
        nilai = {}
        kolom = st.columns(4)
        for i, c in enumerate(FITUR_TERPILIH):
            hitung = c in KOLOM_HITUNG
            nilai[c] = kolom[i % 4].number_input(
                c, value=float(awal[c]), step=1.0 if hitung else 0.01,
                format="%.0f" if hitung else "%.3f", key=f"in_{c}_{sumber}_{idx}")

        if st.button("Prediksi", type="primary"):
            jenis, p = klf["setelan"][model_nama]
            skala = StandardScaler().fit(X)
            model = buat_model(jenis, p).fit(skala.transform(X), y)
            baris_baru = skala.transform(pd.DataFrame([nilai])[FITUR_TERPILIH])
            hasil = int(model.predict(baris_baru)[0])
            if hasil == 1:
                st.success(f"**{NAMA_LABEL[1]}**")
            else:
                st.error(f"**{NAMA_LABEL[0]}**")
            if hasattr(model, "predict_proba"):
                peluang = model.predict_proba(baris_baru)[0, 1]
                st.metric("Peluang mudah terurai", f"{peluang * 100:.1f}%")
                st.progress(float(peluang))
            else:
                st.metric("Skor keputusan SVM", f"{model.decision_function(baris_baru)[0]:.3f}",
                          help="Positif condong ke RB, negatif condong ke NRB.")
            st.caption("Model dilatih ulang dari seluruh data bersih. Hasil ini perkiraan statistik, "
                       "bukan pengganti uji laboratorium.")
