import io
import os

os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=ConvergenceWarning)

st.set_page_config(page_title="Prediksi Biodegradabilitas", page_icon="🧪", layout="wide")

NAMA_KOLOM = [
    "SpMax_L", "J_Z", "nHM", "F01[N-N]", "F04[C-N]", "NssssC", "nCb-", "C%", "nCp", "nO",
    "F03[C-N]", "SdssC", "HyWi_B", "LOC", "SM6_L", "F03[C-O]", "Me", "Mi", "nN-N", "nArNO2",
    "nCRX3", "SpPosA_B", "nCIR", "B01[C-Br]", "B03[C-Cl]", "N-073", "SpMax_A", "Psi_i_1d", "B04[C-Br]", "SdO",
    "TI2_L", "nCrt", "C-026", "F02[C-N]", "nHDon", "SpMax_B", "Psi_i_A", "nN", "SM6_B", "nArCOOR",
    "nX", "class",
]
TARGET = "biodegradable"
FITUR = NAMA_KOLOM[:-1]
KOLOM_HITUNG = [
    "nHM", "F01[N-N]", "F04[C-N]", "NssssC", "nCb-", "nCp", "nO", "F03[C-N]",
    "F03[C-O]", "nN-N", "nArNO2", "nCRX3", "nCIR", "B01[C-Br]", "B03[C-Cl]", "N-073",
    "B04[C-Br]", "nCrt", "C-026", "F02[C-N]", "nHDon", "nN", "nArCOOR", "nX",
]
KOLOM_KONTINU = [c for c in FITUR if c not in KOLOM_HITUNG]

BATAS_ANOMALI = 3
BATAS_PENGARUH = 0.10
MIN_FITUR = 20
FILE_MODEL = "model_biodeg.joblib"
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def baca_csv(sumber):
    d = pd.read_csv(sumber, sep=";", header=None)
    if d.shape[1] != 42:
        raise ValueError(f"Kolom harusnya 42, tapi kebaca {d.shape[1]}. Cek separator dan isi file.")
    d.columns = NAMA_KOLOM
    d[TARGET] = d["class"].map({"NRB": 0, "RB": 1})
    if d[TARGET].isna().any():
        raise ValueError("Isi kolom class harusnya cuma RB atau NRB.")
    d[TARGET] = d[TARGET].astype(int)
    return d.drop(columns="class")


def bersihkan(df):
    neg = (df[KOLOM_HITUNG] < 0).any(axis=1)
    c_salah = (df["C%"] < 0) | (df["C%"] > 100)
    error = neg | c_salah | df.isna().any(axis=1) | df.duplicated()
    q1, q3 = df[KOLOM_KONTINU].quantile(0.25), df[KOLOM_KONTINU].quantile(0.75)
    iqr = q3 - q1
    cek = [c for c in KOLOM_KONTINU if iqr[c] > 0]
    ekstrem = (df[cek] < q1[cek] - 3 * iqr[cek]) | (df[cek] > q3[cek] + 3 * iqr[cek])
    anomali = ekstrem.sum(axis=1) >= BATAS_ANOMALI
    return df.loc[~(error | anomali)].reset_index(drop=True)


def pilih_fitur(d):
    pearson = d[FITUR].corrwith(d[TARGET], method="pearson")
    spearman = d[FITUR].corrwith(d[TARGET], method="spearman")
    pengaruh = pd.concat([pearson, spearman], axis=1).abs().max(axis=1).fillna(0)
    pengaruh = pengaruh.sort_values(ascending=False)
    terpilih = pengaruh.index[pengaruh >= BATAS_PENGARUH].tolist()
    if len(terpilih) < MIN_FITUR:
        terpilih = pengaruh.index[:MIN_FITUR].tolist()
    return [c for c in FITUR if c in terpilih], pengaruh


def skor_cv(buat_model, X, y):
    bacc = []
    for i_latih, i_uji in CV.split(X, y):
        skala = StandardScaler().fit(X.iloc[i_latih])
        m = buat_model()
        m.fit(skala.transform(X.iloc[i_latih]), y.iloc[i_latih])
        bacc.append(balanced_accuracy_score(y.iloc[i_uji], m.predict(skala.transform(X.iloc[i_uji]))))
    return float(np.mean(bacc))


def kandidat():
    out = []
    for C in (0.1, 1, 10):
        out.append(("SVM", f"linear | C={C}",
                    lambda C=C: SVC(kernel="linear", C=C, class_weight="balanced")))
        for g in (0.001, 0.01, 0.1, "scale"):
            out.append(("SVM", f"rbf | C={C} | gamma={g}",
                        lambda C=C, g=g: SVC(kernel="rbf", C=C, gamma=g, class_weight="balanced")))
    for k in range(1, 31):
        out.append(("KNN", f"k={k}", lambda k=k: KNeighborsClassifier(n_neighbors=k)))
    for n in (3, 5, 7, 10):
        out.append(("ANN", f"{n} neuron",
                    lambda n=n: MLPClassifier(hidden_layer_sizes=(n,), activation="logistic",
                                              alpha=0.01, max_iter=2000, random_state=42)))
    return out


def latih(df_mentah, progres=None):
    d = bersihkan(df_mentah)
    fitur, pengaruh = pilih_fitur(d)
    X, y = d[fitur], d[TARGET]
    daftar = kandidat()
    hasil = []
    for i, (algo, label, buat) in enumerate(daftar):
        hasil.append({"algoritma": algo, "setelan": label, "balanced_accuracy": skor_cv(buat, X, y), "buat": buat})
        if progres:
            progres((i + 1) / len(daftar))
    terbaik_per_algo = {}
    for h in hasil:
        if h["algoritma"] not in terbaik_per_algo or h["balanced_accuracy"] > terbaik_per_algo[h["algoritma"]]["balanced_accuracy"]:
            terbaik_per_algo[h["algoritma"]] = h
    juara = max(terbaik_per_algo.values(), key=lambda h: h["balanced_accuracy"])
    skala = StandardScaler().fit(X)
    model = juara["buat"]()
    if juara["algoritma"] == "SVM":
        # SVM tidak punya peluang bawaan, jadi dikalibrasi supaya bisa menampilkan persen keyakinan
        model = CalibratedClassifierCV(model, method="sigmoid", cv=5)
    model.fit(skala.transform(X), y)
    return {
        "model": model, "skala": skala, "fitur": fitur,
        "algoritma": juara["algoritma"], "setelan": juara["setelan"],
        "balanced_accuracy": juara["balanced_accuracy"],
        "ringkasan": [{"algoritma": a, "setelan": h["setelan"], "balanced_accuracy": round(h["balanced_accuracy"], 3)}
                      for a, h in terbaik_per_algo.items()],
        "median": X.median().to_dict(), "min": X.min().to_dict(), "max": X.max().to_dict(),
        "contoh": d[fitur + [TARGET]].copy(), "n_data": len(d),
        "pengaruh": pengaruh.to_dict(),
    }


def prediksi(paket, X_baru):
    X_baru = X_baru[paket["fitur"]].astype(float)
    p = paket["model"].predict_proba(paket["skala"].transform(X_baru))[:, 1]
    return p  # peluang RB


def tulis_hasil(p_rb):
    if p_rb >= 0.5:
        st.success(f"### Mudah terurai (RB)\nKeyakinan model: **{p_rb * 100:.1f}%**")
    else:
        st.error(f"### Tidak mudah terurai (NRB)\nKeyakinan model: **{(1 - p_rb) * 100:.1f}%**")
    st.progress(float(p_rb), text=f"Peluang RB {p_rb * 100:.1f}%  |  Peluang NRB {(1 - p_rb) * 100:.1f}%")


# ---------------------------------------------------------------- tampilan
st.title("Prediksi biodegradabilitas senyawa")
st.caption("Tubes AI · QSAR Biodegradation (UCI ID 254) · Ikfina Arzaqi · IK-2D")

with st.sidebar:
    st.header("Data latih")
    unggahan = st.file_uploader("File biodeg.csv", type=["csv"])
    jalur = st.text_input("Atau alamat file di komputer", value="biodeg.csv")
    ulang = st.button("Latih ulang model")

paket = None
if not ulang and os.path.exists(FILE_MODEL) and unggahan is None:
    try:
        paket = joblib.load(FILE_MODEL)
    except Exception:
        paket = None

if paket is None:
    sumber = None
    if unggahan is not None:
        sumber = io.BytesIO(unggahan.getvalue())
    elif os.path.exists(jalur):
        sumber = jalur
    if sumber is None:
        st.info("Unggah `biodeg.csv` di panel kiri (atau taruh di folder yang sama dengan aplikasi). "
                "Model dilatih sekali saja, lalu disimpan ke `model_biodeg.joblib` supaya pembukaan berikutnya cepat.")
        st.stop()
    try:
        mentah = baca_csv(sumber)
    except Exception as e:
        st.error(str(e))
        st.stop()
    bar = st.progress(0.0, text="Melatih dan memilih model terbaik (sekitar 1-2 menit)...")
    paket = latih(mentah, progres=lambda v: bar.progress(v, text="Melatih dan memilih model terbaik..."))
    bar.empty()
    joblib.dump(paket, FILE_MODEL)

fitur = paket["fitur"]

with st.sidebar:
    st.divider()
    st.subheader("Model yang dipakai")
    st.write(f"**{paket['algoritma']}** ({paket['setelan']})")
    st.write(f"Balanced accuracy CV: **{paket['balanced_accuracy']:.3f}**")
    st.write(f"Fitur: **{len(fitur)}** · Data latih: **{paket['n_data']}** senyawa")
    st.dataframe(pd.DataFrame(paket["ringkasan"]), hide_index=True)

tab1, tab2 = st.tabs(["Satu senyawa", "Banyak senyawa (CSV)"])

with tab1:
    st.write("Isi nilai deskriptor molekul, lalu klik **Prediksi**. Kolom yang tidak diubah memakai nilai tengah (median) data latih.")

    c1, c2 = st.columns([3, 1])
    with c2:
        idx = st.number_input("Baris contoh dari dataset", min_value=0, max_value=len(paket["contoh"]) - 1, value=0, step=1)
        if st.button("Isi dengan contoh ini"):
            baris = paket["contoh"].iloc[int(idx)]
            for f in fitur:
                st.session_state[f"in_{f}"] = float(baris[f])
            st.session_state["kunci_asli"] = "RB" if baris[TARGET] == 1 else "NRB"
        if st.button("Reset ke median"):
            for f in fitur:
                st.session_state[f"in_{f}"] = float(paket["median"][f])
            st.session_state.pop("kunci_asli", None)

    for f in fitur:
        st.session_state.setdefault(f"in_{f}", float(paket["median"][f]))

    urut = sorted(fitur, key=lambda f: -paket["pengaruh"][f])
    kolom = st.columns(4)
    for i, f in enumerate(urut):
        with kolom[i % 4]:
            st.number_input(f, key=f"in_{f}", format="%.4f" if f not in KOLOM_HITUNG else "%.0f",
                            step=None if f not in KOLOM_HITUNG else 1.0,
                            help=f"Rentang di data latih: {paket['min'][f]:.3g} sampai {paket['max'][f]:.3g}")

    if st.button("Prediksi", type="primary"):
        x = pd.DataFrame([{f: st.session_state[f"in_{f}"] for f in fitur}])
        luar = [f for f in fitur if not (paket["min"][f] <= x.loc[0, f] <= paket["max"][f])]
        tulis_hasil(float(prediksi(paket, x)[0]))
        if "kunci_asli" in st.session_state:
            st.caption(f"Label asli contoh yang diisi tadi: {st.session_state['kunci_asli']}")
        if luar:
            st.warning("Nilai di luar rentang data latih, prediksi kurang bisa diandalkan: " + ", ".join(luar))

with tab2:
    st.write("Upload CSV berisi banyak senyawa. Format yang diterima: file seperti `biodeg.csv` "
             "(42 kolom, pemisah `;`, tanpa judul) atau CSV dengan baris judul yang memuat nama fitur "
             f"({len(fitur)} kolom fitur terpilih, pemisah `,` atau `;`).")
    banyak = st.file_uploader("CSV senyawa", type=["csv"], key="batch")
    if banyak is not None:
        isi = banyak.getvalue()
        try:
            d = pd.read_csv(io.BytesIO(isi), sep=None, engine="python")
            if not set(fitur).issubset(d.columns):
                d = baca_csv(io.BytesIO(isi))
            hilang = [f for f in fitur if f not in d.columns]
            if hilang:
                st.error("Kolom belum lengkap: " + ", ".join(hilang))
            else:
                p = prediksi(paket, d)
                keluar = pd.DataFrame({
                    "prediksi": np.where(p >= 0.5, "RB", "NRB"),
                    "peluang_RB": p.round(3),
                })
                hasil = pd.concat([keluar, d[fitur].reset_index(drop=True)], axis=1)
                st.dataframe(hasil, use_container_width=True)
                st.download_button("Unduh hasil (CSV)", hasil.to_csv(index=False).encode("utf-8"),
                                   file_name="hasil_prediksi.csv", mime="text/csv")
        except Exception as e:
            st.error(f"Gagal membaca file: {e}")
