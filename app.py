"""Streamlit app: Deteksi Dini Stres Mahasiswa (dari notebook Stress_Detection.ipynb)."""
import glob, os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import streamlit as st
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay,
                             accuracy_score, f1_score)

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
MODEL_FILE = "stress_model.joblib"
KAGGLE_ID = "rishavraj1232/student-early-stress-detection"
EXCLUDE_SOURCES = ["mental_health"]
ORDER = ["Rendah", "Sedang", "Tinggi"]
COLORS = {"Rendah": "#2e9e6b", "Sedang": "#e0a526", "Tinggi": "#d64545"}

FEATURES = ["sleep_hours_per_day", "study_hours_per_week", "academic_pressure_score",
            "anxiety_score", "depression_score", "burnout_score",
            "attendance_rate", "missed_submissions_count"]

# label, min, max, default, step
FIELDS = {
    "sleep_hours_per_day":      ("Jam tidur per hari", 4.0, 10.0, 6.6, 0.1),
    "study_hours_per_week":     ("Jam belajar per minggu", 2.0, 35.0, 19.5, 0.5),
    "academic_pressure_score":  ("Tekanan akademik (0-10)", 0.0, 10.0, 6.0, 0.1),
    "anxiety_score":            ("Skor kecemasan (0-10)", 0.0, 10.0, 6.4, 0.1),
    "depression_score":         ("Skor depresi (0-10)", 0.0, 10.0, 5.8, 0.1),
    "burnout_score":            ("Skor burnout (0-10)", 0.0, 10.0, 6.1, 0.05),
    "attendance_rate":          ("Tingkat kehadiran (%)", 0.0, 100.0, 70.5, 0.5),
    "missed_submissions_count": ("Tugas yang terlewat", 0, 20, 2, 1),
}

st.set_page_config(page_title="Deteksi Stres Mahasiswa", page_icon="🧠", layout="wide")


# ---------------------------------------------------------------- data ----
def find_csv():
    """Cari CSV: folder lokal dulu, lalu unduh dari Kaggle."""
    local = glob.glob("final_student_dataset.csv") + glob.glob("data/*.csv")
    for f in local:
        if all(c in pd.read_csv(f, nrows=0).columns for c in FEATURES):
            return f
    import kagglehub
    path = kagglehub.dataset_download(KAGGLE_ID)
    cands = []
    for f in glob.glob(os.path.join(path, "**", "*.csv"), recursive=True):
        if all(c in pd.read_csv(f, nrows=0).columns for c in FEATURES):
            cands.append((os.path.getsize(f), f))
    if not cands:
        raise FileNotFoundError("Tidak ada CSV yang memuat 8 fitur.")
    return max(cands)[1]


def build_frame(raw: pd.DataFrame):
    """Replikasi langkah preprocessing di notebook."""
    info = {"baris_awal": len(raw)}
    if "source_dataset" in raw.columns and EXCLUDE_SOURCES:
        raw = raw[~raw["source_dataset"].isin(EXCLUDE_SOURCES)].reset_index(drop=True)
    info["setelah_filter_sumber"] = len(raw)

    stress_cols = [c for c in raw.columns if "stress" in c.lower() and c not in FEATURES]
    prio = ([c for c in stress_cols if "3class" in c.lower()]
            or [c for c in stress_cols if any(k in c.lower() for k in ["label", "category", "class"])])
    target = (prio or stress_cols or [None])[0]
    if target is None:
        raise ValueError("Kolom label stres tidak ditemukan.")
    s = raw[target]
    if s.dtype == object or s.nunique() <= 5:
        if pd.api.types.is_numeric_dtype(s) and s.nunique() == 3:
            label = s.map(dict(zip(sorted(s.dropna().unique()), ORDER)))
        else:
            label = s.astype(str)
    else:
        label = pd.qcut(s, 3, labels=ORDER, duplicates="drop")
    df = raw[FEATURES].copy()
    df["stress_class"] = label.values
    info["kolom_target"] = target
    info["duplikat"] = int(df.duplicated().sum())
    df = df.drop_duplicates().dropna(subset=["stress_class"]).reset_index(drop=True)
    info["baris_akhir"] = len(df)
    return df, info


@st.cache_data(show_spinner="Memuat dataset...")
def load_data(upload_bytes=None):
    if upload_bytes is not None:
        import io
        raw = pd.read_csv(io.BytesIO(upload_bytes))
        src = "upload"
    else:
        path = find_csv()
        raw = pd.read_csv(path)
        src = os.path.basename(path)
    df, info = build_frame(raw)
    info["sumber"] = src
    return df, info


# --------------------------------------------------------------- model ----
@st.cache_resource(show_spinner="Melatih model (GridSearchCV)... sekitar 1-3 menit")
def train_models(df: pd.DataFrame):
    X, y = df[FEATURES], df["stress_class"].astype(str)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y,
                                              random_state=RANDOM_STATE)
    prep = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                                                ("sc", StandardScaler())]), FEATURES)])
    n = min(50_000, len(X_tr))
    idx = X_tr.sample(n, random_state=RANDOM_STATE).index
    grids = {
        "Logistic Regression (baseline)": (
            LogisticRegression(max_iter=1000, class_weight="balanced"),
            {"clf__C": [0.1, 1, 10]}),
        "Random Forest (pembanding)": (
            RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
            {"clf__n_estimators": [100, 200], "clf__max_depth": [None, 10, 20]}),
    }
    models, rows, params = {}, [], {}
    for name, (clf, grid) in grids.items():
        pipe = Pipeline([("prep", prep), ("clf", clf)])
        gs = GridSearchCV(pipe, grid, cv=3, scoring="f1_macro", n_jobs=-1)
        gs.fit(X_tr.loc[idx], y_tr.loc[idx])
        m = gs.best_estimator_.fit(X_tr, y_tr)
        models[name] = m
        params[name] = gs.best_params_
        p = m.predict(X_te)
        rows.append({"Model": name, "Accuracy": accuracy_score(y_te, p),
                     "Macro F1": f1_score(y_te, p, average="macro"),
                     "Weighted F1": f1_score(y_te, p, average="weighted")})
    res = pd.DataFrame(rows)
    best_name = res.sort_values("Macro F1").iloc[-1]["Model"]
    return dict(models=models, results=res, best=best_name, params=params,
                X_train=X_tr, X_test=X_te, y_train=y_tr, y_test=y_te)


@st.cache_resource
def load_saved_model():
    return joblib.load(MODEL_FILE) if os.path.exists(MODEL_FILE) else None


# ------------------------------------------------------------- sidebar ----
st.sidebar.title("🧠 Deteksi Stres Mahasiswa")
st.sidebar.caption("Klasifikasi tingkat stres (Rendah / Sedang / Tinggi) dari 8 fitur.")
upload = st.sidebar.file_uploader("Opsional: unggah CSV dataset sendiri", type="csv")
load_btn = st.sidebar.button("📥 Muat data & latih model", width="stretch")
if load_btn:
    st.session_state["ready"] = True
ready = st.session_state.get("ready", False)

data = bundle = None
if ready:
    try:
        data, info = load_data(upload.getvalue() if upload else None)
        bundle = train_models(data)
    except Exception as e:
        st.sidebar.error(f"Gagal memuat data: {e}")
        st.session_state["ready"] = False

saved = load_saved_model()
active_model, active_name = None, None
if bundle:
    names = list(bundle["models"])
    choice = st.sidebar.selectbox("Model untuk prediksi", names, index=names.index(bundle["best"]))
    active_model, active_name = bundle["models"][choice], choice
elif saved is not None:
    active_model, active_name = saved, f"{MODEL_FILE} (tersimpan)"
    st.sidebar.success(f"Memakai {MODEL_FILE}")

tab_pred, tab_eda, tab_eval, tab_check = st.tabs(
    ["🔮 Prediksi", "📊 Eksplorasi Data", "🏁 Evaluasi Model", "🔍 Validasi Label"])

NEED = "Klik **Muat data & latih model** di sidebar untuk membuka halaman ini."

# ---------------------------------------------------------- prediction ----
with tab_pred:
    st.subheader("Prediksi tingkat stres")
    if active_model is None:
        st.info("Belum ada model. Letakkan `stress_model.joblib` di folder app, "
                "atau klik **Muat data & latih model** di sidebar.")
    else:
        st.caption(f"Model aktif: **{active_name}**")
        cols = st.columns(4)
        vals = {}
        for i, f in enumerate(FEATURES):
            lab, lo, hi, de, stp = FIELDS[f]
            with cols[i % 4]:
                vals[f] = st.slider(lab, lo, hi, de, stp, key=f)
        if st.button("Prediksi", type="primary"):
            x = pd.DataFrame([vals])[FEATURES]
            pred = active_model.predict(x)[0]
            proba = pd.Series(active_model.predict_proba(x)[0], index=active_model.classes_)
            proba = proba.reindex([c for c in ORDER if c in proba.index])
            c1, c2 = st.columns([1, 2])
            with c1:
                st.markdown(f"<div style='padding:1.2rem;border-radius:12px;text-align:center;"
                            f"background:{COLORS.get(pred, '#888')}22;border:2px solid {COLORS.get(pred, '#888')}'>"
                            f"<div style='font-size:.9rem'>Tingkat stres</div>"
                            f"<div style='font-size:2.2rem;font-weight:700;color:{COLORS.get(pred, '#888')}'>{pred}</div>"
                            f"</div>", unsafe_allow_html=True)
            with c2:
                fig, ax = plt.subplots(figsize=(5, 2))
                ax.barh(proba.index, proba.values, color=[COLORS.get(c, "#888") for c in proba.index])
                ax.set_xlim(0, 1); ax.set_xlabel("Probabilitas")
                for i, v in enumerate(proba.values):
                    ax.text(min(v + .02, .85), i, f"{v:.1%}", va="center")
                st.pyplot(fig)
            st.caption("Alat bantu skrining dari data sintetis/gabungan, bukan diagnosis. "
                       "Jika Anda atau seseorang merasa tertekan, bicarakan dengan konselor atau tenaga profesional.")

# ----------------------------------------------------------------- EDA ----
with tab_eda:
    if data is None:
        st.info(NEED)
    else:
        st.subheader("Ringkasan dataset")
        m = st.columns(4)
        m[0].metric("Baris awal", f"{info['baris_awal']:,}")
        m[1].metric("Setelah filter sumber", f"{info['setelah_filter_sumber']:,}")
        m[2].metric("Duplikat dihapus", f"{info['duplikat']:,}")
        m[3].metric("Baris akhir", f"{info['baris_akhir']:,}")
        st.caption(f"Sumber: {info['sumber']} · kolom target: `{info['kolom_target']}`")
        with st.expander("Contoh data & statistik deskriptif"):
            st.dataframe(data.head(20), width="stretch")
            st.dataframe(data[FEATURES].describe().T, width="stretch")

        a, b = st.columns(2)
        with a:
            st.markdown("**Distribusi kelas stres**")
            vc = data["stress_class"].value_counts().reindex(ORDER).dropna()
            fig, ax = plt.subplots(figsize=(5, 3.2))
            ax.bar(vc.index, vc.values, color=[COLORS[c] for c in vc.index]); ax.set_ylabel("Jumlah")
            st.pyplot(fig)
        with b:
            st.markdown("**Korelasi antar fitur**")
            fig, ax = plt.subplots(figsize=(5.5, 4))
            sns.heatmap(data[FEATURES].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax,
                        annot_kws={"size": 6}); plt.xticks(fontsize=6); plt.yticks(fontsize=6)
            st.pyplot(fig)

        st.markdown("**Distribusi fitur per kelas**")
        feat = st.multiselect("Fitur", FEATURES, default=["anxiety_score", "burnout_score", "sleep_hours_per_day"])
        if feat:
            fig, axes = plt.subplots(1, len(feat), figsize=(4.5 * len(feat), 3.5), squeeze=False)
            for ax, col in zip(axes[0], feat):
                sns.boxplot(data=data, x="stress_class", y=col, order=ORDER, palette=COLORS, ax=ax)
                ax.set_title(col, fontsize=10)
            plt.tight_layout(); st.pyplot(fig)
        if st.checkbox("Tampilkan histogram semua fitur"):
            fig = data[FEATURES].hist(bins=30, figsize=(14, 8)).ravel()[0].figure
            plt.tight_layout(); st.pyplot(fig)

# ---------------------------------------------------------- evaluation ----
with tab_eval:
    if bundle is None:
        st.info(NEED)
    else:
        st.subheader("Perbandingan model")
        st.dataframe(bundle["results"].round(4), width="stretch", hide_index=True)
        st.success(f"Model terbaik (Macro F1): **{bundle['best']}**")
        st.json(bundle["params"], expanded=False)

        pick = st.radio("Detail model", list(bundle["models"]), horizontal=True)
        model = bundle["models"][pick]
        pred = model.predict(bundle["X_test"])
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Classification report**")
            rep = pd.DataFrame(classification_report(bundle["y_test"], pred, output_dict=True)).T
            st.dataframe(rep.round(4), width="stretch")
        with c2:
            st.markdown("**Confusion matrix**")
            fig, ax = plt.subplots(figsize=(4.5, 4))
            ConfusionMatrixDisplay(confusion_matrix(bundle["y_test"], pred, labels=model.classes_),
                                   display_labels=model.classes_).plot(cmap="Blues", ax=ax)
            st.pyplot(fig)

        st.markdown("**Feature importance (Random Forest)**")
        rf = bundle["models"]["Random Forest (pembanding)"]
        imp = pd.Series(rf.named_steps["clf"].feature_importances_, index=FEATURES).sort_values()
        fig, ax = plt.subplots(figsize=(7, 3.5)); imp.plot.barh(ax=ax, color="steelblue")
        plt.tight_layout(); st.pyplot(fig)

# ------------------------------------------------------ label diagnosis ----
with tab_check:
    if bundle is None:
        st.info(NEED)
    else:
        st.subheader("Mengapa akurasinya hampir 100%?")
        st.write("Dua uji untuk mengecek apakah label dibuat dari aturan sederhana "
                 "(kebocoran label) sehingga model terlalu mudah.")
        tree = DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE).fit(
            bundle["X_train"], bundle["y_train"])
        st.metric("Akurasi pohon keputusan kedalaman 3", f"{tree.score(bundle['X_test'], bundle['y_test']):.4f}")
        st.code(export_text(tree, feature_names=FEATURES))

        ablate = [f for f in FEATURES if f not in ["anxiety_score", "depression_score", "burnout_score"]]
        rf_abl = RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                        random_state=RANDOM_STATE, n_jobs=-1).fit(
            bundle["X_train"][ablate], bundle["y_train"])
        p = rf_abl.predict(bundle["X_test"][ablate])
        c1, c2 = st.columns(2)
        c1.metric("Akurasi tanpa anxiety/depression/burnout", f"{accuracy_score(bundle['y_test'], p):.4f}")
        c2.metric("Macro F1 tanpa fitur tsb", f"{f1_score(bundle['y_test'], p, average='macro'):.4f}")
        st.warning("Jika akurasi turun drastis tanpa 3 skor psikologis, label hampir pasti diturunkan "
                   "dari skor-skor tersebut. Model belajar aturan pelabelan, bukan pola stres yang sebenarnya.")

        if st.button("💾 Simpan model terbaik ke stress_model.joblib"):
            joblib.dump(bundle["models"][bundle["best"]], MODEL_FILE)
            st.success(f"Tersimpan: {MODEL_FILE}. Lain kali halaman Prediksi langsung bisa dipakai tanpa melatih ulang.")
