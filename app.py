"""StressGuard AI - Streamlit app (UAS TIF16).

Run:  streamlit run app.py
Needs `stress_model.joblib` (saved by the notebook) in the same folder as this file.
"""
import os
import sys

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="StressGuard AI", page_icon="🌸", layout="wide")

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FILES = {"Logistic Regression (baseline)": "stress_lr.joblib",
               "Random Forest (pembanding)": "stress_rf.joblib"}
LEGACY_FILE = "stress_model.joblib"   # model tunggal dari versi lama
# Hasil uji dari notebook (dipakai jika model_results.json tidak ada)
DEFAULT_RESULTS = [
    {"model": "Logistic Regression (baseline)", "accuracy": 0.9988, "macro_f1": 0.9984},
    {"model": "Random Forest (pembanding)", "accuracy": 0.9989, "macro_f1": 0.9984},
]

# Urutan kolom HARUS sama dengan saat training di notebook
FEATURES = ["sleep_hours_per_day", "study_hours_per_week", "academic_pressure_score",
            "anxiety_score", "depression_score", "burnout_score",
            "attendance_rate", "missed_submissions_count"]

# ------------------------------------------------------------------ styling
CSS = """
<style>
@import url("https://fonts.googleapis.com/css2?family=Amatic+SC:wght@400;700&family=Courier+Prime:wght@400;700&display=swap");
:root{--pink:#c2456b;--ink:#2b2622;--muted:#6f655c;--paper:#fffdfa;--sand:#ebe6db;--cream:#fbf8f3;--note:#f3e4c6;--line:#e3ddd1;}
html,body,[class*="css"],.stApp{font-family:'Courier Prime',monospace;color:var(--ink);}
.stApp{background:var(--sand);}
header[data-testid="stHeader"]{display:none;}
#MainMenu,footer{visibility:hidden;}
.block-container{max-width:1040px;padding-top:0.6rem;padding-bottom:3rem;}

/* top bar */
.brand{display:flex;align-items:center;gap:.5rem;font-family:'Amatic SC',cursive;font-weight:700;font-size:2rem;letter-spacing:.02em;color:var(--ink);padding:.7rem 0 0 0;}
.brand .dot{color:var(--pink);font-size:1.6rem;}

/* tabs as nav */
div[data-baseweb="tab-list"]{gap:1.6rem;border-bottom:1px solid var(--line);justify-content:flex-end;margin-top:-2.6rem;}
button[data-baseweb="tab"]{background:transparent;padding:.4rem 0;height:auto;}
button[data-baseweb="tab"] p{font-family:'Courier Prime',monospace;font-size:.85rem;color:var(--muted);}
button[data-baseweb="tab"][aria-selected="true"] p{color:var(--ink);font-weight:700;}
div[data-baseweb="tab-highlight"]{background:var(--pink);}
div[data-baseweb="tab-border"]{display:none;}

/* typography */
h1.hero,h2.hero{font-family:'Amatic SC',cursive;font-weight:700;text-transform:uppercase;line-height:1;margin:.2rem 0 .8rem 0;color:var(--ink);}
h1.hero{font-size:3.4rem;} h2.hero{font-size:2.6rem;}
.lead{font-size:.95rem;line-height:1.65;color:var(--muted);max-width:560px;}
.eyebrow{font-size:.68rem;letter-spacing:.14em;text-transform:uppercase;color:var(--pink);font-weight:700;}

/* form card */
.st-key-form_card, div[data-testid="stVerticalBlockBorderWrapper"]:has(.st-key-form_card){background:var(--paper);}
.st-key-form_card{background:var(--paper);border:1px solid var(--line);border-radius:6px;padding:1.4rem 1.6rem 1.2rem 1.6rem;box-shadow:0 1px 0 rgba(0,0,0,.03);}
.card-title{display:flex;justify-content:space-between;align-items:center;font-weight:700;font-size:1rem;border-bottom:1px solid var(--line);padding-bottom:.9rem;margin-bottom:1rem;}
.card-title span{color:var(--pink);}
.sec{display:flex;align-items:center;gap:.6rem;margin:1.1rem 0 .6rem 0;font-size:.62rem;font-weight:700;letter-spacing:.14em;text-transform:uppercase;color:var(--pink);}
.sec:after{content:"";flex:1;border-top:1px solid var(--line);}
.fl{display:flex;justify-content:space-between;align-items:baseline;font-weight:700;font-size:.85rem;margin-top:.5rem;}
.fl .v{color:var(--pink);font-size:.8rem;white-space:nowrap;margin-left:.5rem;}
.fd{font-size:.8rem;color:var(--muted);margin:.15rem 0 .1rem 0;}

/* sliders */
div[data-testid="stSlider"]{padding-top:0;margin-bottom:-.3rem;}
div[data-testid="stSlider"] div[role="slider"]{background:#fff !important;border:2px solid var(--pink) !important;box-shadow:none !important;height:1.1rem;width:1.1rem;}
div[data-testid="stSlider"] [data-testid="stThumbValue"]{display:none;}
div[data-testid="stSlider"] [data-testid="stTickBarMin"],div[data-testid="stSlider"] [data-testid="stTickBarMax"]{font-size:.62rem;color:var(--muted);}

/* predict button */
div.stButton>button{width:100%;background:var(--pink);color:#fff;border:none;border-radius:4px;font-family:'Courier Prime',monospace;font-weight:700;padding:.65rem 1rem;margin-top:1rem;}
div.stButton>button:hover{background:#a93a5b;color:#fff;border:none;}

/* result note */
.note{position:relative;background:var(--note);border-radius:3px;padding:1.5rem 1.6rem 1.2rem 1.6rem;margin-top:1.2rem;box-shadow:0 2px 6px rgba(0,0,0,.06);}
.note:before{content:"";position:absolute;top:-14px;left:26%;width:78px;height:26px;background:#d9c7a5;opacity:.85;transform:rotate(-1.5deg);}
.note .tag{font-size:.58rem;letter-spacing:.1em;font-weight:700;text-transform:uppercase;color:var(--ink);}
.note .cat-l{font-size:.68rem;color:var(--muted);margin-top:.6rem;}
.note .cat{display:flex;justify-content:space-between;align-items:center;font-family:'Amatic SC',cursive;font-size:3.1rem;font-weight:700;text-transform:uppercase;line-height:1.1;}
.bar{display:flex;gap:.5rem;margin:.4rem 0 1rem 0;}
.bar i{flex:1;height:3px;background:#fff;opacity:.9;border-radius:2px;display:block;}
.bar i.on{background:#6b5a3c;opacity:1;}
.note p{font-size:.85rem;line-height:1.6;margin:.4rem 0;}
.note b.try{display:block;font-size:.8rem;margin-top:.8rem;}
.note ul{list-style:none;padding:0;margin:.4rem 0;}
.note li{font-size:.8rem;margin:.3rem 0;} .note li:before{content:"✓ ";color:var(--pink);}
.note .quote{font-family:'Amatic SC',cursive;font-size:1.7rem;text-transform:uppercase;color:var(--pink);margin:.8rem 0 .4rem 0;line-height:1.1;}
.note .disc{border-top:1px solid #dcc9a4;margin-top:.7rem;padding-top:.6rem;font-size:.68rem;color:var(--muted);line-height:1.5;}
.under{font-size:.7rem;color:var(--muted);margin-top:.5rem;line-height:1.5;}
.hero-wrap{background:var(--cream);margin:0 -9999px;padding:1.2rem 9999px 1.4rem 9999px;}
/* force tab + font visibility (Streamlit theme overrides) */
button[data-baseweb="tab"]{color:#6f655c !important;opacity:1 !important;}
button[data-baseweb="tab"] p,button[data-baseweb="tab"] div{color:#6f655c !important;opacity:1 !important;font-family:'Courier Prime',monospace !important;font-size:.9rem !important;}
button[data-baseweb="tab"][aria-selected="true"],button[data-baseweb="tab"][aria-selected="true"] p{color:#c2456b !important;font-weight:700 !important;}
.stApp p,.stApp li,.stApp label,.stApp .stMarkdown,.stApp div.stButton button,.stApp .fl span,.stApp .fd,.stApp .tag,.stApp .eyebrow,.stApp .sec,.stApp .disc,.stApp .under{font-family:'Courier Prime',monospace !important;}
.stApp h1.hero,.stApp h2.hero,.stApp .brand,.stApp .brand span,.stApp .note .cat,.stApp .note .cat span,.stApp .note .quote{font-family:'Amatic SC',cursive !important;}
div[data-testid="stSlider"] div[role="slider"] > div{display:none !important;}
div[data-testid="stSlider"] [data-testid="stThumbValue"],div[data-testid="stSlider"] [data-testid="stSliderThumbValue"]{display:none !important;}
div[data-testid="stSlider"] [data-testid="stTickBar"],div[data-testid="stSlider"] [data-testid="stSliderTickBar"],div[data-testid="stSlider"] [data-testid="stTickBarMin"],div[data-testid="stSlider"] [data-testid="stTickBarMax"],div[data-testid="stSlider"] [data-testid="stSliderTickBarMin"],div[data-testid="stSlider"] [data-testid="stSliderTickBarMax"]{display:none !important;}
.ticks{display:flex;justify-content:space-between;font-size:.62rem;color:#6f655c;margin:-.2rem 0 .3rem 0;}
</style>
"""
# Hapus baris kosong: Markdown mengakhiri blok HTML di baris kosong, lalu CSS tampil sebagai teks.
CSS = "\n".join(l for l in CSS.splitlines() if l.strip())
st.markdown(CSS, unsafe_allow_html=True)

# ------------------------------------------------------------------ model
def _sig(files):
    """Tanda waktu file, supaya cache ikut diperbarui saat file model baru diunggah."""
    return tuple((f, os.path.getmtime(os.path.join(HERE, f)))
                 for f in files if os.path.exists(os.path.join(HERE, f)))


@st.cache_resource(show_spinner=False)
def load_models(sig):
    """Return (models, errors). Errors are shown in the page instead of crashing the app."""
    found, errors = {}, []
    todo = {n: f for n, f in MODEL_FILES.items() if os.path.exists(os.path.join(HERE, f))}
    if not todo and os.path.exists(os.path.join(HERE, LEGACY_FILE)):
        todo = {"Model utama": LEGACY_FILE}
    for name, fn in todo.items():
        try:
            found[name] = joblib.load(os.path.join(HERE, fn))
        except Exception as e:  # biasanya beda versi scikit-learn
            errors.append(f"{fn}: {type(e).__name__}")
    return found, errors


@st.cache_data(show_spinner=False)
def load_results(sig):
    p = os.path.join(HERE, "model_results.json")
    if os.path.exists(p):
        try:
            return pd.read_json(p)
        except Exception:
            pass
    return pd.DataFrame(DEFAULT_RESULTS)


models, load_errors = load_models(_sig(list(MODEL_FILES.values()) + [LEGACY_FILE]))

CONTENT = {
    "Rendah": dict(
        icon="☀️",
        msg="Kondisimu terlihat cukup seimbang saat ini. Tetap jaga ritme tidur, belajar, dan istirahatmu.",
        tips=["Pertahankan jam tidur yang teratur", "Sisihkan waktu untuk hal yang kamu suka"],
        quote="Terus rawat dirimu dengan baik.",
    ),
    "Sedang": dict(
        icon="⛅",
        msg="Ada beban yang mungkin sedang terasa. Kamu boleh melambat dan membagi tugas menjadi langkah yang lebih kecil.",
        tips=["Pilih satu tugas kecil untuk dimulai", "Ambil jeda dan cerita ke orang tepercaya"],
        quote="Tidak semua harus selesai hari ini.",
    ),
    "Tinggi": dict(
        icon="🌧️",
        msg="Bebanmu tampak berat saat ini. Kamu tidak harus menghadapinya sendirian, dan meminta bantuan itu wajar.",
        tips=["Cerita ke teman, keluarga, atau dosen wali yang kamu percaya",
              "Pertimbangkan layanan konseling kampus atau tenaga profesional",
              "Kurangi satu kewajiban yang bisa ditunda dulu"],
        quote="Kamu layak mendapat dukungan.",
    ),
}
ORDER = ["Rendah", "Sedang", "Tinggi"]


def fmt(x, nd=0):
    return f"{x:.{nd}f}".replace(".", ",")


def note_html(tag, cat, probs=None, under=None):
    c = CONTENT[cat]
    bars = "".join(f'<i class="{"on" if k == cat else ""}"></i>' for k in ORDER)
    tips = "".join(f"<li>{t}</li>" for t in c["tips"])
    prob_html = ""
    if probs:
        prob_html = ('<div class="disc" style="border-top:none;padding-top:0">Keyakinan model: '
                     + " · ".join(f"{k} {probs[k]*100:.0f}%" for k in ORDER if k in probs) + "</div>")
    return (
        f'<div class="note"><div class="tag">{tag}</div>'
        f'<div class="cat-l">Kategori stres</div>'
        f'<div class="cat"><span>{cat}</span><span style="font-size:2rem">{c["icon"]}</span></div>'
        f'<div class="bar">{bars}</div>'
        f'<p>{c["msg"]}</p><b class="try">Yang bisa kamu coba:</b><ul>{tips}</ul>'
        f'<div class="quote">{c["quote"]}</div>{prob_html}'
        f'<div class="disc">Ini bukan diagnosis medis. Hasil tidak menggantikan penilaian psikolog atau tenaga kesehatan.</div></div>'
        + (f'<div class="under">{under}</div>' if under else "")
    )


def compare_html(preds):
    """preds: {model_name: (class, probs)}"""
    rows = ""
    for name, (cls, probs) in preds.items():
        pr = " · ".join(f"{k} {probs[k]*100:.0f}%" for k in ORDER if k in probs)
        rows += (f'<div style="margin:.55rem 0"><b>{name}</b><br>'
                 f'<span style="color:#c2456b;font-weight:700">{CONTENT[cls]["icon"]} {cls}</span>'
                 f'<span style="color:#6f655c;font-size:.72rem"> &nbsp;{pr}</span></div>')
    classes = {c for c, _ in preds.values()}
    if len(preds) < 2:
        verdict = ""
    elif len(classes) == 1:
        verdict = "Kedua model sepakat pada kategori yang sama."
    else:
        verdict = "Kedua model memberi kategori berbeda untuk input ini, artinya kondisimu ada di dekat batas dua kategori."
    return ('<div class="note" style="margin-top:1.4rem"><div class="tag">Perbandingan model</div>'
            + rows + (f'<div class="disc">{verdict}</div>' if verdict else "") + '</div>')


def slider_field(label, desc, key, vmin, vmax, default, step, unit_fmt, tick_fmt):
    """Label + value on one row, description, then slider (value shown in the label row)."""
    val = st.session_state.get(key, default)
    st.markdown(f'<div class="fl"><span>{label}</span><span class="v">{unit_fmt(val)}</span></div>'
                f'<div class="fd">{desc}</div>', unsafe_allow_html=True)
    out = st.slider(label, vmin, vmax, default, step=step, key=key,
                    label_visibility="collapsed", format=tick_fmt)
    st.markdown(f'<div class="ticks"><span>{tick_fmt % vmin}</span><span>{tick_fmt % vmax}</span></div>',
                unsafe_allow_html=True)
    return out


# ------------------------------------------------------------------ page
st.markdown('<div class="brand"><span class="dot">❀</span> StressGuard AI</div>', unsafe_allow_html=True)
tab_home, tab_check, tab_about = st.tabs(["Beranda", "Cek stres", "Tentang model"])

# ---- Beranda
with tab_home:
    st.markdown('<div class="eyebrow" style="margin-top:2rem">Deteksi dini stres mahasiswa</div>'
                '<h1 class="hero">Kenali bebanmu, sebelum jadi terlalu berat.</h1>'
                '<p class="lead">StressGuard AI membaca kebiasaan belajar dan kondisi emosionalmu, '
                'lalu memberi gambaran tingkat stres: Rendah, Sedang, atau Tinggi. '
                'Klik tab <b>Cek stres</b> di atas untuk memulai. Ini bukan diagnosis medis.</p>',
                unsafe_allow_html=True)
    st.markdown("<div class='note' style='max-width:520px;margin-top:2rem'>"
                "<div class='tag'>Cara kerja singkat</div>"
                "<ul><li>Atur slider sesuai yang kamu rasakan</li>"
                "<li>Tekan Prediksi</li>"
                "<li>Baca gambaran dan saran yang muncul</li></ul></div>", unsafe_allow_html=True)

# ---- Cek stres
with tab_check:
    st.markdown('<div class="eyebrow" style="margin-top:2rem">Cek stres</div>'
                '<h1 class="hero">Bagaimana kabarmu belakangan ini?</h1>'
                '<p class="lead">Sesuaikan slider dengan yang kamu rasakan, bukan yang diharapkan orang lain. '
                'Nilai awal hanyalah contoh. Ini bukan diagnosis medis.</p>', unsafe_allow_html=True)
    st.write("")

    left, right = st.columns([1.45, 1], gap="large")

    with left:
        with st.container(key="form_card"):
            st.markdown('<div class="card-title">Catatan keseharianmu <span>✎</span></div>', unsafe_allow_html=True)

            st.markdown('<div class="sec">Kebiasaan harian</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2, gap="large")
            with c1:
                sleep = slider_field("Jam tidur", "Rata-rata tidur per malam", "sleep", 4.0, 10.0, 6.5, 0.1,
                                     lambda v: f"{fmt(v,1)} jam", "%.0f jam")
            with c2:
                study = slider_field("Jam belajar", "Total jam belajar per minggu", "study", 2, 35, 24, 1,
                                     lambda v: f"{v} jam", "%d jam")

            st.markdown('<div class="sec">Beban akademik</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2, gap="large")
            with c1:
                pressure = slider_field("Tekanan akademik", "0 = ringan · 10 = sangat berat", "pressure", 0, 10, 7, 1,
                                        lambda v: f"{v} / 10", "%d")
            with c2:
                attend = slider_field("Kehadiran kuliah", "Seberapa sering kamu hadir", "attend", 0, 100, 85, 1,
                                      lambda v: f"{v}%", "%d%%")
            c1, c2 = st.columns(2, gap="large")
            with c1:
                missed = slider_field("Tugas terlewat", "Jumlah tugas yang terlewat", "missed", 0, 20, 2, 1,
                                      lambda v: f"{v}", "%d")

            st.markdown('<div class="sec">Kondisi emosional</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2, gap="large")
            with c1:
                anx = slider_field("Rasa cemas", "0 = ringan · 10 = sangat berat", "anx", 0, 10, 4, 1,
                                   lambda v: f"{v} / 10", "%d")
            with c2:
                dep = slider_field("Perasaan murung", "0 = ringan · 10 = sangat berat", "dep", 0, 10, 3, 1,
                                   lambda v: f"{v} / 10", "%d")
            c1, c2 = st.columns(2, gap="large")
            with c1:
                burn = slider_field("Kelelahan (burnout)", "0 = ringan · 10 = sangat berat", "burn", 0, 10, 5, 1,
                                    lambda v: f"{v} / 10", "%d")

            predict = st.button("Prediksi", use_container_width=True)

    with right:
        st.markdown('<div class="eyebrow" style="margin-top:.2rem">Ruang untuk memahami diri</div>'
                    '<h2 class="hero" style="margin-top:.4rem">Sebuah gambaran, bukan label.</h2>',
                    unsafe_allow_html=True)

        active = dict(models) if models else dict(st.session_state.get("models_up", {}))
        if load_errors and not active:
            import sklearn
            st.error("File model ada, tetapi gagal dibaca: " + "; ".join(load_errors) +
                     f". Penyebab paling umum: versi scikit-learn di server ({sklearn.__version__}, "
                     f"Python {sys.version.split()[0]}) berbeda dari versi di Colab saat model disimpan. "
                     "Samakan versi di requirements.txt dengan versi di Colab, lalu reboot app.")
        if not active and not load_errors:
            st.warning("Model belum ditemukan. Taruh `stress_lr.joblib` dan `stress_rf.joblib` "
                       "di folder yang sama dengan app.py (di GitHub jika memakai Streamlit Cloud), "
                       "atau unggah file itu di sini.")
            ups = st.file_uploader("Unggah file .joblib (boleh dua sekaligus)", type=["joblib"],
                                   accept_multiple_files=True)
            if ups:
                loaded = {}
                for f in ups:
                    nm = f.name.lower()
                    key = ("Logistic Regression (baseline)" if "lr" in nm or "logistic" in nm
                           else "Random Forest (pembanding)" if "rf" in nm or "forest" in nm
                           else f.name)
                    loaded[key] = joblib.load(f)
                st.session_state["models_up"] = loaded
                st.rerun()

        if predict and active:
            row = pd.DataFrame([[sleep, study, pressure, anx, dep, burn, attend, missed]], columns=FEATURES)
            preds = {}
            for nm, m in active.items():
                cls = str(m.predict(row)[0])
                probs = {str(c): float(p) for c, p in zip(m.classes_, m.predict_proba(row)[0])}
                preds[nm] = (cls, probs)
            st.session_state["result"] = preds

        res = st.session_state.get("result")
        if active and isinstance(res, dict) and res:
            first = next(iter(res.values()))
            if first[0] in CONTENT:
                st.markdown(note_html("Hasil prediksi · dari model", first[0], first[1],
                                      "Hasil dihitung dari nilai slider terakhir saat kamu menekan “Prediksi”."),
                            unsafe_allow_html=True)
                if len(res) > 1:
                    st.markdown(compare_html(res), unsafe_allow_html=True)
        else:
            st.markdown(note_html("Contoh hasil · bukan prediksi aktual", "Sedang", None,
                                  "Contoh di atas hanya menunjukkan tampilan hasil. Tekan “Prediksi” untuk hasil dari model."),
                        unsafe_allow_html=True)

# ---- Tentang model
with tab_about:
    st.markdown('<div class="eyebrow" style="margin-top:2rem">Tentang model</div>'
                '<h1 class="hero">Bagaimana model ini bekerja</h1>', unsafe_allow_html=True)
    st.markdown("""
- **Tugas:** klasifikasi tingkat stres mahasiswa menjadi Rendah, Sedang, atau Tinggi.
- **Data:** Student Early Stress Detection (Rishav Raj, Kaggle), 102.714 baris setelah pembersihan.
- **Fitur (8):** jam tidur, jam belajar, tekanan akademik, kecemasan, depresi, burnout, kehadiran, tugas terlewat.
- **Model:** Logistic Regression (baseline) dan Random Forest (pembanding), dituning dengan GridSearchCV.
- **Hasil uji:** lihat tabel perbandingan di bawah.
""")
    res_df = load_results(_sig(["model_results.json"])).copy()
    res_df = res_df.rename(columns={"model": "Model", "accuracy": "Accuracy", "macro_f1": "Macro-F1"})
    st.markdown('<div class="eyebrow" style="margin-top:1rem">Perbandingan model pada data uji</div>', unsafe_allow_html=True)
    st.dataframe(res_df.round(4), use_container_width=True, hide_index=True)
    st.bar_chart(res_df.set_index("Model")[["Accuracy", "Macro-F1"]].clip(lower=0.99))
    st.caption("Selisih kedua model sangat kecil, jadi model sederhana (Logistic Regression) sudah cukup. "
               "Sumbu grafik dipotong mulai 0,99 agar selisihnya terlihat.")

    st.markdown("""<div class='note' style='max-width:640px'><div class='tag'>Keterbatasan penting</div>
<p>Skor yang hampir sempurna kemungkinan karena label dibentuk dari skor kecemasan, depresi, dan burnout, 
yang berkorelasi hampir 1,00. Tanpa tiga fitur itu, akurasi turun menjadi sekitar 46%. 
Jadi hasil di aplikasi ini adalah gambaran kasar, bukan penilaian klinis, dan tidak menggantikan psikolog atau tenaga kesehatan.</p></div>""",
                unsafe_allow_html=True)
