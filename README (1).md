# Deteksi Stres Mahasiswa (Streamlit)

```bash
pip install -r requirements.txt
streamlit run app.py
```

Data: otomatis dicari di `final_student_dataset.csv` (folder app), jika tidak ada diunduh via kagglehub
(`rishavraj1232/student-early-stress-detection`; perlu internet, dan kredensial Kaggle bila diminta),
atau unggah CSV lewat sidebar. Jika `stress_model.joblib` ada, tab Prediksi langsung bisa dipakai.
