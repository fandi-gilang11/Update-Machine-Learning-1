import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load Model dan Scaler yang sudah disimpan tadi
model = joblib.load('knn_model.pkl')
scaler = joblib.load('scaler.pkl')

# 2. Konfigurasi Halaman & Judul Aplikasi
st.set_page_config(page_title="Prediksi Penyakit Jantung", page_icon="❤️")
st.title("❤️ Aplikasi Prediksi Risiko Penyakit Jantung")
st.write("Masukkan data klinis pasien di bawah ini untuk mengetahui tingkat risiko. Arahkan kursor ke ikon **(?)** untuk melihat penjelasan tiap istilah medis.")

# 3. Form Input Data Pasien 
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Usia", min_value=1, max_value=120, value=50, help="Usia pasien dalam tahun.")
    sex = st.selectbox("Jenis Kelamin", options=[1, 0], format_func=lambda x: "Pria" if x == 1 else "Wanita")
    cp = st.slider("Tipe Nyeri Dada (0-3)", 0, 3, 1, help="0: Asimptomatik (Tidak ada gejala nyeri), 1: Nyeri angina atipikal, 2: Nyeri non-angina, 3: Angina tipikal")
    trestbps = st.number_input("Tekanan Darah Saat Istirahat (mm Hg)", 80, 200, 120, help="Tekanan darah sistolik pasien (angka bagian atas) saat pasien kondisi istirahat.")
    chol = st.number_input("Kolesterol Serum (mg/dl)", 100, 600, 200, help="Kadar total kolesterol dalam mg/dl.")
    fbs = st.selectbox("Gula Darah Puasa > 120 mg/dl", options=[1, 0], format_func=lambda x: "Ya" if x == 1 else "Tidak", help="Apakah kadar gula darah puasa lebih dari 120 mg/dl? Ini bisa menjadi indikasi diabetes pradiabetes.")
    restecg = st.slider("Hasil EKG Istirahat (0-2)", 0, 2, 1, help="0: Normal, 1: Ada kelainan gelombang ST-T, 2: Menunjukkan kemungkinan atau kepastian hipertrofi ventrikel kiri")

with col2:
    thalach = st.number_input("Detak Jantung Maksimum", 60, 220, 150, help="Detak jantung maksimum yang dicapai pasien selama pengujian.")
    exang = st.selectbox("Angina Akibat Olahraga", options=[1, 0], format_func=lambda x: "Ya" if x == 1 else "Tidak", help="Apakah pasien mengalami rasa nyeri dada berlebih ketika dipicu oleh aktivitas fisik/olahraga?")
    oldpeak = st.number_input("Depresi ST (Oldpeak)", 0.0, 6.0, 1.0, help="Penurunan segmen ST pada EKG yang dipicu oleh olahraga dibandingkan saat istirahat. Mengindikasikan adanya stres pada jantung.")
    slope = st.slider("Kemiringan Segmen ST (0-2)", 0, 2, 1, help="Kemiringan segmen ST saat latihan puncak. 0: Menurun (indikasi buruk), 1: Datar, 2: Menanjak (lebih sehat)")
    ca = st.slider("Jumlah Pembuluh Darah Utama (0-4)", 0, 4, 0, help="Jumlah pembuluh darah utama (biasanya 0-3) yang terdeteksi pewarna pada fluoroskopi. Semakin banyak pembuluh darah bebas halangan, semakin baik.")
    thal = st.slider("Hasil Thallium Test (0-3)", 0, 3, 2, help="Tes aliran darah ke jantung. 1: Cacat tetap, 2: Normal, 3: Cacat reversibel (area jantung kurang darah tapi dapat kembali normal)")

st.divider()

# 4. Tombol Prediksi
if st.button("Cek Hasil Prediksi", type="primary", use_container_width=True):
    # Susun data jadi array
    input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]])
    
    # Preprocessing (Scaling)
    input_scaled = scaler.transform(input_data)
    
    # Prediksi Label (0 atau 1)
    prediction = model.predict(input_scaled)
    # Prediksi Probabilitas
    prediction_proba = model.predict_proba(input_scaled)
    
    # Tampilkan Hasil
    st.subheader("Hasil Diagnosis:")
    
    if prediction[0] == 1:
        risk_prob = prediction_proba[0][1] * 100 # Persentase probabilitas sakit
        st.error("⚠️ PASIEN BERISIKO PENYAKIT JANTUNG")
        
        # Tampilkan visual persentase metrik & bar
        st.metric(label="Tingkat Keyakinan Model (Risiko Tinggi)", value=f"{risk_prob:.1f}%")
        st.progress(risk_prob / 100.0)
        
        st.write("Disarankan untuk segera berkonsultasi dengan Dokter Spesialis Jantung untuk pemeriksaan medis lebih lanjut.")
    else:
        normal_prob = prediction_proba[0][0] * 100 # Persentase probabilitas sehat
        st.success("✅ PASIEN DALAM KONDISI NORMAL")
        
        # Tampilkan visual persentase metrik & bar
        st.metric(label="Tingkat Keyakinan Model (Kondisi Sehat)", value=f"{normal_prob:.1f}%")
        st.progress(normal_prob / 100.0)
        
        st.write("Tetap jaga pola makan sehat dan rutinitas olahraga teratur.")