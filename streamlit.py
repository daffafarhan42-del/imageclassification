import streamlit as st
import numpy as np
import random
import time
from tensorflow.keras.utils import load_img, img_to_array

# --- Konfigurasi Halaman ---
st.set_page_config(page_title="Image Classifier Mockup", layout="centered")
st.title("🫁 Covid-19 & Pneumonia Image Classifier (Simulasi)")
st.write("Unggah foto rontgen (X-Ray) untuk melihat simulasi antarmuka Streamlit.")

# --- Upload Gambar ---
uploaded_file = st.file_uploader("Pilih gambar rontgen...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Tampilkan gambar yang diunggah
    st.image(uploaded_file, caption='Gambar yang Diunggah', use_container_width=True)
    
    # Kategori kelas sesuai kode Colab Anda
    class_names = ['Covid', 'Normal', 'Viral Pneumonia']
    
    # Simulasi loading proses prediksi
    with st.spinner('Sedang menganalisis gambar (Simulasi)...'):
        time.sleep(2) # Memberikan efek seolah-olah sedang memproses
        
        # 1. Tetap menjalankan proses image processing dasar agar tahu kodenya bekerja
        img = load_img(uploaded_file, target_size=(224, 224))
        img_array = img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        
        # 2. Simulasi hasil prediksi (menggunakan angka acak)
        # Membuat 3 angka acak yang jika dijumlahkan bernilai 1 (seperti Softmax)
        raw_scores = [random.random() for _ in range(3)]
        sum_scores = sum(raw_scores)
        prediction = [[score / sum_scores for score in raw_scores]]
        
        # 3. Ambil nilai terbesar
        score = np.argmax(prediction)
        hasil_prediksi = class_names[score]
        
    # --- Menampilkan Hasil ---
    st.success("Analisis Selesai!")
    st.markdown(f"### Hasil Prediksi: **{hasil_prediksi}**")
    
    with st.expander("Lihat Detail Probabilitas (Simulasi)"):
        for i, class_name in enumerate(class_names):
            st.write(f"{class_name}: {prediction[0][i]:.4f}")