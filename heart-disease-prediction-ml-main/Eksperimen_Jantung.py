import pandas as pd

# Hapus atau beri komentar pada bagian URL
# url = 'https://raw.githubusercontent.com/...'
# df = pd.read_csv(url)

# Ganti dengan pemanggilan file lokal
df = pd.read_csv('heart.csv')
# Menampilkan 5 data teratas dan informasi dataset
print("5 Baris Pertama Data:")
print(df.head())

print("\nInformasi Data:")
print(df.info())

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# --- SOAL 3: MACHINE LEARNING PIPELINE ---

# 1. Memisahkan Fitur Input (X) dan Target/Label (y)
X = df.drop('target', axis=1) # Mengambil semua kolom KECUALI 'target'
y = df['target']              # Hanya mengambil kolom 'target'

# 2. Data Splitting: 80% Training, 20% Testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Data Scaling: Menyamakan rentang angka antar fitur (wajib untuk KNN)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# --- SOAL 4: MODELING & EVALUATION ---

# 1. Melatih Model K-Nearest Neighbors (KNN)
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train_scaled, y_train)
knn_pred = knn_model.predict(X_test_scaled)

# 2. Melatih Model Random Forest (RF)
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train_scaled, y_train)
rf_pred = rf_model.predict(X_test_scaled)

# 3. Evaluasi: Membandingkan Akurasi Kedua Model
print("\n--- HASIL EVALUASI MODEL ---")
print(f"Akurasi K-Nearest Neighbors (KNN): {accuracy_score(y_test, knn_pred) * 100:.2f}%")
print(f"Akurasi Random Forest (RF)       : {accuracy_score(y_test, rf_pred) * 100:.2f}%")

import joblib

# Menyimpan model KNN terbaik (Akurasi 90.16%) ke dalam file
joblib.dump(knn_model, 'knn_model.pkl')

# Menyimpan objek scaler agar skala input pasien baru nanti sama
joblib.dump(scaler, 'scaler.pkl')

print("\n[INFO] Model dan Scaler berhasil disimpan!")