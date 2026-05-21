**CNN Rock-Paper-Scissors — Laporan Praktikum**

**Tujuan:**
- Membangun dan melatih model Convolutional Neural Network (CNN) sederhana untuk mengklasifikasikan citra menjadi tiga kategori: `rock`, `paper`, dan `scissors`. Praktikum ini bertujuan menunjukkan alur lengkap: pengambilan dataset, pra-pemrosesan citra, perancangan arsitektur CNN, pelatihan, serta evaluasi model.

**Lingkungan & Dependensi:**
- Bahasa: Python 3.x
- Pustaka: `tensorflow` (Keras API), `numpy`, `pandas` untuk manipulasi data, dan `kagglehub` (opsional) untuk mengunduh dataset secara otomatis.
- Jalankan di Jupyter Notebook atau VS Code (Notebook view). Disarankan menggunakan virtual environment.

**Dataset:**
- Dataset yang digunakan: `drgfreeman/rockpaperscissors` (tersedia di Kaggle). Pada notebook, dataset diunduh menggunakan `kagglehub.dataset_download(...)` dan path hasil unduhan disimpan di variabel `dataset_path`. Jika akses Kaggle tidak tersedia, unduh dataset secara manual dan atur `dataset_path` ke folder dataset lokal.

**Pra-pemrosesan:**
- Normalisasi piksel: setiap nilai piksel dibagi dengan 255 lewat parameter `rescale=1./255`.
- Pembagian data: `validation_split=0.2` (20% data disisihkan untuk validasi).
- Pembacaan direktori: `ImageDataGenerator.flow_from_directory(...)` dipakai untuk membuat `train_generator` dan `validation_generator` dengan pengaturan:
  - `target_size=(150,150)` — semua gambar diubah ukurannya agar konsisten.
  - `batch_size=32` — ukuran batch selama training.
  - `classes=['rock','paper','scissors']` — memastikan hanya tiga kelas diikutsertakan.

**Arsitektur Model (detail):**
- Model berbentuk `Sequential` dengan lapisan-lapisan berikut:
  1. `Conv2D(32, (3,3), activation='relu', input_shape=(150,150,3))` — ekstraksi fitur awal.
  2. `MaxPooling2D(2,2)` — reduksi dimensi spasial.
  3. `Conv2D(64, (3,3), activation='relu')`
  4. `MaxPooling2D(2,2)`
  5. `Conv2D(128, (3,3), activation='relu')`
  6. `MaxPooling2D(2,2)`
  7. `Flatten()` — meratakan feature maps menjadi vektor.
  8. `Dense(512, activation='relu')` — fully connected layer untuk kombinasi fitur.
  9. `Dense(3, activation='softmax')` — output layer untuk 3 kelas.

**Kompilasi & Strategi Pelatihan:**
- Loss function: `categorical_crossentropy` (karena menggunakan one-hot encoding / `class_mode='categorical'`).
- Optimizer: `adam` (kecepatan konvergensi yang baik untuk banyak kasus standar).
- Metode evaluasi: `metrics=['accuracy']`.
- Konfigurasi pelatihan pada notebook: `epochs=10` (bisa ditingkatkan untuk hasil lebih baik), `validation_data=validation_generator`.

**Evaluasi & Interpretasi Hasil:**
- Evaluasi model dilakukan dengan `model.evaluate(validation_generator)` untuk memperoleh nilai loss dan akurasi pada data validasi.
- Prediksi pada generator menggunakan `model.predict(validation_generator)` menghasilkan probabilitas untuk masing-masing kelas; gunakan `argmax` untuk menentukan kelas prediksi.
- Untuk laporan praktikum, catat metrik berikut: akurasi validasi tiap epoch (dari `history.history['val_accuracy']`), loss validasi tiap epoch, dan contoh gambar dengan label sebenarnya vs prediksi.

**Hasil yang Diharapkan & Analisis Singkat:**
- Dengan arsitektur dan konfigurasi ini, diharapkan model mencapai akurasi validasi moderat (tergantung kualitas data dan augmentasi). Jika terjadi overfitting (akurasi latih >> akurasi validasi), pertimbangkan:
  - Menambah augmentasi data (rotasi, flip, zoom) pada `ImageDataGenerator`.
  - Menambahkan dropout sebelum dense layer.
  - Mengurangi kapasitas model atau menambah data latih.

**Petunjuk Menjalankan (lengkap):**

1. Buat virtual environment (opsional) dan aktifkan.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

2. Pasang dependensi minimal:

```bash
pip install tensorflow numpy pandas kagglehub
```

3. Jika menggunakan `kagglehub`, pastikan kredensial Kaggle tersedia. Jika tidak, unduh dataset manual dan set `dataset_path` di notebook ke folder dataset.

4. Buka `CNN_1_Pert8.ipynb` di Jupyter / VS Code dan jalankan sel-selnya secara berurutan.

**Catatan Teknis & Rekomendasi untuk Laporan:**
- Sertakan cuplikan `model.summary()` untuk menunjukkan jumlah parameter dan dimensi tiap layer.
- Tampilkan plot `history.history['accuracy']` dan `history.history['val_accuracy']` untuk analisis konvergensi.
- Laporkan konfigurasi training (batch size, epoch, optimizer, learning rate jika diubah).
- Jelaskan langkah pra-pemrosesan dan alasan pemilihan ukuran gambar, fungsi loss, serta metrik.
