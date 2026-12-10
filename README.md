---
title: Brain MRI Tumor Classifier (unfinished)
emoji: 🧠
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# Klasifikasi Tumor Otak dari Citra MRI

Aplikasi web untuk mengklasifikasikan citra MRI otak ke empat kelas: **glioma**, **meningioma**, **tumor pituitari**, dan **tanpa tumor**. Ada dua model Keras di dalamnya, CNN sederhana sebagai pembanding dan DenseNet121 hasil *fine-tuning*. Setiap prediksi dilengkapi heatmap Grad-CAM yang menunjukkan bagian citra yang paling memengaruhi jawaban model.


![Halaman prediksi](docs/screenshot-prediksi.png)

> **Penting:** ini proyek akademik. Bukan alat medis dan tidak boleh dipakai untuk diagnosis klinis.

## Rangkuman

Indonesia kekurangan dokter spesialis radiologi. Menurut Profil Kesehatan Indonesia dari Kemenkes, sekitar 40% RSUD belum memiliki tujuh dokter spesialis dasar. Hasil MRI bisa menunggu berhari-hari sebelum dibaca. Proyek ini mencoba satu bagian kecil dari masalah itu: model yang bisa menandai scan mana yang perlu didahulukan.

Datanya [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) dari Kaggle, berisi 7.200 citra. Sebanyak 187 citra duplikat dibuang lewat pengecekan hash MD5, jadi tersisa 7.013 citra tanpa tumpang tindih antara data latih dan data uji. Pembagiannya 4.343 latih, 1.086 validasi, dan 1.584 uji.

Hasil pada 1.584 citra uji:

| Metrik | CNN Baseline | DenseNet121 |
|---|---:|---:|
| Akurasi | 87,6% | **95,1%** |
| Macro F1 | 0,872 | **0,950** |
| ROC-AUC | 0,960 | **0,989** |
| Tumor terlewat (tumor diprediksi "tanpa tumor") | 86 | **38** |
| Jumlah parameter | **583.204** | 7.300.932 |
| Waktu per citra | **2,6 ms** | 16,9 ms |

Angka yang paling penting menurut kami adalah tumor yang terlewat. Pasien yang tumornya terlewat tidak akan dirujuk, dan itu kesalahan paling mahal dalam skrining. DenseNet121 memangkasnya dari 86 jadi 38. Kelas tersulit untuk kedua model tetap glioma (recall 85% untuk DenseNet, 72% untuk CNN).

Ada satu hasil yang kurang enak, dan kami tampilkan apa adanya. Pada 9 scan tumor dari Radiopaedia yang tidak pernah dilihat saat pelatihan, CNN benar 7 dari 9 sedangkan DenseNet121 hanya 5 dari 9. Sampelnya terlalu kecil untuk disebut benchmark. Tapi hasil ini cukup jadi pengingat bahwa model perlu divalidasi ulang dengan data dari mesin MRI rumah sakit di Indonesia sebelum dipakai sungguhan.

## Hasil

![Confusion matrix](docs/confusion-matrix.png)

Baris adalah kelas sebenarnya, kolom adalah prediksi. Sebagian besar kesalahan DenseNet121 ada di baris glioma: 31 glioma diprediksi tanpa tumor dan 25 diprediksi meningioma.

![Halaman hasil](docs/screenshot-hasil.jpg)

## Cara kerja

1. **Dataset.** 7.200 citra MRI, 4 kelas.
2. **Buang duplikat.** 187 citra identik dihapus berdasarkan hash file.
3. **Split.** 20% data latih dipakai sebagai validasi, proporsi kelas dijaga.
4. **Augmentasi.** Saat pelatihan citra dibalik, diputar sedikit, dan di-zoom secara acak. Validasi dan uji tidak diaugmentasi.
5. **Pelatihan.** CNN dilatih dari nol. DenseNet121 dilatih dua tahap: tahap 1 hanya melatih lapisan klasifikasi baru, tahap 2 membuka blok `conv4` dan `conv5` dengan *learning rate* kecil.
6. **Evaluasi.** Akurasi, F1, ROC-AUC, dan jumlah tumor yang terlewat pada data uji.

![Kurva pelatihan DenseNet121](docs/kurva-densenet.png)

Garis putus-putus menandai mulainya *fine-tuning*. Setelah itu akurasi latih hampir 100% sementara validasi naik turun, tanda awal overfitting. *Early stopping* mengembalikan bobot ke epoch terbaik (epoch 14 di tahap 2).

### Grad-CAM

![Contoh Grad-CAM](docs/gradcam-benar.png)

Grad-CAM menunjukkan area yang mendorong model ke jawabannya. Contoh paling bawah menarik: prediksinya benar (tumor pituitari), tapi panas di dahi, bukan di kelenjar pituitari. Karena itu heatmap juga perlu dicek, bukan cuma label akhirnya.

### Yang tidak berhasil

- Menambahkan BatchNorm ke CNN membuat akurasi validasi naik turun antar epoch, jadi dibuang.
- DenseNet121 beku dengan kepala `Dense(4)` saja mentok di akurasi latih 84%. Setelah ditambah `Dense(256)`, naik ke 93%.
- CNN mendapat 94% di validasi tapi 88% di data uji. Validasi saja ternyata terlalu optimis.

## Fitur aplikasi

- **Prediksi** dengan unggah gambar (atau seret ke penampil) atau pilih salah satu dari 12 sampel. Sembilan sampel tumor diambil dari Radiopaedia, tiga sampel tanpa tumor dari data uji.
- **Penampil scan** dengan penggeser untuk membandingkan citra asli dan Grad-CAM.
- **Bandingkan kedua model** pada citra yang sama.
- **Tanda triase**: "Priority referral to radiologist recommended" muncul jika model memprediksi tumor atau keyakinannya di bawah 70%. Ambangnya ada di konstanta `TRIAGE_THRESHOLD` di `pages/predict.py`.
- Halaman **Results**, **How it works**, dan **About**. Semua angka dan teksnya dibaca dari `data/metrics.json`.
- Tema terang dan gelap, nyaman dipakai di HP (navigasi bawah, tombol minimal 44 px).
- Gambar yang diunggah hanya diproses di memori dan tidak disimpan.

Antarmuka aplikasi memakai bahasa Inggris.

## Menjalankan di komputer sendiri

Butuh Python 3.11.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python app.py
```

Buka http://localhost:7860. Halaman langsung terbuka, model dimuat di latar belakang. Selama model dimuat, tombol prediksi nonaktif dan muncul status "Loading models…".

Kalau file model tidak ada, aplikasi berjalan dalam **mode demo**: prediksinya palsu dan ada label "Demo mode". Untuk mencoba tampilan saja tanpa TensorFlow, cukup `pip install nicegui numpy pillow`.

Cek modul inferensi (tanpa TensorFlow):

```bash
python inference.py
```

## Mengganti atau menambah isi

**Model.** Simpan `cnn_baseline.keras`, `densenet121_finetuned.keras`, dan `model_info.json` di `models/`. Versi Keras di `requirements.txt` (3.15.1) harus sama dengan versi saat model disimpan. Detail ada di [models/README.md](models/README.md).

**Angka setelah melatih ulang.** Ubah `data/metrics.json`, lalu muat ulang halaman. Server tidak perlu di-restart.

**Sampel.** Taruh gambar di `samples/` dan daftarkan di `samples/samples.json`. Aturan lisensinya ada di [samples/README.md](samples/README.md).

## Deploy ke Hugging Face Spaces

1. Buat Space baru di https://huggingface.co/new-space, pilih SDK **Docker** (template kosong).
2. Clone Space-nya, salin isi proyek ini ke dalamnya. Blok YAML di bagian atas README ini wajib ada.
3. File `.keras` berukuran besar dan dilacak dengan Git LFS (sudah diatur di `.gitattributes`):
   ```bash
   git lfs install
   git add .
   git commit -m "Deploy app"
   git push
   ```
4. Space akan membangun `Dockerfile` dan menjalankan aplikasi di port 7860. Log build ada di tab **Logs**.

Uji image Docker di komputer sendiri dulu:

```bash
docker build -t mri-app .
docker run -p 7860:7860 mri-app
```

## Struktur proyek

```
app.py              titik masuk (route, file statis, ui.run)
inference.py        memuat model, preprocessing, prediksi, Grad-CAM, mode demo
pages/              satu file per halaman + layout bersama
static/             app.css (desain) dan app.js (penggeser, drag and drop)
data/metrics.json   semua angka dan teks halaman 2 sampai 4
models/             file .keras (Git LFS)
samples/            12 sampel + samples.json
assets/gallery/     potongan Grad-CAM dari notebook untuk galeri
notebook/           notebook pelatihan (.ipynb) dan versi HTML-nya
docs/               gambar untuk README ini
```

## Keterbatasan

- Dilatih dengan dataset publik global, bukan data pasien Indonesia.
- Hasil pada 9 scan Radiopaedia jauh lebih rendah daripada di data uji, terutama untuk DenseNet121.
- Grad-CAM hanya menunjukkan area yang berpengaruh. Heatmap tidak membuktikan model "mengerti" tumornya.
- Ini sistem bantu keputusan untuk eksperimen. Bukan pengganti dokter spesialis radiologi.

## Kredit

- Proyek kelompok: https://github.com/lilyofthevaley/DEEP-LEARNING-KELOMPOK-4
- Dataset: [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Kaggle, masoudnickparvar)
- Sampel scan tumor: [Radiopaedia.org](https://radiopaedia.org), CC BY-NC-SA 3.0. [isi: link kasus dan nama penulis tiap gambar di `samples/samples.json`]
- Sampel scan tanpa tumor: data uji dari dataset Kaggle di atas
- Dibangun dengan [NiceGUI](https://nicegui.io) dan TensorFlow
