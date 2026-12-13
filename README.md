---
title: Brain MRI Tumor Classifier
emoji: 🧠
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# Klasifikasi Tumor Otak dari Citra MRI

Aplikasi web untuk mengklasifikasikan citra MRI otak ke empat kelas: **glioma**, **meningioma**, **tumor pituitari**, dan **tanpa tumor**. Ada dua model Keras di dalamnya, CNN sederhana sebagai pembanding dan DenseNet121 hasil *fine-tuning*. Setiap prediksi dilengkapi heatmap Grad-CAM yang menunjukkan bagian citra yang paling memengaruhi jawaban model.

**Demo:** https://huggingface.co/spaces/irgishalby/brain-mri-tumor-classifier (model berjalan langsung di browser, gambar tidak diunggah ke mana pun)

![Halaman prediksi](docs/screenshot-prediksi.png)

> **Penting:** ini proyek akademik. Bukan alat medis dan tidak boleh dipakai untuk diagnosis klinis.

## Rangkuman

Indonesia kekurangan dokter spesialis radiologi. Menurut Profil Kesehatan Indonesia dari Kemenkes, sekitar 40% RSUD belum memiliki tujuh dokter spesialis dasar. Hasil MRI bisa menunggu berhari-hari sebelum dibaca. Proyek ini mencoba satu bagian kecil dari masalah itu: model yang bisa menandai scan mana yang perlu didahulukan.

Datanya [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) dari Kaggle, berisi 7.200 citra. Sebanyak 187 citra duplikat dibuang lewat pengecekan hash MD5, jadi tersisa 7.013 citra tanpa tumpang tindih antara data latih dan data uji. Pembagiannya 4.343 latih, 1.086 validasi, dan 1.584 uji.

Hasil pada 1.584 citra uji (versi 2, setelah perbaikan preprocessing):

| Metrik | CNN Baseline | DenseNet121 |
|---|---:|---:|
| Akurasi | 88,3% | **96,2%** |
| Macro F1 | 0,879 | **0,962** |
| ROC-AUC | 0,973 | **0,991** |
| Tumor terlewat (tumor diprediksi "tanpa tumor") | 54 | **15** |
| Perhatian Grad-CAM di dalam otak (acak = 45,3%) | 58,5% | **64,7%** |
| Jumlah parameter | **583.204** | 7.300.932 |
| Waktu per citra (notebook, batch) | **2,95 ms** | 16,33 ms |

Angka yang paling penting menurut kami adalah tumor yang terlewat. Pasien yang tumornya terlewat tidak akan dirujuk, dan itu kesalahan paling mahal dalam skrining. DenseNet121 hanya melewatkan 15, CNN 54. Sebelum perbaikan preprocessing angkanya 38 dan 86. Kelas tersulit tetap glioma (recall 88% untuk DenseNet, 79% untuk CNN).

Pada 12 contoh di aplikasi (3 kasus Radiopaedia yang tidak pernah dilihat saat pelatihan: glioma batang otak eksofitik, meningioma, dan metastasis pituitari, masing-masing 3 potongan; plus 3 scan tanpa tumor dari data uji Kaggle), kedua model benar 11 dari 12, tapi salahnya di gambar berbeda. DenseNet121 menebak glioma axial sebagai tumor pituitari, sedangkan CNN menebak meningioma axial sebagai tanpa tumor dengan keyakinan 100%. Sampelnya terlalu kecil untuk disebut benchmark, dan model tetap perlu divalidasi dengan data dari mesin MRI rumah sakit di Indonesia.

## Hasil

![Confusion matrix](docs/confusion-matrix.png)

Baris adalah kelas sebenarnya, kolom adalah prediksi. Sebagian besar kesalahan DenseNet121 ada di baris glioma: 33 glioma diprediksi meningioma dan 13 diprediksi tanpa tumor.

![Halaman hasil](docs/screenshot-hasil.jpg)

## Cara kerja

1. **Dataset.** 7.200 citra MRI, 4 kelas.
2. **Buang duplikat.** 187 citra identik dihapus berdasarkan hash file, tersisa 7.013.
3. **Split.** 20% data latih dipakai sebagai validasi, proporsi kelas dijaga: 4.343 latih, 1.086 validasi, 1.584 uji.
4. **Preprocessing.** Grayscale, ambil blob kepala terbesar (garis penggaris dan teks dibuang), potong ke kotaknya, *contrast stretch* persentil 1–99, pad jadi persegi, resize 224×224. Fungsi yang sama dipakai aplikasi (`preprocessing.py`).
5. **Augmentasi.** Saat pelatihan citra dibalik, diputar, di-zoom, digeser, dan diubah kontras serta kecerahannya secara acak. Validasi dan uji tidak diaugmentasi.
6. **Pelatihan.** CNN dilatih dari nol. DenseNet121 dilatih dua tahap: tahap 1 hanya melatih kepala klasifikasi baru, tahap 2 membuka blok `conv3` sampai `conv5` dengan *learning rate* 2e-5. *Label smoothing* 0,1 dan dropout 0,5.
7. **Evaluasi.** Akurasi, F1, ROC-AUC, jumlah tumor terlewat, dan persentase perhatian Grad-CAM di dalam otak.

![Kurva pelatihan DenseNet121](docs/kurva-densenet.png)

Garis putus-putus menandai mulainya *fine-tuning*. Epoch terbaik tahap 2 adalah 28 dari 38: akurasi latih 99,9%, validasi 98,3%.

### Grad-CAM

![Contoh Grad-CAM](docs/gradcam-benar.png)

Grad-CAM menunjukkan area yang mendorong model ke jawabannya (gambar di atas dari notebook, layer `conv4_block24_concat`). Aplikasi memakai layer `relu` (7×7×1024) untuk DenseNet dan Conv2D terakhir (`conv2d_6`, 28×28×256) untuk CNN, plus *Detail mode* dengan `conv4_block24_concat` (14×14×1024). Di bawah setiap heatmap ada persentase perhatian di dalam otak. Di bawah 50% muncul peringatan *low reliability*.

### Yang sudah dicoba

1. Grad-CAM menunjukkan perhatian di pojok dan tengkorak, jadi ditambahkan crop otak, normalisasi kontras, dan augmentasi yang lebih kuat. Akurasi naik sedikit dan tumor terlewat turun (CNN 86 → 54, DenseNet 38 → 15).
2. Diagnostik dataset: 86–97% citra tumor berukuran 512×512 dan kebanyakan T1 kontras, sedangkan citra tanpa tumor kebanyakan FLAIR/T2 dengan sekitar 250 ukuran berbeda. Model bisa belajar jenis scan, bukan tumornya.
3. Bug Grad-CAM: versi pertama memakai Conv2D terakhir DenseNet (`conv5_block16_2_conv`, layer 32 channel di dalam satu blok), hasilnya acak. Diperbaiki dengan feature map akhir (`relu`).
4. Membandingkan layer Grad-CAM `relu` (7×7) dan `conv4` (14×14) tanpa melatih ulang.
5. BatchNorm di CNN membuat validasi naik turun, jadi dibuang.
6. Kepala yang lebih kuat (`Dense(256)`) dan membuka `conv3`–`conv5` membuat DenseNet jelas mengalahkan CNN.

## Fitur aplikasi

- **Prediksi 1–3 citra dari pasien yang sama** (axial / coronal / sagittal), lewat unggah, seret, atau klik salah satu contoh kasus. Tiap citra diproses terpisah dan dapat kartu hasil sendiri: prediksi, keyakinan, 4 bar probabilitas, waktu inferensi, citra hasil preprocessing, dan overlay Grad-CAM di atasnya.
- **Hasil gabungan** (2+ citra): rata-rata vektor probabilitas. Muncul peringatan "Views disagree" jika prediksi antar citra berbeda.
- **Preprocessing sama persis dengan pelatihan** (`preprocessing.py`): potong area otak, normalisasi kontras, pad jadi persegi, resize 224×224.
- **Bandingkan kedua model** pada citra yang sama.
- **Detail mode** untuk DenseNet: heatmap dari `conv4_block24_concat` (14×14), lebih tajam tapi lebih menyebar di sebagian gambar.
- **Cek keandalan**: persentase perhatian Grad-CAM di dalam otak di bawah setiap heatmap, dengan peringatan jika di bawah `RELIABILITY_THRESHOLD` (0,50) di `config.py`.
- **Tanda triase**: "Priority referral to radiologist recommended" muncul jika ada citra dengan probabilitas salah satu kelas tumor ≥ 0,5, atau keyakinan gabungan di bawah 0,70. Kedua ambang ada di `config.py`.
- Halaman **Results**, **How it works**, dan **About**. Semua angka dan teksnya dibaca dari `data/metrics.json`.
- Tema terang dan gelap, nyaman dipakai di HP (navigasi bawah, tombol minimal 44 px).
- Gambar yang diunggah hanya diproses di memori dan tidak disimpan.

Antarmuka aplikasi memakai bahasa Inggris.

## Menjalankan di komputer sendiri

Butuh Python 3.11.

```bash
py -3.11 -m venv .venv          # Windows; macOS/Linux: python3.11 -m venv .venv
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

Cek preprocessing terhadap notebook. Skrip ini menyimpan grid sebelum | sesudah untuk 3 sampel (atau gambar yang kamu berikan):

```bash
python check_preprocessing.py
python check_preprocessing.py samples/glioma_axial.jpg --out preprocess_check.png
```

Uji semua sampel dengan model asli dan tulis hasilnya ke `data/metrics.json` → `external_test` (tampil di halaman Results):

```bash
python scripts/evaluate_samples.py
```

## Mengganti atau menambah isi

**Model.** Simpan `cnn_baseline.keras`, `densenet121_finetuned.keras`, dan `model_info.json` di `models/`. Model harus dilatih dengan `preprocess_np` yang sama seperti di `preprocessing.py`. Versi Keras di `requirements.txt` (3.15.1) harus sama dengan versi saat model disimpan. Detail ada di [models/README.md](models/README.md).

**Angka setelah melatih ulang.** Ubah `data/metrics.json`, lalu muat ulang halaman. Server tidak perlu di-restart.

**Pengaturan.** Ambang triase, layer Grad-CAM (`relu`, dan `conv4_block24_concat` untuk Detail mode), ambang keandalan, dan ukuran citra ada di `config.py`. Parameter preprocessing adalah nilai default `preprocess_np` di `preprocessing.py`.

**Sampel.** Taruh gambar di `samples/` dan daftarkan di `samples/samples.json`. Citra dengan `case_id` sama dimuat bersama sebagai satu pasien. Aturan lisensinya ada di [samples/README.md](samples/README.md).

## Deploy ke Hugging Face Spaces (gratis)

Space Docker dan Gradio sekarang butuh langganan PRO. Jadi versi online dibuat sebagai **Space statis** yang gratis: model diubah ke ONNX dan dijalankan di browser pengunjung dengan ONNX Runtime Web, preprocessing memakai OpenCV.js, dan Grad-CAM dihitung dari bobot lapisan akhir model. Hasilnya sama dengan versi Python (selisih probabilitas di bawah 0,0001). Satu yang tidak ikut: *Detail mode*, karena layernya terlalu dalam untuk dihitung tanpa autodiff.

1. Ubah model ke ONNX (sekali setiap selesai melatih ulang, butuh TensorFlow, `tf2onnx`, dan `onnxruntime`):
   ```bash
   pip install tf2onnx onnxruntime
   python scripts/export_web.py
   ```
   Skrip ini sekaligus mengecek bahwa probabilitas dan heatmap ONNX sama dengan TensorFlow.
2. Bangun situs statis ke folder `web/`:
   ```bash
   python scripts/build_web.py
   ```
   Coba dulu di komputer sendiri: `python -m http.server 8000 --directory web`, lalu buka http://localhost:8000.
3. Unggah `web/` ke Space (login dulu dengan `hf auth login`, token Write):
   ```bash
   hf upload irgishalby/brain-mri-tumor-classifier web . --repo-type space
   ```

Versi NiceGUI + TensorFlow (`app.py`, `Dockerfile`) tetap bisa dijalankan di komputer sendiri atau di hosting Docker lain:

```bash
docker build -t mri-app .
docker run -p 7860:7860 mri-app
```

## Struktur proyek

```
app.py              titik masuk (route, file statis, ui.run)
config.py           semua konstanta yang bisa diatur (ambang triase, layer Grad-CAM, ukuran citra)
preprocessing.py    preprocess_np: sama persis dengan notebook pelatihan
inference.py        memuat model, prediksi, Grad-CAM, cek perhatian di dalam otak, mode demo
check_preprocessing.py  simpan sebelum | sesudah preprocessing untuk dicek
scripts/evaluate_samples.py  uji semua sampel, tulis external_test ke metrics.json
pages/              satu file per halaman + layout bersama
static/             app.css (desain) dan app.js (penggeser, drag and drop)
data/metrics.json   semua angka dan teks halaman 2 sampai 4
models/             file .keras (Git LFS)
samples/            12 sampel + samples.json
assets/gallery/     Grad-CAM versi pertama (sebelum perbaikan) untuk galeri
assets/curves/      kurva pelatihan dari notebook
notebook/           notebook pelatihan (.ipynb) dan versi HTML-nya
docs/               gambar untuk README ini
site/               kode situs statis: predict.js (UI), worker.js (OpenCV.js), site.css, README Space
scripts/export_web.py   ubah model .keras ke ONNX + bobot kepala untuk Grad-CAM di browser
scripts/build_web.py    bangun situs statis ke web/ (tidak di-commit)
```

## Keterbatasan

- Citra tanpa tumor berasal dari sumber dan jenis MRI yang berbeda (kebanyakan FLAIR/T2) dibanding citra tumor (kebanyakan T1 kontras, 512×512). Kedua model sebagian belajar jenis scan: beberapa glioma T2 diprediksi tanpa tumor. Preprocessing mengurangi masalah ini, tapi tidak menghilangkannya.
- Glioma kelas terlemah (recall DenseNet 88%).
- Grad-CAM hanya bisa mengukur apakah model melihat ke dalam otak, bukan ke tumornya, karena dataset tidak punya mask tumor. Sekitar 35–40% perhatian DenseNet masih jatuh di luar otak.
- Belum divalidasi dengan mesin MRI rumah sakit di Indonesia. Bukan alat medis.

## Kredit

- Proyek kelompok: https://github.com/lilyofthevaley/DEEP-LEARNING-KELOMPOK-4
- Dataset: [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Kaggle, masoudnickparvar)
- Sampel scan tumor: [Radiopaedia.org](https://radiopaedia.org), CC BY-NC-SA 3.0. [isi: link kasus dan nama penulis tiap gambar di `samples/samples.json`]
- Sampel scan tanpa tumor: data uji dari dataset Kaggle di atas
- Dibangun dengan [NiceGUI](https://nicegui.io) dan TensorFlow
