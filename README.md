# Klasifikasi Tumor Otak dari Citra MRI

Aplikasi web untuk mengklasifikasikan citra MRI otak ke empat kelas: **glioma**, **meningioma**, **tumor pituitari**, dan **tanpa tumor**. Ada dua model: CNN sederhana sebagai pembanding dan DenseNet121 hasil *fine-tuning*. Setiap prediksi dilengkapi heatmap Grad-CAM dan catatan singkat yang menjelaskan ke mana model melihat, jadi kelihatan apakah jawaban yang benar itu benar karena alasan yang tepat.

**Demo:** https://irgishalby-brain-mri-tumor-classifier.static.hf.space/

Model berjalan langsung di browser. Gambar yang kamu unggah tidak dikirim ke server mana pun.

![Halaman prediksi](docs/screenshot-prediksi.jpg)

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

Akurasi saja ternyata menipu. Pada 12 contoh di aplikasi (3 kasus Radiopaedia yang tidak pernah dilihat saat pelatihan, masing-masing 3 potongan, plus 3 scan tanpa tumor dari data uji Kaggle), kedua model benar 11 dari 12. Tapi heatmap-nya bercerita lain. Pada kasus glioma batang otak, DenseNet121 menebak benar di dua potongan sambil melihat jauh dari tumornya: sekali ke jaringan otak bagian dalam, sekali ke dahi dan rongga mata. Di potongan ketiga ia salah menebak tumor pituitari. CNN menebak meningioma axial sebagai tanpa tumor dengan keyakinan 100%. Sampelnya terlalu kecil untuk disebut benchmark, dan model tetap perlu divalidasi dengan data dari mesin MRI rumah sakit di Indonesia.

## Membaca hasil

![Kartu hasil per citra](docs/screenshot-penjelasan.jpg)

Tiap citra dapat kartu sendiri:

- **Preprocessed**: citra setelah dipotong dan dinormalisasi, persis yang masuk ke model.
- **DenseNet Heatmap / CNN Heatmap**: Grad-CAM tiap model. Merah berarti area yang paling mendorong jawaban.
- **Kotak merah** (hanya di contoh kasus tumor): lokasi tumor yang kami tandai manual. Kotaknya perkiraan, bukan batas tumor yang tepat.
- **Persentase jaringan otak**: berapa bagian dari area yang dilihat model jatuh di dalam otak, bukan di tengkorak, kulit kepala, atau latar.
- **Label penilaian**, empat tingkat untuk contoh kasus:
  - *Correct, right reason*: benar, dan heatmap menunjuk ke tumornya.
  - *Correct, but wrong reason*: benar, tapi model melihat ke tempat lain.
  - *Correct, reason unclear*: benar, tapi heatmap kosong atau tersebar sehingga tidak bisa dinilai.
  - *Wrong*: prediksinya salah.

  Untuk gambar yang kamu unggah sendiri tidak ada label sebenarnya, jadi yang muncul *Reasoning looks plausible* atau *Reasoning questionable*.
- **Creator's note**: satu atau dua kalimat yang menjelaskan ke mana model melihat, dalam bahasa biasa. Contoh: "Predicted pituitary tumor but looked at the front of the head (forehead, eye sockets and sinuses), far from the tumor."

Kalau ada 2 atau 3 potongan, hasil gabungannya rata-rata probabilitas semua potongan, dengan catatan berapa potongan yang benar-benar melihat ke tumor.

Penjelasan ini dibuat dengan aturan sederhana di `site/explain.js`, bukan model bahasa. Heatmap dipecah jadi area panas (≥ 50% dari nilai tertinggi), lalu dihitung: berapa yang jatuh di dalam otak, di tepi tengkorak, dan di dalam kotak tumor. Model dianggap melihat tumor jika ≥ 30% area panasnya ada di kotak tumor atau titik terpanasnya ada di dalam kotak. Lokasi diberi nama berdasarkan posisinya di citra (depan kepala, dasar tengkorak, permukaan otak, dan seterusnya). Semua ambang ada di objek `T` di file itu.

## Hasil

![Halaman hasil](docs/screenshot-hasil.jpg)

![Confusion matrix](docs/confusion-matrix.png)

Baris adalah kelas sebenarnya, kolom adalah prediksi. Sebagian besar kesalahan DenseNet121 ada di baris glioma: 33 glioma diprediksi meningioma dan 13 diprediksi tanpa tumor.

## Cara kerja

1. **Dataset.** 7.200 citra MRI, 4 kelas.
2. **Buang duplikat.** 187 citra identik dihapus berdasarkan hash file, tersisa 7.013.
3. **Split.** 20% data latih dipakai sebagai validasi, proporsi kelas dijaga: 4.343 latih, 1.086 validasi, 1.584 uji.
4. **Preprocessing.** Grayscale, ambil blob kepala terbesar (garis penggaris dan teks dibuang), potong ke kotaknya, *contrast stretch* persentil 1–99, pad jadi persegi, resize 224×224. Fungsi yang sama dipakai aplikasi (`preprocessing.py`, dan versi OpenCV.js-nya di `site/worker.js`).
5. **Augmentasi.** Saat pelatihan citra dibalik, diputar, di-zoom, digeser, dan diubah kontras serta kecerahannya secara acak. Validasi dan uji tidak diaugmentasi.
6. **Pelatihan.** CNN dilatih dari nol. DenseNet121 dilatih dua tahap: tahap 1 hanya melatih kepala klasifikasi baru, tahap 2 membuka blok `conv3` sampai `conv5` dengan *learning rate* 2e-5. *Label smoothing* 0,1 dan dropout 0,5.
7. **Evaluasi.** Akurasi, F1, ROC-AUC, jumlah tumor terlewat, dan persentase perhatian Grad-CAM di dalam otak.

![Kurva pelatihan DenseNet121](docs/kurva-densenet.png)

Garis putus-putus menandai mulainya *fine-tuning*. Epoch terbaik tahap 2 adalah 28 dari 38: akurasi latih 99,9%, validasi 98,3%.

### Grad-CAM

![Contoh Grad-CAM](docs/gradcam-benar.png)

Gambar di atas dari notebook (layer `conv4_block24_concat`). Versi online menghitung Grad-CAM langsung di browser dari feature map akhir: layer `relu` (7×7×1024) untuk DenseNet dan Conv2D terakhir (`conv2d_6`, 28×28×256) untuk CNN. Karena kepala klasifikasinya hanya pooling dan lapisan Dense, gradiennya bisa dihitung langsung dari bobot tanpa autodiff.

Area "di dalam otak" dihitung dari outline kepala yang diisi penuh lalu dikikis 12 px, supaya tengkorak dan kulit kepala tidak ikut terhitung. Outline diisi dulu karena area gelap di dalam otak (misalnya ventrikel di FLAIR) sebelumnya ikut terbuang.

### Yang sudah dicoba

1. Grad-CAM menunjukkan perhatian di pojok dan tengkorak, jadi ditambahkan crop otak, normalisasi kontras, dan augmentasi yang lebih kuat. Akurasi naik sedikit dan tumor terlewat turun (CNN 86 → 54, DenseNet 38 → 15).
2. Diagnostik dataset: 86–97% citra tumor berukuran 512×512 dan kebanyakan T1 kontras, sedangkan citra tanpa tumor kebanyakan FLAIR/T2 dengan sekitar 250 ukuran berbeda. Model bisa belajar jenis scan, bukan tumornya.
3. Bug Grad-CAM: versi pertama memakai Conv2D terakhir DenseNet (`conv5_block16_2_conv`, layer 32 channel di dalam satu blok), hasilnya acak. Diperbaiki dengan feature map akhir (`relu`).
4. Membandingkan layer Grad-CAM `relu` (7×7) dan `conv4` (14×14) tanpa melatih ulang.
5. BatchNorm di CNN membuat validasi naik turun, jadi dibuang.
6. Kepala yang lebih kuat (`Dense(256)`) dan membuka `conv3`–`conv5` membuat DenseNet jelas mengalahkan CNN.
7. Label "Correct / Wrong" saja ternyata tidak cukup, jadi ditambahkan penilaian alasan berdasarkan heatmap dan kotak tumor.

## Fitur aplikasi

- **Prediksi 1–3 citra dari pasien yang sama** (axial / coronal / sagittal), lewat unggah, seret, atau klik salah satu contoh kasus.
- **Bandingkan kedua model** pada citra yang sama.
- **Penjelasan heatmap** per citra dan per model, dengan label penilaian dan kotak tumor seperti dijelaskan di atas.
- **Preprocessing sama persis dengan pelatihan.**
- Halaman **Results**, **How it works**, dan **About**. Semua angka dan teksnya dibaca dari `data/metrics.json`.
- Tema terang dan gelap, nyaman dipakai di HP.
- Gambar yang diunggah hanya diproses di perangkat kamu dan tidak disimpan.

Antarmuka aplikasi memakai bahasa Inggris.

## Menjalankan di komputer sendiri

Ada dua versi. Versi online adalah situs statis di `web/`. Versi lama memakai NiceGUI dan TensorFlow (`app.py`). Versi NiceGUI masih memakai tampilan lama: tanda triase, *Detail mode*, dan tanpa penjelasan heatmap.

**Situs statis** (sama dengan demo):

```bash
python scripts/build_web.py
python -m http.server 8000 --directory web
```

Buka http://localhost:8000. Tambahkan `?dev=1` di URL untuk menyimpan data heatmap di hasil, berguna saat menyetel ambang di `site/explain.js`. Tes aturan penjelasan:

```bash
node site/explain.test.js
```

**Versi NiceGUI** (butuh Python 3.11):

```bash
py -3.11 -m venv .venv          # Windows; macOS/Linux: python3.11 -m venv .venv
.venv\Scripts\activate          # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python app.py
```

Buka http://localhost:7860. Kalau file model tidak ada, aplikasi berjalan dalam **mode demo** dengan prediksi palsu.

Skrip lain:

```bash
python inference.py                 # cek modul inferensi (tanpa TensorFlow)
python check_preprocessing.py       # simpan grid sebelum | sesudah preprocessing
python scripts/evaluate_samples.py  # uji semua sampel, tulis external_test ke data/metrics.json
```

## Mengganti atau menambah isi

**Model.** Simpan `cnn_baseline.keras`, `densenet121_finetuned.keras`, dan `model_info.json` di `models/`. Model harus dilatih dengan `preprocess_np` yang sama seperti di `preprocessing.py`. Versi Keras di `requirements.txt` (3.15.1) harus sama dengan versi saat model disimpan. Detail ada di [models/README.md](models/README.md).

**Angka setelah melatih ulang.** Ubah `data/metrics.json`, lalu bangun ulang situs.

**Pengaturan.** Ukuran citra, layer Grad-CAM, dan pengikisan outline otak (`BRAIN_ERODE_PX`, `SURFACE_PX`) ada di `config.py`. Ambang penjelasan heatmap ada di `site/explain.js`.

**Sampel.** Taruh gambar di `samples/` dan daftarkan di `samples/samples.json`. Citra dengan `case_id` sama dimuat bersama sebagai satu pasien. Untuk citra tumor, isi `tumor_box` dengan `[x0, y0, x1, y1]` dalam pecahan 0–1 dari citra 224×224 hasil preprocessing. Aturan lisensinya ada di [samples/README.md](samples/README.md).

## Deploy ke Hugging Face Spaces (gratis)

Space Docker dan Gradio sekarang butuh langganan PRO. Jadi versi online dibuat sebagai **Space statis** yang gratis: model diubah ke ONNX dan dijalankan di browser dengan ONNX Runtime Web, preprocessing memakai OpenCV.js, dan Grad-CAM dihitung dari bobot lapisan akhir model. Hasilnya sama dengan versi Python (selisih probabilitas di bawah 0,0001).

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
3. Unggah `web/` ke Space (login dulu dengan `hf auth login`, token Write):
   ```bash
   hf upload irgishalby/brain-mri-tumor-classifier web . --repo-type space
   ```

Mengubah kode di sini tidak otomatis memperbarui Space. Ulangi langkah 2 dan 3 setiap ada perubahan.

Versi NiceGUI bisa dijalankan di hosting Docker lain:

```bash
docker build -t mri-app .
docker run -p 7860:7860 mri-app
```

## Struktur proyek

```
app.py              titik masuk versi NiceGUI (route, file statis, ui.run)
config.py           konstanta yang bisa diatur (ukuran citra, layer Grad-CAM, outline otak)
preprocessing.py    preprocess_np: sama persis dengan notebook pelatihan
inference.py        memuat model, prediksi, Grad-CAM, cek perhatian di dalam otak, mode demo
check_preprocessing.py  simpan sebelum | sesudah preprocessing untuk dicek
pages/              halaman NiceGUI + layout bersama
static/             CSS dan JS versi NiceGUI
data/metrics.json   semua angka dan teks halaman Results, How it works, About
models/             file .keras (Git LFS)
samples/            12 sampel + samples.json (termasuk kotak tumor)
assets/             galeri Grad-CAM versi pertama dan kurva pelatihan
notebook/           notebook pelatihan (.ipynb) dan versi HTML-nya
docs/               gambar untuk README ini
site/               kode situs statis:
  predict.js          UI halaman prediksi
  explain.js          aturan penjelasan heatmap (+ explain.test.js)
  worker.js           preprocessing dan overlay dengan OpenCV.js
  site.css, app.js    desain dan navigasi
  README.md           README untuk Space
scripts/export_web.py   ubah model .keras ke ONNX + bobot kepala untuk Grad-CAM di browser
scripts/build_web.py    bangun situs statis ke web/ (tidak di-commit)
scripts/evaluate_samples.py  uji semua sampel, tulis external_test ke metrics.json
```

## Keterbatasan

- Citra tanpa tumor berasal dari sumber dan jenis MRI yang berbeda (kebanyakan FLAIR/T2) dibanding citra tumor (kebanyakan T1 kontras, 512×512). Kedua model sebagian belajar jenis scan: beberapa glioma T2 diprediksi tanpa tumor. Preprocessing mengurangi masalah ini, tapi tidak menghilangkannya.
- Glioma kelas terlemah (recall DenseNet 88%).
- Dataset tidak punya mask tumor. Penilaian "melihat ke tumor" hanya ada untuk 9 citra contoh yang kotaknya kami gambar sendiri. Untuk gambar lain, aplikasi hanya bisa menilai apakah lokasinya masuk akal untuk jenis tumor itu.
- Aturan penjelasan disetel pada 12 contoh, jadi bisa meleset di gambar lain. Pada potongan bawah, rongga mata dan sinus masih bisa terhitung sebagai jaringan otak.
- Belum divalidasi dengan mesin MRI rumah sakit di Indonesia. Bukan alat medis.

## Kredit

- Proyek kelompok: https://github.com/lilyofthevaley/DEEP-LEARNING-KELOMPOK-4
- Dataset: [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Kaggle, masoudnickparvar)
- Sampel scan tumor: [Radiopaedia.org](https://radiopaedia.org), CC BY-NC-SA 3.0. [isi: link kasus dan nama penulis tiap gambar di `samples/samples.json`]
- Sampel scan tanpa tumor: data uji dari dataset Kaggle di atas
- Dibangun dengan [ONNX Runtime Web](https://onnxruntime.ai), [OpenCV.js](https://docs.opencv.org), [NiceGUI](https://nicegui.io), dan TensorFlow
