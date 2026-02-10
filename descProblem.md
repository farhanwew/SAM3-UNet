---

## Overview

Dina adalah seorang analis infrastruktur yang bertugas memantau kondisi jalan di berbagai wilayah perkotaan dan pinggiran. Setiap hari, ribuan kendaraan melintasi jalan dengan kualitas permukaan yang beragam, mulai dari jalan utama yang padat hingga ruas jalan kecil dengan perawatan terbatas. Kerusakan jalan berupa **pothole** sering kali tidak terdeteksi sejak dini dan baru ditangani setelah menimbulkan keluhan masyarakat atau bahkan kecelakaan.

Salah satu tantangan utama yang dihadapi Dina adalah keterbatasan data yang terbarui dan terstruktur. Proses pelaporan kerusakan jalan masih bergantung pada inspeksi manual dan aduan masyarakat, sehingga identifikasi pothole menjadi lambat dan tidak merata. Kondisi ini menyulitkan penentuan prioritas perbaikan serta alokasi sumber daya yang efektif.

Untuk mengatasi permasalahan tersebut, Dina berencana memanfaatkan citra permukaan jalan yang dikumpulkan dari berbagai sumber sebagai dasar pengambilan keputusan. Ia ingin membangun sistem berbasis kecerdasan buatan yang mampu mengenali dan memetakan area pothole secara otomatis langsung dari gambar jalan. Dengan pendekatan ini, proses pemantauan diharapkan menjadi lebih cepat, objektif, dan berbasis data.

Dalam kompetisi ini, peserta ditantang untuk mengembangkan model **image segmentation** yang mampu mengidentifikasi area pothole secara presisi hingga tingkat piksel. Solusi yang dihasilkan diharapkan dapat mendukung sistem pemeliharaan jalan yang lebih proaktif, efisien, dan berkelanjutan.

---

## Description

### Problem Statement

Peserta diminta untuk membangun sebuah model **image segmentation** yang mampu mengidentifikasi dan memetakan area pothole pada citra permukaan jalan secara akurat hingga tingkat piksel. Setiap gambar memiliki variasi kondisi yang signifikan, meliputi:

* Tekstur permukaan jalan
* Ukuran dan bentuk pothole
* Sudut pengambilan gambar
* Kondisi pencahayaan dan lingkungan sekitar

Model yang dikembangkan harus mampu membedakan area pothole dari permukaan jalan normal secara konsisten pada berbagai skenario, termasuk kondisi dengan:

* Noise visual tinggi
* Bayangan
* Retakan kecil
* Objek lain yang berpotensi mengganggu proses segmentasi

Tantangan ini menuntut peserta untuk melakukan eksplorasi data secara menyeluruh, menerapkan teknik preprocessing yang tepat, serta memilih arsitektur dan pendekatan model yang sesuai.

Dataset yang disediakan terdiri dari kumpulan gambar jalan beserta **mask segmentasi ground truth** yang merepresentasikan area pothole. Peserta dapat menggunakan seluruh data training untuk proses pelatihan dan validasi, kemudian melakukan prediksi pada data uji yang telah disediakan.

---

## Access Dataset

Dataset kompetisi dapat diakses dan diunduh langsung melalui halaman kompetisi. Seluruh data telah disusun dalam struktur folder yang siap digunakan tanpa memerlukan proses tambahan.

Peserta **wajib** menggunakan dataset resmi yang disediakan dan **tidak diperkenankan** menggunakan data eksternal untuk proses pelatihan maupun inferensi, kecuali dinyatakan secara eksplisit dalam aturan kompetisi.

---

## Evaluation

Performa model peserta akan dievaluasi menggunakan **Dice Coefficient** sebagai metrik utama.

### Dice Coefficient

Dice Coefficient mengukur tingkat kesamaan antara mask prediksi model dan mask ground truth dengan menekankan pada area tumpang tindih di antara keduanya.

Nilai Dice Coefficient berada pada rentang **0 hingga 1**, di mana nilai yang lebih tinggi menunjukkan performa segmentasi yang lebih baik.

---

## RLE Encoder

Gunakan fungsi berikut untuk melakukan encoding mask ke dalam format **Run Length Encoding (RLE)**:

```python
def encode_rle(mask: np.ndarray, pos_value: int = 255) -> str:
    binary = (mask == pos_value).astype(np.uint8)
    pixels = binary.T.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[0::2]
    return " ".join(str(x) for x in runs)
```

---

## Submission File

Untuk setiap gambar pada **test set**, peserta harus menghasilkan mask prediksi pothole, kemudian mengonversinya ke format **Run Length Encoding (RLE)** sebelum dikumpulkan.

File submission harus berbentuk **CSV** dengan header dan memiliki dua kolom berikut:

* **ImageId**
  Nama file pada test set (contoh: `test_001.jpg`)
* **rle**
  Hasil encoding RLE dari mask prediksi.
  Jika pada gambar tidak terdapat pothole, kolom `rle` dapat dikosongkan.

### Contoh `submission.csv`

```
ImageId,rle
test_001.jpg,10000 11 39200 7
test_002.jpg,
test_003.jpg,501 3 900 10
```

---

\