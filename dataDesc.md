## Dataset Description

Pada kompetisi ini, Anda diminta untuk membangun **model segmentasi lubang jalan (pothole segmentation)** berdasarkan citra permukaan jalan. Model yang dikembangkan harus mampu mengenali dan menandai area lubang jalan secara akurat pada berbagai kondisi, termasuk:

* Perbedaan sudut pengambilan gambar
* Variasi pencahayaan
* Tekstur permukaan jalan yang beragam
* Ukuran dan bentuk lubang jalan yang bervariasi

Pada **training set**, tersedia pasangan citra dan *mask ground truth* yang menunjukkan area lubang jalan pada setiap gambar. Model yang Anda kembangkan kemudian harus digunakan untuk memprediksi *mask segmentasi* pada **data test**.

---

## Files

Struktur dataset disusun sebagai berikut:

* `train/images/` (jpg)
  Berisi **498 gambar** permukaan jalan untuk proses pelatihan model.

* `train/mask/` (png)
  Berisi **498 mask segmentasi** lubang jalan yang sesuai dengan gambar pada folder `train/images`.

* `test/images/`
  Berisi **295 gambar** tanpa mask yang digunakan untuk proses prediksi.

---

## Task

Untuk setiap gambar pada folder `test/images`, peserta diminta untuk:

* Menghasilkan **mask segmentasi lubang jalan**
* Mask harus merepresentasikan area lubang jalan pada citra secara presisi

Mask prediksi ini akan digunakan dalam proses evaluasi sesuai dengan metrik yang telah ditentukan pada kompetisi.

---

## Submission Format

Peserta diwajibkan mengirimkan hasil prediksi dalam bentuk **file `.csv`** sesuai dengan template yang disediakan.

Format dan contoh penulisan dapat dilihat pada file `sample_submission.csv`.

### Format File Submission

```
ImageId,rle
test_001.jpg,10000 11 39200 7
test_002.jpg,
test_003.jpg,501 3 900 10
```

### Submission Columns

* **ImageId**
  Nama file gambar pada folder test (contoh: `test_001.jpg`)

* **rle**
  Hasil prediksi mask yang telah dikonversi menggunakan **Run Length Encoding (RLE)**

  * Jika gambar **tidak mengandung pothole**, kolom ini boleh dikosongkan

---

