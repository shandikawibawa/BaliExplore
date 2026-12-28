# BaliExplore

Mesin pencari dokumen warisan budaya Bali berbasis Information Retrieval menggunakan Python, Streamlit, TF-IDF, dan Cosine Similarity.

## Ringkasan sistem

BaliExplore membaca koleksi dokumen PDF berbahasa Indonesia dari folder `documents/`, mencocokkan metadata dari `documents/metadata.json`, membangun inverted index serta matriks TF-IDF, lalu mengurutkan hasil pencarian berdasarkan skor Cosine Similarity.

Komponen utama proyek:

- `app_streamlit.py`: antarmuka web Streamlit dengan pencarian teks, filter kategori dinamis, tampilan arsip per kategori, dan tombol unduh PDF.
- `ir_engine.py`: pipeline ekstraksi PDF (`pdfplumber` dengan fallback `pypdf`), preprocessing teks Indonesia (case folding, tokenisasi, stopword NLTK, stemming Sastrawi berbasis kamus `frozenset`), cache indeks di disk, inverted index, TF-IDF, dan ranking Cosine Similarity.
- `evaluate.py` dan `eval_queries.json`: skrip dan dataset uji untuk mengukur kualitas pencarian dengan metrik Precision@K, Recall@K, F1@K, MRR, dan MAP.
- `documents/`: berisi 20 file PDF budaya Bali dan `metadata.json`.

## Struktur folder

```text
baliexplore-main/
├── app_streamlit.py
├── ir_engine.py
├── evaluate.py
├── eval_queries.json
├── requirements.txt
├── README.md
└── documents/
    ├── metadata.json
    └── 01_Calonarang.pdf ... 20_Sastra_Kakawin_Ramayana.pdf
```

## Dataset dan metadata

Korpus saat ini berisi 20 dokumen PDF yang terbagi rata ke dalam 5 kategori (masing-masing 4 dokumen):

- Adat dan Tradisi Bali (`DOC-01` sampai `DOC-04`)
- Seni dan Budaya (`DOC-05` sampai `DOC-08`)
- Sejarah dan Arsitektur (`DOC-09` sampai `DOC-12`)
- Pakaian dan Kerajinan (`DOC-13` sampai `DOC-16`)
- Sastra dan Pengetahuan Lokal (`DOC-17` sampai `DOC-20`)

Setiap entri pada `documents/metadata.json` menggunakan struktur berikut:

```json
{
  "doc_id": "DOC-03",
  "filename": "03_Upacara_Ngaben.pdf",
  "title": "Upacara Ngaben sebagai Ritual Penyucian Roh Leluhur",
  "category": "Adat dan Tradisi Bali",
  "source": "BADHI & ANU Library"
}
```

## Instalasi dan cara menjalankan

1. Pasang dependensi Python dari root proyek:

```bash
pip install -r requirements.txt
```

2. Jalankan aplikasi web Streamlit:

```bash
streamlit run app_streamlit.py
```

3. Buka alamat lokal yang ditampilkan di terminal (umumnya `http://localhost:8501`).

Corpus stopword Bahasa Indonesia dari NLTK akan diunduh otomatis jika belum tersedia di sistem. Pada pemuatan pertama, indeks disimpan ke `documents/.baliexplore_index_cache.json` dan diperbarui otomatis jika ada perubahan ukuran atau waktu ubah pada file PDF maupun `metadata.json`.

## Evaluasi Information Retrieval

Jalankan skrip evaluasi dari root proyek untuk menghitung metrik kualitas pencarian pada 12 query uji di `eval_queries.json`:

```bash
python evaluate.py --k 3
```

Untuk mengubah nilai cutoff `K` atau menyimpan output JSON:

```bash
python evaluate.py --k 5 --json-out eval_results.json
```

Hasil pengujian aktual pada korpus 20 dokumen dan 12 query uji:

| Cutoff K | Precision@K | Recall@K | F1@K | MRR | MAP |
| --- | ---: | ---: | ---: | ---: | ---: |
| K = 3 | 0.5000 | 0.9722 | 0.6389 | 1.0000 | 0.9792 |
| K = 5 | 0.3167 | 1.0000 | 0.4673 | 1.0000 | 0.9792 |

## Catatan kinerja indexing

Pada implementasi bawaan Sastrawi (`ArrayDictionary`), pencarian kata dasar menggunakan pemindaian linear pada daftar ~30.000 kata sehingga indexing 20 PDF membutuhkan sekitar 48 detik (46.7 detik pada tahap stemming). Di `ir_engine.py`, kamus Sastrawi diganti dengan `_SetDictionary` berbasis `frozenset` dan ditambahkan cache indeks tervalidasi SHA-256:

- Cold indexing tanpa cache disk (median 5 pengujian): 0.955 detik (rentang 0.856 sampai 1.033 detik), dengan batas utama pada ekstraksi teks PDF oleh `pdfplumber`.
- Warm load dari cache disk (median 5 pengujian): 0.010 detik (rentang 0.009 sampai 0.011 detik).

## Troubleshooting

- **Error `metadata.json tidak ditemukan`**: pastikan file `documents/metadata.json` tersedia di dalam folder proyek.
- **Error stopword NLTK saat offline**: unduh corpus sekali saat terhubung internet dengan menjalankan `python -c "import nltk; nltk.download('stopwords')"`.
- **Dokumen PDF baru belum muncul di Streamlit**: klik menu reload atau restart proses `streamlit run app_streamlit.py`. Cache disk otomatis mendeteksi perubahan file PDF dan `metadata.json`.
