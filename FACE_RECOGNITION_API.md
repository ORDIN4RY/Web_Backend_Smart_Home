# Spesifikasi Request & Response Face Recognition (AI & PCV)

Dokumen ini merangkum daftar **request** yang diterima oleh backend/model Face Recognition serta daftar dan contoh **response** JSON untuk mode **AI** (`mode="ai"`) dan **PCV / CV Klasik** (`mode="cv"`).

Sumber kode:
- Endpoint recognition: `routes/recognize.py`
- Endpoint enrollment & manajemen wajah: `routes/faces.py`
- Endpoint konfigurasi threshold & margin: `routes/config.py`
- Endpoint status & kesehatan komponen: `routes/health.py`
- Pipeline AI: `core/ai/pipeline.py`, `core/ai/detector.py`, `core/ai/anti_spoof.py`, `core/ai/recognizer.py`
- Pipeline PCV (CV Klasik): `core/cv/lbph.py`, `core/cv/lbp_liveness.py`
- Engine orchestrator: `core/engine.py`

---

## Bagian 1 — Daftar Request yang Diterima Model & API

### 1.1 Endpoint Utama Recognition: `POST /api/recognize`

Endpoint ini menerima foto untuk dideteksi, dicek liveness (anti-spoof), dan dikenali menggunakan mode **AI** atau **PCV (`cv`)**.

#### Pemilihan Mode (`mode`)
Parameter `mode` dibaca dari `request.form.get("mode") or request.args.get("mode") or "ai"`:
- **`"ai"`** *(default)*: YuNet (fallback Haar) → MiniFASNet → SFace (fallback MobileFaceNet) + Cosine Similarity.
- **`"cv"`** *(PCV / CV Klasik)*: Haar Cascade → Color-LBP 1-NN Chi-Square → Grayscale 100×100 + EqualizeHist → LBPH 8×8 (16.384-D) + Multi-Exemplar Chi-Square.

> **Catatan:** Jika mengirim request dengan `Content-Type: application/json`, `mode` harus dikirim lewat **query parameter** (contoh: `POST /api/recognize?mode=cv`), karena `request.form` hanya membaca `multipart/form-data`.

#### Format Request 1: `multipart/form-data`
- `photo` *(wajib)*: file gambar (JPEG/PNG).
- `mode` *(opsional)*: `"ai"` atau `"cv"` (bisa di form-data atau query string `?mode=...`).

**Contoh `curl` (Mode AI):**
```bash
curl -X POST http://127.0.0.1:5000/api/recognize \
  -F "photo=@foto.jpg" \
  -F "mode=ai"
```

**Contoh `curl` (Mode PCV):**
```bash
curl -X POST http://127.0.0.1:5000/api/recognize \
  -F "photo=@foto.jpg" \
  -F "mode=cv"
```

#### Format Request 2: `application/json`
- `image_base64` *(wajib)*: string gambar terenkode base64.
- `mode` *(opsional, via query parameter)*: `?mode=ai` atau `?mode=cv`.

**Contoh `curl` (JSON Base64, Mode PCV):**
```bash
curl -X POST "http://127.0.0.1:5000/api/recognize?mode=cv" \
  -H "Content-Type: application/json" \
  -d '{
    "image_base64": "/9j/4AAQSkZJRgABAQAAAQABAAD..."
  }'
```

#### Error Validasi Request (`routes/recognize.py`)
- **`400 Bad Request`** — field `photo` tidak ada di form-data:
  ```json
  {"error": "field 'photo' tidak ada di form-data"}
  ```
- **`400 Bad Request`** — file `photo` kosong:
  ```json
  {"error": "file photo kosong"}
  ```
- **`400 Bad Request`** — field `image_base64` kosong:
  ```json
  {"error": "field 'image_base64' tidak boleh kosong"}
  ```
- **`400 Bad Request`** — `image_base64` tidak valid:
  ```json
  {"error": "image_base64 tidak valid (bukan base64)"}
  ```
- **`415 Unsupported Media Type`** — `Content-Type` bukan `multipart/form-data` atau `application/json`:
  ```json
  {"error": "Content-Type harus multipart/form-data atau application/json"}
  ```

---

### 1.2 Endpoint Pendaftaran Wajah (Enrollment)

#### `POST /api/enroll/photo` — Daftar Wajah dari Foto Upload
Menyimpan prototype embedding **AI** (SFace/MFN) dan sekaligus histogram **PCV** (LBPH) ke store.
- **Format `multipart/form-data`**:
  - `nama` *(wajib, maks 50 karakter, tanpa `/` atau `\`)*
  - `photo` *(wajib, file JPEG/PNG)*
- **Format `application/json`**:
  - `nama` *(wajib)*
  - `image_base64` *(wajib)*

**Contoh `curl` (multipart):**
```bash
curl -X POST http://127.0.0.1:5000/api/enroll/photo \
  -F "nama=Faris" \
  -F "photo=@faris.jpg"
```

**Contoh `curl` (JSON):**
```bash
curl -X POST http://127.0.0.1:5000/api/enroll/photo \
  -H "Content-Type: application/json" \
  -d '{
    "nama": "Faris",
    "image_base64": "/9j/4AAQSkZJRgABAQAAAQABAAD..."
  }'
```

**Contoh Response `200 OK`:**
```json
{
  "nama": "Faris",
  "jumlah_frame": 1,
  "pesan": "Wajah 'Faris' berhasil didaftarkan dari foto (AI + CV prototype)"
}
```

#### `POST /api/enroll` — Daftar Wajah dari Kamera Live Backend
- **Body `application/json`**:
  ```json
  {"nama": "Faris"}
  ```
- **Contoh `curl`**:
  ```bash
  curl -X POST http://127.0.0.1:5000/api/enroll \
    -H "Content-Type: application/json" \
    -d '{"nama": "Faris"}'
  ```

#### `GET /api/faces` & `DELETE /api/faces/<nama>`
- `GET /api/faces`: mengambil daftar seluruh wajah terdaftar.
- `DELETE /api/faces/Faris`: menghapus wajah `"Faris"` dari database.

---

### 1.3 Endpoint Konfigurasi Parameter Model & Status

#### `POST /api/config/threshold`
Mengubah threshold cosine similarity untuk recognition mode AI (nilai float `0.0`–`1.0`).
```json
{"threshold": 0.45}
```

#### `POST /api/config/fas_threshold`
Mengubah threshold liveness MiniFASNet (nilai float `0.0`–`1.0`).
```json
{"fas_threshold": 0.65}
```

#### `POST /api/config/margin`
Mengubah margin crop bounding box wajah saat ekstraksi embedding (nilai float `0.0`–`1.0`).
```json
{"margin": 0.1}
```

#### Endpoint Monitoring (`GET`)
- `GET /api/health` — cek kesiapan model AI (`model`, `fas_model`, `detektor`, `kamera`, `threshold`, `fas_threshold`).
- `GET /api/status` — snapshot penuh hasil recognition terakhir dari worker kamera live.
- `GET /api/config` — konfigurasi backend aktif.

---

### 1.4 Input Internal yang Diterima Langsung oleh Model (Level Kode)

| Pipeline | Komponen / Model | Input yang Diterima |
|---|---|---|
| **AI** (`core/ai/pipeline.py`) | **Detector** (YuNet ONNX / Haar fallback) | `frame` BGR (`np.ndarray`, di-resize max sisi 1280px pada upload) |
| **AI** (`core/ai/anti_spoof.py`) | **AntiSpoofChecker** (MiniFASNetV2 + MiniFASNetV1SE) | `frame` BGR + `box: (x, y, w, h)` |
| **AI** (`core/ai/recognizer.py`) | **Recognizer** (SFace ONNX / MobileFaceNet) | `frame` BGR + `box` + `landmarks` (5 titik) + `margin` → aligned crop 112×112 → embedding 128-D L2-normalized |
| **PCV** (`core/cv/lbph.py`) | **Haar Cascade** | `gray_frame` (dari BGR max sisi 1280px) |
| **PCV** (`core/cv/lbp_liveness.py`) | **Color-LBP Liveness** | `face_crop` BGR + `real_mat` + `spoof_mat` + `threshold` (`0.08`) |
| **PCV** (`core/cv/lbph.py`) | **LBPH Extractor & Matcher** | `equalized` grayscale 100×100 (`equalizeHist`) → vektor 16.384-D (grid 8×8) → dibandingkan ke `lbph_db` |

---

## Bagian 2 — List & Contoh Respon Mode **AI** (`mode="ai"`)

### 2.1 Daftar Field Respon Mode AI

1. **200 OK — Wajah REAL (Dikenali / Unknown)**:
   - `granted` (`bool`): `true` jika `skor >= threshold`, `false` jika unknown
   - `wajah` (`string | null`): nama orang jika `granted == true`, selain itu `null`
   - `skor` (`float`): skor cosine similarity (dibulatkan 3 desimal)
   - `threshold` (`float`): threshold cosine similarity aktif (`store.threshold()`)
   - `liveness` (`bool`): `true`
   - `liveness_skor` (`float`): skor liveness (dibulatkan 3 desimal)
   - `catatan` (`string`): `"dikenali: <nama>"` atau `"wajah REAL, skor di bawah threshold (unknown)"`
   - `bbox` (`object`): `{"x": int, "y": int, "w": int, "h": int, "frame_w": int, "frame_h": int}`

2. **200 OK — Wajah REAL, Belum Ada Wajah Terdaftar**:
   - `granted` (`false`), `wajah` (`null`), `liveness` (`true`), `liveness_skor`, `catatan`, `bbox`

3. **403 Forbidden — Spoof Terdeteksi** *(MiniFASNet)*:
   - `granted` (`false`), `wajah` (`null`), `liveness` (`false`), `liveness_skor`, `catatan`, `bbox`

4. **Error (`400`, `404`, `503`, `500`)**:
   - `error` (`string`), dan `alasan` (`string`) khusus pada `503`

---

### 2.2 Contoh Respon Mode AI

#### a. `200 OK` — Wajah Dikenali (`granted: true`)
```json
{
  "granted": true,
  "wajah": "Faris",
  "skor": 0.812,
  "threshold": 0.5,
  "liveness": true,
  "liveness_skor": 0.945,
  "catatan": "dikenali: Faris",
  "bbox": {
    "x": 210,
    "y": 140,
    "w": 240,
    "h": 310,
    "frame_w": 720,
    "frame_h": 960
  }
}
```

#### b. `200 OK` — Wajah Tidak Dikenali / Unknown (`granted: false`)
```json
{
  "granted": false,
  "wajah": null,
  "skor": 0.315,
  "threshold": 0.5,
  "liveness": true,
  "liveness_skor": 0.912,
  "catatan": "wajah REAL, skor di bawah threshold (unknown)",
  "bbox": {
    "x": 210,
    "y": 140,
    "w": 240,
    "h": 310,
    "frame_w": 720,
    "frame_h": 960
  }
}
```

#### c. `200 OK` — Wajah REAL, Belum Ada Wajah Terdaftar
```json
{
  "granted": false,
  "wajah": null,
  "liveness": true,
  "liveness_skor": 0.92,
  "catatan": "wajah REAL, belum ada wajah terdaftar",
  "bbox": {
    "x": 210,
    "y": 140,
    "w": 240,
    "h": 310,
    "frame_w": 720,
    "frame_h": 960
  }
}
```

#### d. `403 Forbidden` — Spoof Terdeteksi (MiniFASNet)
```json
{
  "granted": false,
  "wajah": null,
  "liveness": false,
  "liveness_skor": 0.214,
  "catatan": "DITOLAK: spoof / foto layar terdeteksi (skor real: 0.21)",
  "bbox": {
    "x": 210,
    "y": 140,
    "w": 240,
    "h": 310,
    "frame_w": 720,
    "frame_h": 960
  }
}
```

#### e. Error Respon (`400`, `404`, `503`, `500`)
```json
// 404 Not Found
{"error": "tidak ada wajah terdeteksi di foto"}

// 400 Bad Request
{"error": "crop wajah terlalu kecil"}
// atau
{"error": "gambar tidak bisa di-decode"}

// 503 Service Unavailable
{"error": "model belum dimuat", "alasan": "File model SFace tidak ditemukan: models/face_recognition_sface_2021dec.onnx"}

// 500 Internal Server Error
{"error": "recognize_photo (AI) gagal: <detail exception>"}
```

---

## Bagian 3 — List & Contoh Respon Mode **PCV / CV Klasik** (`mode="cv"`)

### 3.1 Daftar Field Respon Mode PCV (`cv`)

1. **200 OK — Liveness REAL (lanjut ke Prapemrosesan & LBPH)**:
   - `granted` (`bool`): `true` jika `best_dist <= lbph_threshold`
   - `wajah` (`string | null`): nama terbaik jika `granted == true`, selain itu `null`
   - `mode` (`string`): `"cv"`
   - `metode` (`string`): `"CV Klasik (Haar + Color-LBP + LBPH)"`
   - `liveness` (`bool`): `true`
   - `liveness_skor` (`float`): skor liveness (`0.0`–`1.0`, 3 desimal)
   - `distance_chi2_liveness` (`float`): jarak Chi-Square ke galeri Real (`d_real`)
   - `distance_chi2_spoof` (`float`): jarak Chi-Square ke galeri Spoof (`d_spoof`)
   - `threshold_chi2_liveness` (`float`): threshold Color-LBP (`lbp_thresh`, default `0.08`)
   - `skor` (`float`): confidence ternormalisasi dari jarak LBPH (3 desimal)
   - `distance_chi2` (`float`): jarak Chi-Square LBPH terbaik (2 desimal)
   - `threshold` (`float`): threshold LBPH (default `23.0`)
   - `threshold_chi2` (`float`): threshold LBPH (sama dengan `threshold`)
   - `semua_jarak` (`object`): map `{"<nama>": <jarak_chi2>}` terhadap seluruh wajah di database LBPH
   - `dimensi_vektor` (`int`): panjang vektor fitur LBPH (`16384`)
   - `tahapan` (`list[string]`): 5 poin ringkasan tahapan pipeline
   - `catatan` (`string`): `"<nama> (χ² = <jarak> ≤ <threshold>)"` atau `"Tidak dikenal (χ² = <jarak> > <threshold>)"`
   - `bbox` (`object`): `{"x": int, "y": int, "w": int, "h": int, "frame_w": int, "frame_h": int}`
   - `previews` (`list[object]`): 6 item preview (`step` 1–6), tiap item berisi `{"step": int, "label": string, "desc": string, "image": "<base64 JPEG>"}`

2. **403 Forbidden — Spoof Terdeteksi di Gatekeeper 1 (berhenti sebelum LBPH)**:
   - `granted` (`false`), `wajah` (`null`), `mode` (`"cv"`), `metode`, `liveness` (`false`), `liveness_skor`, `distance_chi2_liveness`, `distance_chi2_spoof`, `threshold_chi2_liveness`, `catatan`, `bbox`, `tahapan` (3 item), `previews` (3 item: `step` 1–3)

3. **Error (`400`, `404`, `500`)**:
   - `error` (`string`)

---

### 3.2 Contoh Respon Mode PCV (`cv`)

#### a. `200 OK` — Wajah Dikenali (`granted: true`)
```json
{
  "granted": true,
  "wajah": "Faris",
  "mode": "cv",
  "metode": "CV Klasik (Haar + Color-LBP + LBPH)",
  "liveness": true,
  "liveness_skor": 0.812,
  "distance_chi2_liveness": 0.0421,
  "distance_chi2_spoof": 0.1845,
  "threshold_chi2_liveness": 0.08,
  "skor": 0.559,
  "distance_chi2": 15.2,
  "threshold": 23.0,
  "threshold_chi2": 23.0,
  "semua_jarak": {
    "Faris": 15.2,
    "Budi": 28.45
  },
  "dimensi_vektor": 16384,
  "tahapan": [
    "1. Deteksi Haar Cascade → ROI BGR",
    "2. Liveness Color-LBP (Cr,Cb,H,S): d_real=0.042 < d_spoof=0.185 → REAL",
    "3. Prapemrosesan: Gray 100×100 + EqualizeHist",
    "4. Ekstraksi LBPH: Grid 8×8 (16.384-D)",
    "5. Identitas Chi-Square: χ²=15.20 ≤ 23.0 → Diterima (Faris)"
  ],
  "catatan": "Faris (χ² = 15.20 ≤ 23.0)",
  "bbox": {
    "x": 205,
    "y": 135,
    "w": 250,
    "h": 250,
    "frame_w": 720,
    "frame_h": 960
  },
  "previews": [
    {"step": 1, "label": "Deteksi Haar", "desc": "Crop ROI BGR", "image": "<base64_jpeg>"},
    {"step": 2, "label": "Krominans Cr | Cb", "desc": "Kanal YCrCb (tanpa Y)", "image": "<base64_jpeg>"},
    {"step": 3, "label": "Krominans H | S", "desc": "Kanal HSV (tanpa V)", "image": "<base64_jpeg>"},
    {"step": 4, "label": "Prapemrosesan", "desc": "Gray 100×100 + EqualizeHist", "image": "<base64_jpeg>"},
    {"step": 5, "label": "Citra LBP", "desc": "8-Tetangga, R=1 (98×98)", "image": "<base64_jpeg>"},
    {"step": 6, "label": "Histogram LBPH", "desc": "Grid 8×8 (16.384-D)", "image": "<base64_jpeg>"}
  ]
}
```

#### b. `200 OK` — Wajah Tidak Dikenali / Unknown (`granted: false`)
```json
{
  "granted": false,
  "wajah": null,
  "mode": "cv",
  "metode": "CV Klasik (Haar + Color-LBP + LBPH)",
  "liveness": true,
  "liveness_skor": 0.785,
  "distance_chi2_liveness": 0.0512,
  "distance_chi2_spoof": 0.1904,
  "threshold_chi2_liveness": 0.08,
  "skor": 0.206,
  "distance_chi2": 27.4,
  "threshold": 23.0,
  "threshold_chi2": 23.0,
  "semua_jarak": {
    "Faris": 27.4,
    "Budi": 31.85
  },
  "dimensi_vektor": 16384,
  "tahapan": [
    "1. Deteksi Haar Cascade → ROI BGR",
    "2. Liveness Color-LBP (Cr,Cb,H,S): d_real=0.051 < d_spoof=0.190 → REAL",
    "3. Prapemrosesan: Gray 100×100 + EqualizeHist",
    "4. Ekstraksi LBPH: Grid 8×8 (16.384-D)",
    "5. Identitas Chi-Square: χ²=27.40 ≤ 23.0 → Ditolak (Unknown)"
  ],
  "catatan": "Tidak dikenal (χ² = 27.40 > 23.0)",
  "bbox": {
    "x": 205,
    "y": 135,
    "w": 250,
    "h": 250,
    "frame_w": 720,
    "frame_h": 960
  },
  "previews": [
    {"step": 1, "label": "Deteksi Haar", "desc": "Crop ROI BGR", "image": "<base64_jpeg>"},
    {"step": 2, "label": "Krominans Cr | Cb", "desc": "Kanal YCrCb (tanpa Y)", "image": "<base64_jpeg>"},
    {"step": 3, "label": "Krominans H | S", "desc": "Kanal HSV (tanpa V)", "image": "<base64_jpeg>"},
    {"step": 4, "label": "Prapemrosesan", "desc": "Gray 100×100 + EqualizeHist", "image": "<base64_jpeg>"},
    {"step": 5, "label": "Citra LBP", "desc": "8-Tetangga, R=1 (98×98)", "image": "<base64_jpeg>"},
    {"step": 6, "label": "Histogram LBPH", "desc": "Grid 8×8 (16.384-D)", "image": "<base64_jpeg>"}
  ]
}
```

#### c. `403 Forbidden` — Spoof Terdeteksi di Gatekeeper 1
```json
{
  "granted": false,
  "wajah": null,
  "mode": "cv",
  "metode": "CV Klasik (Haar + Color-LBP + LBPH)",
  "liveness": false,
  "liveness_skor": 0.219,
  "distance_chi2_liveness": 0.192,
  "distance_chi2_spoof": 0.054,
  "threshold_chi2_liveness": 0.08,
  "catatan": "Spoof (d_real=0.192 ≥ d_spoof=0.054)",
  "bbox": {
    "x": 205,
    "y": 135,
    "w": 250,
    "h": 250,
    "frame_w": 720,
    "frame_h": 960
  },
  "tahapan": [
    "1. Deteksi Haar Cascade → ROI BGR",
    "2. Liveness Color-LBP (Cr,Cb,H,S): d_real=0.192 ≥ d_spoof=0.054 → SPOOF",
    "3. Ditolak di Gatekeeper 1 (tidak lanjut ke LBPH)"
  ],
  "previews": [
    {"step": 1, "label": "Deteksi Haar", "desc": "Crop ROI BGR", "image": "<base64_jpeg>"},
    {"step": 2, "label": "Krominans Cr | Cb", "desc": "Kanal YCrCb (tanpa Y)", "image": "<base64_jpeg>"},
    {"step": 3, "label": "Krominans H | S", "desc": "Kanal HSV (tanpa V)", "image": "<base64_jpeg>"}
  ]
}
```

#### d. Error Respon (`400`, `404`, `500`)
```json
// 404 Not Found
{"error": "tidak ada wajah terdeteksi (Haar Cascade)"}

// 400 Bad Request
{"error": "gambar tidak bisa di-decode"}

// 500 Internal Server Error
{"error": "ekstraksi CV gagal: <detail exception>"}
```
