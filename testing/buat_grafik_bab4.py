"""
testing/buat_grafik_bab4.py
===========================
Menghasilkan 3 gambar grafik & kolase nyata dari data proyek untuk BAB IV laporan akhir:
  1. testing/bab4_1_sampel_dataset.png       -> Sampel dataset (Real, Spoof Cetak, Spoof Replay HP, Unknown)
  2. testing/bab4_4_evaluasi_liveness.png    -> Confusion Matrix LOO (150+150) & Grafik 4ch vs 6ch
  3. testing/bab4_4_evaluasi_lbph_chi2.png   -> Confusion Matrix & Sebaran Chi2 LBPH (ambang 23,0)
"""

import json
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.cv.lbph import _HAAR_CASCADE, extract_lbp

SHIFTS = [(-1,-1,7), (-1,0,6), (-1,1,5), (0,1,4), (1,1,3), (1,0,2), (1,-1,1), (0,-1,0)]


def det_haar(img):
    h, w = img.shape[:2]
    if max(h, w) > 1280:
        s = 1280 / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = _HAAR_CASCADE.detectMultiScale(g, 1.1, 5, minSize=(60, 60))
    if len(faces) == 0:
        return None
    bx, by, bw, bh = max(faces, key=lambda r: r[2] * r[3])
    return img[max(0, by):min(img.shape[0], by + bh), max(0, bx):min(img.shape[1], bx + bw)]


def clbp_vecs(crop_bgr):
    fc = cv2.resize(crop_bgr, (128, 128))
    yc = cv2.cvtColor(fc, cv2.COLOR_BGR2YCrCb)
    hs = cv2.cvtColor(fc, cv2.COLOR_BGR2HSV)
    h_all = []
    for ch in [yc[:, :, 0], yc[:, :, 1], yc[:, :, 2], hs[:, :, 0], hs[:, :, 1], hs[:, :, 2]]:
        c100 = cv2.resize(ch, (100, 100))
        ctr = c100[1:-1, 1:-1]
        lbp_c = np.zeros_like(ctr, dtype=np.uint8)
        for dy, dx, bit in SHIFTS:
            lbp_c |= ((c100[1 + dy:99 + dy, 1 + dx:99 + dx] >= ctr).astype(np.uint8) << bit)
        hc, _ = np.histogram(lbp_c, bins=256, range=(0, 256))
        h_all.append(hc.astype(np.float32) / (hc.sum() + 1e-7))
    v6 = np.concatenate(h_all).astype(np.float32)
    v4 = np.concatenate(h_all[1:5]).astype(np.float32)
    return v4, v6


# ============================================================
# 1. GAMBAR 4.1 — SAMPEL DATASET NYATA
# ============================================================
samples = [
    ("Real: Faza", ROOT / "dataset baru" / "Faza" / "Faza_003.jpg"),
    ("Real: Raffin", ROOT / "dataset baru" / "Raffin" / "Raffin_003.jpg"),
    ("Real: Rafi", ROOT / "dataset baru" / "Rafy" / "Rafy_003.jpg"),
    ("Spoof: Cetak Kertas", ROOT / "spoof baru" / "print" / "print_20261128_115741_003.jpg"),
    ("Spoof: Layar HP", ROOT / "spoof baru" / "replay" / "replay_20261128_120514_003.jpg"),
    ("Non-Penghuni (Unknown)", ROOT / "dataset_unknown" / "orang_1" / "terkejut_001.jpg"),
]

fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.8))
fig.suptitle("Sampel Dataset Penelitian HOMATRIX (Real, Spoof Cetak/Replay, & Non-Penghuni)", fontsize=12.5, fontweight="bold")
for ax, (judul, path_f) in zip(axes.flat, samples):
    im = cv2.imread(str(path_f))
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    ax.set_title(f"{judul}\n({path_f.name}, {im.shape[1]}×{im.shape[0]})", fontsize=9.5, fontweight="bold")
    ax.axis("off")
plt.tight_layout()
p1 = OUT_DIR / "bab4_1_sampel_dataset.png"
plt.savefig(str(p1), dpi=130, bbox_inches="tight")
plt.close(fig)
print(f"[SAVED] {p1}")

# ============================================================
# 2. GAMBAR 4.4a — EVALUASI LIVENESS (LOO 150+150 & 4ch vs 6ch)
# ============================================================
proto = json.loads((ROOT / "api_data" / "color_lbp_proto.json").read_text(encoding="utf-8"))
real_4 = np.asarray(proto["real_exemplars"], dtype=np.float32)
spoof_4 = np.asarray(proto["spoof_exemplars"], dtype=np.float32)
real_src = proto["real_sources"]
spoof_src = proto["spoof_sources"]

# LOO 150 Real + 150 Spoof (4ch)
tp_r, fn_r, tn_s, fp_s = 0, 0, 0, 0
for i, v in enumerate(real_4):
    dr = 0.5 * np.sum(((real_4 - v) ** 2) / (real_4 + v + 1e-7), axis=1)
    dr[i] = 999.0
    ds = 0.5 * np.sum(((spoof_4 - v) ** 2) / (spoof_4 + v + 1e-7), axis=1)
    if float(np.min(dr)) < float(np.min(ds)):
        tp_r += 1
    else:
        fn_r += 1

for i, v in enumerate(spoof_4):
    ds = 0.5 * np.sum(((spoof_4 - v) ** 2) / (spoof_4 + v + 1e-7), axis=1)
    ds[i] = 999.0
    dr = 0.5 * np.sum(((real_4 - v) ** 2) / (real_4 + v + 1e-7), axis=1)
    if float(np.min(ds)) <= float(np.min(dr)):
        tn_s += 1
    else:
        fp_s += 1

# Bangun 6ch dari sources yang sama & hitung perbandingan 60+60
r6_list, s6_list = [], []
for dst, srcs in [(r6_list, real_src), (s6_list, spoof_src)]:
    for rp in srcs:
        im = cv2.imread(str(ROOT / rp))
        c = det_haar(im)
        _, v6 = clbp_vecs(c if c is not None else im)
        dst.append(v6)
real_6 = np.asarray(r6_list, dtype=np.float32)
spoof_6 = np.asarray(s6_list, dtype=np.float32)

real_map = {str(p).replace("\\", "/"): i for i, p in enumerate(real_src)}
spoof_map = {str(p).replace("\\", "/"): i for i, p in enumerate(spoof_src)}

uji_r = [p for org in ["Faza", "Raffin", "Rafy"] for p in sorted((ROOT / "dataset baru" / org).glob("*.jpg"))[:20]]
uji_sb = [p for p in sorted((ROOT / "spoof baru").rglob("*.jpg"))
          if str(p.relative_to(ROOT)).replace("\\", "/") not in spoof_map]
uji_sl = sorted((ROOT / "spoof").glob("*.*"))[:max(0, 60 - len(uji_sb))]
uji_s = (uji_sb + uji_sl)[:60]

r4_ok = s4_ok = r6_ok = s6_ok = 0
for grp, paths in [("real", uji_r), ("spoof", uji_s)]:
    for p in paths:
        im = cv2.imread(str(p))
        c = det_haar(im)
        v4, v6 = clbp_vecs(c if c is not None else im)
        rel = str(p.relative_to(ROOT)).replace("\\", "/")

        dr4 = 0.5 * np.sum(((real_4 - v4) ** 2) / (real_4 + v4 + 1e-7), axis=1)
        ds4 = 0.5 * np.sum(((spoof_4 - v4) ** 2) / (spoof_4 + v4 + 1e-7), axis=1)
        if rel in real_map: dr4[real_map[rel]] = 999.0
        if rel in spoof_map: ds4[spoof_map[rel]] = 999.0
        ok4 = float(np.min(dr4)) < float(np.min(ds4))

        dr6 = 0.5 * np.sum(((real_6 - v6) ** 2) / (real_6 + v6 + 1e-7), axis=1)
        ds6 = 0.5 * np.sum(((spoof_6 - v6) ** 2) / (spoof_6 + v6 + 1e-7), axis=1)
        if rel in real_map: dr6[real_map[rel]] = 999.0
        if rel in spoof_map: ds6[spoof_map[rel]] = 999.0
        ok6 = float(np.min(dr6)) < float(np.min(ds6))

        if grp == "real":
            r4_ok += int(ok4); r6_ok += int(ok6)
        else:
            s4_ok += int(not ok4); s6_ok += int(not ok6)

fig, ax = plt.subplots(1, 2, figsize=(12.2, 4.4))
fig.suptitle("Hasil Pengujian Gatekeeper 1 — Liveness Color-LBP", fontsize=12.5, fontweight="bold")

# Panel kiri: Confusion Matrix LOO 150+150
cm_live = np.array([[tp_r, fn_r], [fp_s, tn_s]])
ax[0].imshow(cm_live, cmap="Greens")
ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(["Prediksi: REAL", "Prediksi: SPOOF"], fontweight="bold")
ax[0].set_yticks([0, 1]); ax[0].set_yticklabels(["Aktual: REAL\n(150 citra)", "Aktual: SPOOF\n(150 citra)"], fontweight="bold")
ax[0].set_title(f"Confusion Matrix LOO (150 Real vs 150 Spoof)\nReal Lulus: {tp_r}/150 ({tp_r/150*100:.1f}%) | Spoof Ditolak: {tn_s}/150 ({tn_s/150*100:.1f}%)", fontsize=10)
for r in range(2):
    for c in range(2):
        val = cm_live[r, c]
        ax[0].text(c, r, f"{val}\n({val/150*100:.1f}%)", ha="center", va="center",
                   fontsize=11, fontweight="bold", color="white" if val > 75 else "black")

# Panel kanan: Bar chart 6ch vs 4ch (60+60)
xp = np.arange(2)
acc6 = [r6_ok / len(uji_r) * 100, s6_ok / len(uji_s) * 100]
acc4 = [r4_ok / len(uji_r) * 100, s4_ok / len(uji_s) * 100]
b6 = ax[1].bar(xp - 0.18, acc6, width=0.35, color="#64748b", label="6 Kanal Utuh (Y,Cr,Cb,H,S,V)")
b4 = ax[1].bar(xp + 0.18, acc4, width=0.35, color="#16a34a", label="4 Kanal Tanpa Y & V (Cr,Cb,H,S)")
ax[1].set_xticks(xp); ax[1].set_xticklabels(["Real Lulus (%)", "Spoof Ditolak (%)"], fontweight="bold")
ax[1].set_ylim(0, 118); ax[1].set_ylabel("Akurasi (%)")
ax[1].set_title("Perbandingan 6 Kanal vs 4 Kanal (60 Real + 60 Spoof)", fontsize=10)
for b in [*b6, *b4]:
    ax[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{b.get_height():.1f}%", ha="center", fontweight="bold", fontsize=9.5)
ax[1].legend(loc="lower right", fontsize=8.5); ax[1].grid(axis="y", alpha=0.25)

plt.tight_layout()
p2 = OUT_DIR / "bab4_4_evaluasi_liveness.png"
plt.savefig(str(p2), dpi=130, bbox_inches="tight")
plt.close(fig)
print(f"[SAVED] {p2} | LOO: TP={tp_r}/150 TN={tn_s}/150 | 6ch=({r6_ok},{s6_ok}) 4ch=({r4_ok},{s4_ok})")

# ============================================================
# 3. GAMBAR 4.4b — EVALUASI LBPH IDENTITAS (Holdout 75 + Unknown 70)
# ============================================================
real_by_p = {}
for pdir in ["Faza", "Raffin", "Rafy"]:
    key = "Rafi" if pdir == "Rafy" else pdir
    vecs = []
    for f in sorted((ROOT / "dataset baru" / pdir).glob("*.jpg")):
        c = det_haar(cv2.imread(str(f)))
        if c is not None:
            g100 = cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), (100, 100))
            vecs.append(extract_lbp(cv2.equalizeHist(g100)))
        if len(vecs) == 50:
            break
    real_by_p[key] = vecs

enroll_75 = {k: np.asarray(v[0::2], dtype=np.float32) for k, v in real_by_p.items()}
full_150 = {k: np.asarray(v, dtype=np.float32) for k, v in real_by_p.items()}

res_dists, res_ok = [], 0
for k, vlist in real_by_p.items():
    for v in vlist[1::2]:
        best_n, best_d = None, 999.0
        for pn, mat in enroll_75.items():
            d = float(np.min(0.5 * np.sum(((mat - v) ** 2) / (mat + v + 1e-7), axis=1)))
            if d < best_d:
                best_d, best_n = d, pn
        res_dists.append(best_d)
        if best_d <= 23.0 and best_n == k:
            res_ok += 1

unk_dists = []
for f in sorted((ROOT / "dataset_unknown").rglob("*.jpg")):
    c = det_haar(cv2.imread(str(f)))
    if c is None:
        continue
    g100 = cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), (100, 100))
    v = extract_lbp(cv2.equalizeHist(g100))
    bd = min(float(np.min(0.5 * np.sum(((mat - v) ** 2) / (mat + v + 1e-7), axis=1))) for mat in full_150.values())
    unk_dists.append(bd)

unk_rej = sum(1 for d in unk_dists if d > 23.0)
res_fn = len(res_dists) - res_ok
unk_fa = len(unk_dists) - unk_rej

fig, ax = plt.subplots(1, 2, figsize=(12.6, 4.4), gridspec_kw={"width_ratios": [1, 1.35]})
fig.suptitle("Hasil Pengujian Gatekeeper 2 — Identitas LBPH (Ambang Batas χ² ≤ 23,0)", fontsize=12.5, fontweight="bold")

cm_id = np.array([[res_ok, res_fn], [unk_fa, unk_rej]])
ax[0].imshow(cm_id, cmap="Blues")
ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(["Diterima\n(χ² ≤ 23,0)", "Ditolak\n(χ² > 23,0)"], fontweight="bold")
ax[0].set_yticks([0, 1]); ax[0].set_yticklabels(["Penghuni Holdout\n(75 citra)", "Orang Asing\n(70 citra)"], fontweight="bold")
ax[0].set_title(f"Confusion Matrix Identitas\nPenghuni Lulus: {res_ok}/75 ({res_ok/75*100:.1f}%) | Tolak Asing: {unk_rej}/70 ({unk_rej/70*100:.1f}%)", fontsize=10)
totals_row = [len(res_dists), len(unk_dists)]
for r in range(2):
    for c in range(2):
        val = cm_id[r, c]
        ax[0].text(c, r, f"{val}\n({val/totals_row[r]*100:.1f}%)", ha="center", va="center",
                   fontsize=11, fontweight="bold", color="white" if val > 35 else "black")

# Panel kanan: Histogram/Distribusi Chi2 Penghuni vs Orang Asing
ax[1].hist(res_dists, bins=18, alpha=0.75, color="#16a34a", label=f"Penghuni Holdout (n={len(res_dists)}, mean={np.mean(res_dists):.2f})")
ax[1].hist(unk_dists, bins=18, alpha=0.75, color="#dc2626", label=f"Orang Asing / Unknown (n={len(unk_dists)}, mean={np.mean(unk_dists):.2f})")
ax[1].axvline(23.0, color="#111827", ls="--", lw=2.2, label="Ambang Batas (χ² = 23,0)")
ax[1].set_xlabel("Jarak Chi-Square (χ²) ke Exemplar Terdekat")
ax[1].set_ylabel("Jumlah Citra Uji")
ax[1].set_title("Pemisahan Jarak χ² Penghuni vs Orang Asing", fontsize=10)
ax[1].legend(fontsize=8.5); ax[1].grid(axis="y", alpha=0.25)

plt.tight_layout()
p3 = OUT_DIR / "bab4_4_evaluasi_lbph_chi2.png"
plt.savefig(str(p3), dpi=130, bbox_inches="tight")
plt.close(fig)
print(f"[SAVED] {p3} | Resident={res_ok}/{len(res_dists)} | Unknown_rej={unk_rej}/{len(unk_dists)}")
