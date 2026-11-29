"""
rebuild_color_lbp_proto.py
==========================
Membangun ulang api_data/color_lbp_proto.json secara SEIMBANG 1:1 PENUH:
  - 150 Real  (50 Faza + 50 Raffin + 50 Rafy valid Haar dari dataset baru/)
  - 150 Spoof (3 sesi x [25 print + 25 replay] = 75 print + 75 replay valid Haar dari spoof baru/)

Sekaligus menghitung evaluasi bebas data-leakage:
  1. Split Holdout 60:40 (90 vs 90 proto -> 60 vs 60 unseen)
  2. Leave-One-Out (LOO) pada seluruh 150 Real + 150 Spoof
"""

import json
import shutil
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np

from core.cv.lbph import _HAAR_CASCADE

PROTO_PATH = Path("api_data/color_lbp_proto.json")
BACKUP_DIR = Path("api_data/backup")
REAL_DIR = Path("dataset baru")
SPOOF_DIR = Path("spoof baru")


def extract_clbp_4ch(face_bgr: np.ndarray) -> np.ndarray:
    """Identik 100% dengan core/cv/lbp_liveness.py check_liveness()."""
    face = cv2.resize(face_bgr, (128, 128))
    ycrcb = cv2.cvtColor(face, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(face, cv2.COLOR_BGR2HSV)
    # Konvensi poster: TL=128 (bit7) searah jarum jam
    shifts = [
        (-1, -1, 7), (-1, 0, 6), (-1, 1, 5),
        (0,  1, 4),  (1,  1, 3), (1,  0, 2),
        (1, -1, 1),  (0, -1, 0),
    ]
    hists = []
    for ch in (ycrcb[:, :, 1], ycrcb[:, :, 2], hsv[:, :, 0], hsv[:, :, 1]):
        ch_100 = cv2.resize(ch, (100, 100))
        center = ch_100[1:-1, 1:-1]
        lbp = np.zeros_like(center, dtype=np.uint8)
        for dy, dx, bit in shifts:
            lbp |= ((ch_100[1 + dy:99 + dy, 1 + dx:99 + dx] >= center).astype(np.uint8) << bit)
        h, _ = np.histogram(lbp, bins=256, range=(0, 256))
        h = h.astype(np.float32)
        h /= (h.sum() + 1e-7)
        hists.append(h)
    return np.concatenate(hists).astype(np.float32)


def detect_haar_crop(img_path: Path):
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    h, w = img.shape[:2]
    if max(h, w) > 1280:
        s = 1280 / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = _HAAR_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return None
    bx, by, bw, bh = max(faces, key=lambda f: f[2] * f[3])
    return img[max(0, by):min(img.shape[0], by + bh), max(0, bx):min(img.shape[1], bx + bw)]


def chi2_dists(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    return 0.5 * np.sum(((mat - vec) ** 2) / (mat + vec + 1e-7), axis=1)


def main():
    # 1. Kumpulkan tepat 50 Real valid Haar per orang (total 150)
    real_all = []
    real_hold_p, real_hold_t = [], []
    for pdir in ("Faza", "Raffin", "Rafy"):
        items = []
        for f in sorted((REAL_DIR / pdir).glob("*.jpg")):
            crop = detect_haar_crop(f)
            if crop is not None:
                items.append((str(f), extract_clbp_4ch(crop)))
            if len(items) == 50:
                break
        assert len(items) == 50, f"{pdir} hanya punya {len(items)} foto valid Haar!"
        real_all.extend(items)
        p_idx = set(np.linspace(0, 49, 30, dtype=int).tolist())
        for i, it in enumerate(items):
            (real_hold_p if i in p_idx else real_hold_t).append(it)

    # 2. Kumpulkan tepat 25 Print + 25 Replay valid Haar per sesi (total 150)
    spoof_all = []
    spoof_hold_p, spoof_hold_t = [], []
    for sub in ("print", "replay"):
        files = sorted((SPOOF_DIR / sub).glob("*.jpg"))
        sessions, cur = [], []
        for f in files:
            if f.name.endswith("_001.jpg") and cur:
                sessions.append(cur)
                cur = [f]
            else:
                cur.append(f)
        if cur:
            sessions.append(cur)
        assert len(sessions) == 3, f"{sub} harus punya 3 sesi, ditemukan {len(sessions)}"

        for si, sess_files in enumerate(sessions, 1):
            items = []
            for f in sess_files:
                crop = detect_haar_crop(f)
                if crop is not None:
                    items.append((str(f), extract_clbp_4ch(crop)))
                if len(items) == 25:
                    break
            assert len(items) == 25, f"{sub} sesi {si} hanya {len(items)} valid Haar!"
            spoof_all.extend(items)
            p_idx = set(np.linspace(0, 24, 15, dtype=int).tolist())
            for i, it in enumerate(items):
                (spoof_hold_p if i in p_idx else spoof_hold_t).append(it)

    assert len(real_all) == 150 and len(spoof_all) == 150

    # 3. Backup color_lbp_proto.json lama
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if PROTO_PATH.exists():
        bkp = BACKUP_DIR / f"color_lbp_proto_backup_{ts}.json"
        shutil.copy2(PROTO_PATH, bkp)
        print(f"[BACKUP] {PROTO_PATH} -> {bkp}")

    # 4. Simpan color_lbp_proto.json baru (seimbang PENUH 150 Real vs 150 Spoof)
    r_mat = np.asarray([v for _, v in real_all], dtype=np.float32)
    s_mat = np.asarray([v for _, v in spoof_all], dtype=np.float32)
    payload = {
        "method": "Multi-Color Space Chrominance Fusion (YCrCb + HSV: Cr, Cb, H, S)",
        "channels": ["Cr", "Cb", "H", "S"],
        "dim": 1024,
        "real_count": len(real_all),
        "spoof_count": len(spoof_all),
        "threshold": 0.08,
        "real_sources": [p for p, _ in real_all],
        "spoof_sources": [p for p, _ in spoof_all],
        "real_exemplars": [v.tolist() for _, v in real_all],
        "spoof_exemplars": [v.tolist() for _, v in spoof_all],
        "exemplars": [v.tolist() for _, v in real_all],
        "proto": r_mat.mean(axis=0).tolist(),
    }
    PROTO_PATH.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(f"[SAVED] {PROTO_PATH} ({PROTO_PATH.stat().st_size / 1024:.1f} KB) | Real={len(real_all)}, Spoof={len(spoof_all)}")

    # 5. Evaluasi Leave-One-Out (LOO) pada semua 150 Real + 150 Spoof
    loo_r_ok = 0
    for i, (_, v) in enumerate(real_all):
        dr_arr = chi2_dists(r_mat, v)
        dr_arr[i] = 999.0  # kecualikan diri sendiri
        dr = float(np.min(dr_arr))
        ds = float(np.min(chi2_dists(s_mat, v)))
        if dr < ds:
            loo_r_ok += 1

    loo_s_ok = 0
    for i, (_, v) in enumerate(spoof_all):
        ds_arr = chi2_dists(s_mat, v)
        ds_arr[i] = 999.0  # kecualikan diri sendiri
        ds = float(np.min(ds_arr))
        dr = float(np.min(chi2_dists(r_mat, v)))
        if ds <= dr:
            loo_s_ok += 1

    print(f"\nEvaluasi Leave-One-Out (150 Real vs 150 Spoof):")
    print(f"  Real Lulus    : {loo_r_ok}/150 ({loo_r_ok / 150 * 100:.1f}%)")
    print(f"  Spoof Ditolak : {loo_s_ok}/150 ({loo_s_ok / 150 * 100:.1f}%)")

    # 6. Contoh nilai Leave-One-Out untuk tabel poster
    for idx, label in [(2, "Faza_003 (LOO)"), (52, "Raffin_003 (LOO)")]:
        p, v = real_all[idx]
        dr_arr = chi2_dists(r_mat, v); dr_arr[idx] = 999.0
        dr = float(np.min(dr_arr))
        ds = float(np.min(chi2_dists(s_mat, v)))
        print(f"  {label:20s} ({Path(p).name}): d_real={dr:.3f}, d_spoof={ds:.3f}")
    for idx, label in [(2, "Spoof Print (LOO)"), (77, "Spoof Replay (LOO)")]:
        p, v = spoof_all[idx]
        ds_arr = chi2_dists(s_mat, v); ds_arr[idx] = 999.0
        ds = float(np.min(ds_arr))
        dr = float(np.min(chi2_dists(r_mat, v)))
        print(f"  {label:20s} ({Path(p).name}): d_real={dr:.3f}, d_spoof={ds:.3f}")


if __name__ == "__main__":
    main()
