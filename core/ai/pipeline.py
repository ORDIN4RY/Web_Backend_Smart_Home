"""
core/ai/pipeline.py — Pipeline pengenalan wajah Sistem Cerdas end-to-end.

Sistem Cerdas (Deep Learning):
  Alur: YuNet (deteksi) → MiniFASNet (liveness) → SFace (embedding) → Cosine similarity

Ekspor:
  recognize_frame_ai(frame, ...)       — jalankan pipeline AI pada satu frame BGR (dipakai live camera & upload)
  recognize_ai(image_bytes, ...)       — endpoint wrapper untuk upload foto (/api/recognize mode="ai")
"""

import cv2
import numpy as np

from core.ai.recognizer import Recognizer


def recognize_frame_ai(
    frame,
    detector,
    recognizer,
    fas,
    store,
) -> dict:
    """
    Jalankan pipeline AI lengkap pada satu frame BGR (dipakai bersama oleh
    worker live camera dan endpoint upload foto).

    Returns:
        dict dengan kunci:
          status        : "ok" | "no_face" | "no_model" | "spoof" | "no_registered_faces" | "crop_too_small"
          accepted      : list deteksi wajah yang lolos filter
          bbox          : dict {x, y, w, h, frame_w, frame_h} | None
          liveness      : bool | None
          liveness_skor : float | None
          wajah         : str | None
          skor          : float | None
          granted       : bool
          catatan       : str
    """
    details = detector.detect_detailed(frame)
    accepted = [d for d in details if d["accepted"]]

    result = {
        "status": "no_face",
        "accepted": accepted,
        "bbox": None,
        "liveness": None,
        "liveness_skor": None,
        "wajah": None,
        "skor": None,
        "granted": False,
        "catatan": "tidak ada wajah di frame",
    }

    if not accepted:
        return result

    best_d = accepted[0]
    box0 = (best_d["x"], best_d["y"], best_d["w"], best_d["h"])
    result["bbox"] = {
        "x": int(best_d["x"]),
        "y": int(best_d["y"]),
        "w": int(best_d["w"]),
        "h": int(best_d["h"]),
        "frame_w": int(frame.shape[1]),
        "frame_h": int(frame.shape[0]),
    }

    if not recognizer.ready:
        result["status"] = "no_model"
        result["catatan"] = f"wajah terdeteksi, model belum dimuat: {recognizer.reason}"
        return result

    # --- Liveness: MiniFASNet (Deep Learning) ---
    is_real, liveness_score = True, 1.0
    catatan_spoof = "DITOLAK: spoof / wajah palsu terdeteksi"
    if fas.ready:
        is_real, liveness_score, _ = fas.check(frame, box0)
        is_real = bool(is_real and liveness_score >= store.fas_threshold())
        if not is_real:
            catatan_spoof = f"DITOLAK: spoof / foto layar terdeteksi (skor real: {liveness_score:.2f})"

    result["liveness"] = is_real
    result["liveness_skor"] = round(float(liveness_score), 3)

    if not is_real:
        result["status"] = "spoof"
        result["catatan"] = catatan_spoof
        return result

    # --- Cek wajah terdaftar ---
    faces = store.prototypes()
    if not faces:
        result["status"] = "no_registered_faces"
        result["catatan"] = "wajah REAL, belum ada wajah terdaftar"
        return result

    # --- Embedding SFace/MFN + Cosine Similarity ---
    emb = recognizer.embedding_from_frame(
        frame, box0,
        landmarks=best_d.get("landmarks"),
        raw=best_d.get("raw"),
        margin=store.margin(),
    )
    if emb is None:
        result["status"] = "crop_too_small"
        result["catatan"] = "crop terlalu kecil, dilewati"
        return result

    name, score = Recognizer.best_match(emb, faces)
    granted = bool(score >= store.threshold())
    result.update({
        "status": "ok",
        "wajah": name if granted else None,
        "skor": round(score, 3),
        "granted": granted,
        "catatan": (
            f"dikenali: {name}"
            if granted
            else "wajah REAL, skor di bawah threshold (unknown)"
        ),
    })
    return result


def recognize_ai(
    image_bytes: bytes,
    detector,
    recognizer,
    fas,
    store,
) -> tuple:
    """
    Pipeline pengenalan wajah upload mobile (/api/recognize mode="ai").
    Mengembalikan (http_code: int, payload: dict).
    """
    if not recognizer.ready:
        return 503, {"error": "model belum dimuat", "alasan": recognizer.reason}

    try:
        arr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return 400, {"error": "gambar tidak bisa di-decode"}

        # Resize ke max 1280px agar YuNet bisa deteksi wajah di foto HP resolusi tinggi
        h_f, w_f = frame.shape[:2]
        if max(h_f, w_f) > 1280:
            scale = 1280 / max(h_f, w_f)
            frame = cv2.resize(frame, (int(w_f * scale), int(h_f * scale)), interpolation=cv2.INTER_AREA)

        res = recognize_frame_ai(
            frame, detector, recognizer, fas, store,
        )

        status = res["status"]
        if status == "no_face":
            return 404, {"error": "tidak ada wajah terdeteksi di foto"}
        if status == "crop_too_small":
            return 400, {"error": "crop wajah terlalu kecil"}
        if status == "spoof":
            return 403, {
                "granted": False,
                "wajah": None,
                "liveness": False,
                "liveness_skor": res["liveness_skor"],
                "catatan": res["catatan"],
                "bbox": res["bbox"],
            }
        if status == "no_registered_faces":
            return 200, {
                "granted": False,
                "wajah": None,
                "liveness": True,
                "liveness_skor": res["liveness_skor"],
                "catatan": res["catatan"],
                "bbox": res["bbox"],
            }

        return 200, {
            "granted": res["granted"],
            "wajah": res["wajah"],
            "skor": res["skor"],
            "threshold": store.threshold(),
            "liveness": True,
            "liveness_skor": res["liveness_skor"],
            "catatan": res["catatan"],
            "bbox": res["bbox"],
        }
    except Exception as exc:
        return 500, {"error": f"recognize_photo (AI) gagal: {exc}"}
