import sys
import os
import math
import shutil
import hashlib
import traceback
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np
import pandas as pd
import cv2
import mediapipe as mp


# =========================================================
# 資源路徑（支援 PyInstaller）
# =========================================================
def resource_path(relative_path: str) -> str:
    base = getattr(sys, "_MEIPASS", str(Path(__file__).resolve().parent))
    return str(Path(base) / relative_path)

def materialize_model_to_output(output_dir: str) -> str:
    out_dir = Path(output_dir)
    model_dir = out_dir / "_mp_models"
    model_dir.mkdir(parents=True, exist_ok=True)

    model_name = "blaze_face_short_range.tflite"
    dst = model_dir / model_name
    if dst.exists() and dst.stat().st_size > 150 * 1024:
        return str(dst)

    src = Path(resource_path(f"assets/{model_name}"))
    if not src.exists():
        raise FileNotFoundError(f"找不到打包模型資源：{src}")

    shutil.copyfile(str(src), str(dst))
    return str(dst)


# =========================================================
# 參數（你可以之後再微調）
# =========================================================
IMAGE_PATTERNS = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp", "*.tif", "*.tiff")

DETECT_CFG = {
    "primary_min_score": 0.45,
    "fallback_min_score": 0.35,
    "nms_iou_thr": 0.60,
    "min_area_ratio_orig": 0.0015,
}

ORIENT_CFG = {
    "resize_max_side": 960,
    "min_det_score": 0.45,
    "min_vdy": 0.05,
    "max_side_ratio": 0.85,
    "max_eye_slope": 0.45,
}

POST_ORIENT_CFG = {
    "allowed_ks": (0, 1, 2, 3),
    "prefer_k0_bonus": 0.10,
    "min_margin_best_vs_second": 0.15,
    "min_gain_over_k0": 0.25,
}

CROP_CFG = {
    "pad_x_ratio": 0.36,
    "pad_top_ratio": 0.85,
    "pad_bottom_ratio": 0.90,
}

BORDER_RELAX = {
    "pad_x_mul": 1.05,
    "pad_top_mul": 1.05,
    "pad_bottom_mul": 1.05,
}

CROP_VALIDATE_CFG = {
    "resize_max_side": 640,
    "min_det_score": 0.50,
    "min_area_ratio": 0.05,
    "max_center_offset": 0.30,
    "relaxed_area_factor": 0.85,
}

REFINE_CFG = {
    "enable": True,
    "min_inner_score": 0.50,
    "fallback_inner_score": 0.35,
    "max_side": 960,
    "min_area_ratio_in_crop": 0.005,
    "center_weight": 0.9,
    "area_weight": 2.5,
}

OUTPUT_SIZE = 512
FORCE_512 = False
MAX_UPSCALE = 3.0

SQUARE_V_BIAS = 0.35
ALPHA_FEATHER_RATIO = 0.02

APPLY_DENOISE = False
DETAIL_ENHANCE = True
DETAIL_SIGMA_S = 10
DETAIL_SIGMA_R = 0.15
UNSHARP_AMOUNT = 0.9
UNSHARP_SIGMA = 1.0


# =========================================================
# 基礎工具
# =========================================================
def list_images(root_dir: str):
    root = Path(root_dir)
    paths = []
    for pat in IMAGE_PATTERNS:
        paths.extend(root.rglob(pat))
    return sorted({str(p) for p in paths})

def stable_image_key(path: str):
    p = str(Path(path).resolve())
    h = hashlib.md5(p.encode("utf-8")).hexdigest()[:10]
    stem = Path(path).stem
    return f"{stem}_{h}"

def imread_bgr_with_exif(path: str):
    try:
        from PIL import Image, ImageOps
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            im = im.convert("RGB")
            arr = np.asarray(im)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    except Exception:
        return cv2.imread(path, cv2.IMREAD_COLOR)

def rotate_frame_90(image, k):
    if k == 0:
        return image
    if k == 1:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if k == 2:
        return cv2.rotate(image, cv2.ROTATE_180)
    if k == 3:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError("k must be 0,1,2,3")

def resize_max_side(img_bgr, max_side):
    H, W = img_bgr.shape[:2]
    m = max(H, W)
    if m <= max_side:
        return img_bgr, 1.0
    scale = float(max_side) / float(m)
    newW = max(1, int(round(W * scale)))
    newH = max(1, int(round(H * scale)))
    out = cv2.resize(img_bgr, (newW, newH), interpolation=cv2.INTER_AREA)
    return out, scale

def bgr_to_mp_image(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = np.ascontiguousarray(rgb)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

def laplacian_sharpness(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# =========================================================
# FaceDetector
# =========================================================
def create_face_detector(model_path: str, min_detection_confidence=0.35):
    BaseOptions = mp.tasks.BaseOptions
    FaceDetector = mp.tasks.vision.FaceDetector
    FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
    RunningMode = mp.tasks.vision.RunningMode

    try:
        options = FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.IMAGE,
            min_detection_confidence=float(min_detection_confidence),
            min_suppression_threshold=0.3,
        )
    except TypeError:
        options = FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.IMAGE,
            min_detection_confidence=float(min_detection_confidence),
        )

    return FaceDetector.create_from_options(options)

def _det_score(det):
    cats = getattr(det, "categories", None)
    if cats and len(cats) > 0:
        s = getattr(cats[0], "score", None)
        if s is not None:
            return float(s)
    score = getattr(det, "score", None)
    if score is not None:
        try:
            return float(score[0])
        except Exception:
            pass
    return 0.0

def _bbox_xywh(det, W, H):
    bb = getattr(det, "bounding_box", None)
    if bb is None:
        return None
    ox = getattr(bb, "origin_x", None)
    oy = getattr(bb, "origin_y", None)
    bw = getattr(bb, "width", None)
    bh = getattr(bb, "height", None)
    if ox is None or oy is None or bw is None or bh is None:
        return None

    x = float(ox); y = float(oy); w = float(bw); h = float(bh)
    if 0.0 <= w <= 1.5 and 0.0 <= h <= 1.5:
        x *= W; y *= H; w *= W; h *= H
    return (x, y, w, h)

def _keypoints(det):
    kps = getattr(det, "keypoints", None)
    if kps is None:
        kps = getattr(det, "key_points", None)
    if not kps:
        return []
    out = []
    for kp in kps:
        x = getattr(kp, "x", None)
        y = getattr(kp, "y", None)
        if x is None or y is None:
            continue
        out.append((float(x), float(y)))
    return out

def _normalize_xy(x, y, W, H):
    if x > 1.5 or y > 1.5:
        return (x / (W + 1e-6), y / (H + 1e-6))
    return (x, y)

def _xywh_to_xyxy(b):
    x, y, w, h = b
    return (x, y, x + w, y + h)

def _iou_xywh(a, b):
    ax1, ay1, ax2, ay2 = _xywh_to_xyxy(a)
    bx1, by1, bx2, by2 = _xywh_to_xyxy(b)
    ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1); ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter + 1e-6
    return float(inter / denom)

def nms_dedup(dets, iou_thr=0.60):
    dets = sorted(dets, key=lambda d: float(d.get("det_score", 0.0)), reverse=True)
    kept = []
    for d in dets:
        bb = d["bbox_xywh"]
        ok = True
        for k in kept:
            if _iou_xywh(bb, k["bbox_xywh"]) >= float(iou_thr):
                ok = False
                break
        if ok:
            kept.append(d)
    return kept


# =========================================================
# Orientation metric（只用於方向判斷）
# =========================================================
def orientation_metric_from_det(det, W, H):
    kps = _keypoints(det)
    if len(kps) < 4:
        return None

    rx, ry = _normalize_xy(kps[0][0], kps[0][1], W, H)
    lx, ly = _normalize_xy(kps[1][0], kps[1][1], W, H)
    mx, my = _normalize_xy(kps[3][0], kps[3][1], W, H)

    eye_cx = 0.5 * (rx + lx)
    eye_cy = 0.5 * (ry + ly)
    vdx = float(mx - eye_cx)
    vdy = float(my - eye_cy)

    eye_dx = float(abs(lx - rx) + 1e-6)
    eye_dy = float(abs(ly - ry))
    eye_slope = float(eye_dy / eye_dx)

    if vdy < float(ORIENT_CFG["min_vdy"]):
        return None
    if abs(vdx) > float(ORIENT_CFG["max_side_ratio"]) * max(1e-6, vdy):
        return None
    if eye_slope > float(ORIENT_CFG["max_eye_slope"]):
        return None

    ds = float(_det_score(det))
    if ds < float(ORIENT_CFG["min_det_score"]):
        return None

    score = ds + 2.2 * vdy - 0.8 * abs(vdx) - 0.9 * eye_slope
    return {"score": float(score), "det_score": ds, "vdy": vdy, "vdx": vdx, "eye_slope": eye_slope}

def best_orientation_metric(face_detector, img_bgr, max_side=960):
    img_small, _ = resize_max_side(img_bgr, int(max_side))
    H, W = img_small.shape[:2]
    mp_img = bgr_to_mp_image(img_small)

    try:
        res = face_detector.detect(mp_img)
    except Exception:
        return None

    dets = getattr(res, "detections", None) or []
    best = None
    best_s = -1e9
    for det in dets:
        m = orientation_metric_from_det(det, W, H)
        if m is None:
            continue
        if m["score"] > best_s:
            best_s = m["score"]
            best = m
    return best


# =========================================================
# Face detection（raw）
# =========================================================
def detect_faces_raw(face_detector, img_bgr, min_score, max_side=960, min_area_ratio=0.0):
    H0, W0 = img_bgr.shape[:2]
    img_small, scale = resize_max_side(img_bgr, max_side)
    H, W = img_small.shape[:2]
    mp_img = bgr_to_mp_image(img_small)

    try:
        res = face_detector.detect(mp_img)
    except Exception:
        return []

    dets = getattr(res, "detections", None) or []
    inv = 1.0 / max(1e-6, float(scale))

    outs = []
    for det in dets:
        ds = float(_det_score(det))
        if ds < float(min_score):
            continue

        bb = _bbox_xywh(det, W, H)
        if bb is None:
            continue

        x, y, w, h = bb
        x0 = float(x * inv); y0 = float(y * inv)
        w0 = float(w * inv); h0 = float(h * inv)

        x0 = max(0.0, min(float(W0 - 1), x0))
        y0 = max(0.0, min(float(H0 - 1), y0))
        w0 = max(1.0, min(float(W0), w0))
        h0 = max(1.0, min(float(H0), h0))

        area_ratio = float((w0 * h0) / (W0 * H0 + 1e-6))
        if area_ratio < float(min_area_ratio):
            continue

        outs.append({
            "det_score": float(ds),
            "bbox_xywh": (x0, y0, w0, h0),
            "area_ratio": float(area_ratio),
        })

    outs = nms_dedup(outs, iou_thr=float(DETECT_CFG["nms_iou_thr"]))
    outs.sort(key=lambda d: (_xywh_to_xyxy(d["bbox_xywh"])[0], -d["area_ratio"]))
    return outs


# =========================================================
# Base rotation：0/90/270 選，偵測不到才試 180
# =========================================================
def choose_base_rotation(face_detector, img_bgr):
    tried = []
    for min_score, weak_flag in [(DETECT_CFG["primary_min_score"], False), (DETECT_CFG["fallback_min_score"], True)]:
        best = None
        for k in (0, 1, 3):
            r = rotate_frame_90(img_bgr, k)
            dets = detect_faces_raw(
                face_detector, r,
                min_score=float(min_score),
                max_side=960,
                min_area_ratio=float(DETECT_CFG["min_area_ratio_orig"]),
            )
            n = len(dets)
            sum_score = float(sum(d["det_score"] for d in dets)) if dets else 0.0
            sum_area = float(sum(d["area_ratio"] for d in dets)) if dets else 0.0
            bias = 0.25 if k == 0 else 0.0
            metric = 100.0 * n + 10.0 * sum_score + 3.0 * sum_area + bias

            tried.append((k, weak_flag, n, sum_score))
            cand = {"k": k, "dets": dets, "metric": metric, "weak_detect": weak_flag}
            if best is None or cand["metric"] > best["metric"]:
                best = cand

        if best is not None and best["dets"]:
            return best["k"], best["dets"], {"status": "ok", "weak_detect": best["weak_detect"], "tried": tried}

    for min_score, weak_flag in [(DETECT_CFG["primary_min_score"], False), (DETECT_CFG["fallback_min_score"], True)]:
        r = rotate_frame_90(img_bgr, 2)
        dets = detect_faces_raw(
            face_detector, r,
            min_score=float(min_score),
            max_side=960,
            min_area_ratio=float(DETECT_CFG["min_area_ratio_orig"]),
        )
        if dets:
            return 2, dets, {"status": "fallback_180", "weak_detect": weak_flag, "tried": tried}

    return 0, [], {"status": "no_face", "weak_detect": False, "tried": tried}


# =========================================================
# Crop：把 rect 推回影像內（避免 padding 條紋）
# =========================================================
def fit_rect_within_image(rx1, ry1, rx2, ry2, W, H):
    w = rx2 - rx1
    h = ry2 - ry1

    if w >= W:
        rx1, rx2 = 0, W
    else:
        if rx1 < 0:
            shift = -rx1
            rx1 += shift; rx2 += shift
        if rx2 > W:
            shift = rx2 - W
            rx1 -= shift; rx2 -= shift
        rx1 = max(0, rx1); rx2 = min(W, rx2)

    if h >= H:
        ry1, ry2 = 0, H
    else:
        if ry1 < 0:
            shift = -ry1
            ry1 += shift; ry2 += shift
        if ry2 > H:
            shift = ry2 - H
            ry1 -= shift; ry2 -= shift
        ry1 = max(0, ry1); ry2 = min(H, ry2)

    return int(rx1), int(ry1), int(rx2), int(ry2)

def crop_head_from_bbox(img_bgr, bbox_xywh):
    H, W = img_bgr.shape[:2]
    x, y, w, h = bbox_xywh

    pad_x = float(CROP_CFG["pad_x_ratio"]) * float(BORDER_RELAX["pad_x_mul"]) * w
    pad_top = float(CROP_CFG["pad_top_ratio"]) * float(BORDER_RELAX["pad_top_mul"]) * h
    pad_bottom = float(CROP_CFG["pad_bottom_ratio"]) * float(BORDER_RELAX["pad_bottom_mul"]) * h

    x1 = x; y1 = y; x2 = x + w; y2 = y + h
    rx1 = int(math.floor(x1 - pad_x))
    rx2 = int(math.ceil(x2 + pad_x))
    ry1 = int(math.floor(y1 - pad_top))
    ry2 = int(math.ceil(y2 + pad_bottom))

    rx1, ry1, rx2, ry2 = fit_rect_within_image(rx1, ry1, rx2, ry2, W, H)
    if rx2 <= rx1 or ry2 <= ry1:
        return None, {"reason": "invalid_crop_rect"}

    crop = img_bgr[ry1:ry2, rx1:rx2]
    if crop.size == 0:
        return None, {"reason": "empty_crop"}

    return crop, {"reason": "ok", "rect": (rx1, ry1, rx2, ry2)}


# =========================================================
# Crop 後方向修正（保守）
# =========================================================
def decide_rotation_after_crop(face_detector, crop_bgr):
    cands = []
    for k in POST_ORIENT_CFG["allowed_ks"]:
        r = rotate_frame_90(crop_bgr, int(k))
        m = best_orientation_metric(face_detector, r, max_side=int(ORIENT_CFG["resize_max_side"]))
        if m is None:
            continue
        s = float(m["score"])
        if int(k) == 0:
            s += float(POST_ORIENT_CFG["prefer_k0_bonus"])
        cands.append({"k": int(k), "score": float(s), "raw": m})

    if not cands:
        return crop_bgr, {"reason": "no_orient_metric"}

    cands.sort(key=lambda d: d["score"], reverse=True)
    best = cands[0]
    second = cands[1] if len(cands) > 1 else None
    k0 = next((c for c in cands if c["k"] == 0), None)

    if best["k"] == 0:
        return crop_bgr, {"reason": "keep0", "best": best, "second": second}

    if second is not None and (best["score"] - second["score"]) < float(POST_ORIENT_CFG["min_margin_best_vs_second"]):
        return crop_bgr, {"reason": "low_margin_keep0", "best": best, "second": second, "k0": k0}

    if k0 is not None and (best["score"] - k0["score"]) < float(POST_ORIENT_CFG["min_gain_over_k0"]):
        return crop_bgr, {"reason": "low_gain_over_k0_keep0", "best": best, "second": second, "k0": k0}

    return rotate_frame_90(crop_bgr, best["k"]), {"reason": "rotated", "best": best, "second": second, "k0": k0}


# =========================================================
# Crop 後驗證：score/area/center
# =========================================================
def validate_crop_contains_face(face_detector, crop_bgr, cfg):
    img_small, _ = resize_max_side(crop_bgr, int(cfg["resize_max_side"]))
    H, W = img_small.shape[:2]
    mp_img = bgr_to_mp_image(img_small)

    try:
        res = face_detector.detect(mp_img)
    except Exception:
        return False, {"reason": "detect_failed"}

    dets = getattr(res, "detections", None) or []
    if not dets:
        return False, {"reason": "no_face_in_crop"}

    min_ds = float(cfg["min_det_score"])
    min_area = float(cfg["min_area_ratio"])
    max_off = float(cfg["max_center_offset"])
    relaxed_factor = float(cfg.get("relaxed_area_factor", 0.85))

    best_any = None
    best_pass = None

    for det in dets:
        ds = float(_det_score(det))
        bb = _bbox_xywh(det, W, H)
        if bb is None:
            continue
        x, y, w, h = bb
        area = float((w * h) / (W * H + 1e-6))

        cx = float((x + 0.5 * w) / (W + 1e-6))
        cy = float((y + 0.5 * h) / (H + 1e-6))
        off = float(max(abs(cx - 0.5), abs(cy - 0.5)))

        cand = {"det_score": ds, "area_ratio": area, "center_off": off}

        if best_any is None or ds > best_any["det_score"]:
            best_any = cand

        if (ds >= min_ds) and (area >= min_area) and (off <= max_off):
            if best_pass is None:
                best_pass = cand
            else:
                s = ds + 2.0 * area - 0.5 * off
                sb = best_pass["det_score"] + 2.0 * best_pass["area_ratio"] - 0.5 * best_pass["center_off"]
                if s > sb:
                    best_pass = cand

    if best_pass is not None:
        return True, {"reason": "ok", **best_pass}

    if best_any is None:
        return False, {"reason": "crop_validation_failed"}

    if (best_any["det_score"] >= min_ds) and (best_any["center_off"] <= max_off) and (best_any["area_ratio"] >= relaxed_factor * min_area):
        return True, {"reason": "ok_relaxed_area", **best_any}

    if best_any["det_score"] < min_ds:
        return False, {"reason": "low_det_score_in_crop", **best_any}
    if best_any["area_ratio"] < min_area:
        return False, {"reason": "face_too_small_in_crop", **best_any}
    if best_any["center_off"] > max_off:
        return False, {"reason": "face_offcenter_in_crop", **best_any}

    return False, {"reason": "crop_validation_failed", **best_any}


# =========================================================
# Refinement：face_too_small_in_crop 時用 inner bbox 再 recrop
# =========================================================
def refine_crop_by_inner_face(face_detector, crop_bgr):
    H, W = crop_bgr.shape[:2]

    def pick_best(dets):
        best = None
        best_s = -1e9
        for d in dets:
            x, y, w, h = d["bbox_xywh"]
            area_ratio = float((w * h) / (W * H + 1e-6))
            if area_ratio < float(REFINE_CFG["min_area_ratio_in_crop"]):
                continue
            cx = float((x + 0.5 * w) / (W + 1e-6))
            cy = float((y + 0.5 * h) / (H + 1e-6))
            off = float(max(abs(cx - 0.5), abs(cy - 0.5)))
            s = float(d["det_score"]) + float(REFINE_CFG["area_weight"]) * area_ratio - float(REFINE_CFG["center_weight"]) * off
            if s > best_s:
                best_s = s
                best = {**d, "inner_area_ratio": area_ratio, "inner_center_off": off, "rank": s}
        return best

    dets = detect_faces_raw(
        face_detector, crop_bgr,
        min_score=float(REFINE_CFG["min_inner_score"]),
        max_side=int(REFINE_CFG["max_side"]),
        min_area_ratio=float(REFINE_CFG["min_area_ratio_in_crop"]),
    )
    best = pick_best(dets)

    if best is None:
        dets2 = detect_faces_raw(
            face_detector, crop_bgr,
            min_score=float(REFINE_CFG["fallback_inner_score"]),
            max_side=int(REFINE_CFG["max_side"]),
            min_area_ratio=float(REFINE_CFG["min_area_ratio_in_crop"]),
        )
        best = pick_best(dets2)

    if best is None:
        return None, {"refined": False, "reason": "no_inner_face"}

    refined, cdbg = crop_head_from_bbox(crop_bgr, best["bbox_xywh"])
    if refined is None:
        return None, {"refined": False, "reason": "recrop_failed"}

    dbg = {
        "refined": True,
        "reason": "ok",
        "inner_det_score": float(best["det_score"]),
        "inner_area_ratio": float(best["inner_area_ratio"]),
        "inner_center_off": float(best["inner_center_off"]),
        "inner_bbox_xywh": tuple(float(v) for v in best["bbox_xywh"]),
        "recrop_rect": cdbg.get("rect", None),
    }
    return refined, dbg


# =========================================================
# 正方形（裁切，避免 padding 條紋）
# =========================================================
def square_crop_by_cut(img_bgr, v_bias=0.35):
    h, w = img_bgr.shape[:2]
    if h == w:
        return img_bgr, {"mode": "none", "x0": 0, "y0": 0, "side": h}

    if h > w:
        extra = h - w
        y0 = int(round(extra * float(v_bias)))
        y0 = max(0, min(extra, y0))
        out = img_bgr[y0:y0 + w, :]
        return out, {"mode": "cut_h", "x0": 0, "y0": y0, "side": w}

    extra = w - h
    x0 = extra // 2
    out = img_bgr[:, x0:x0 + h]
    return out, {"mode": "cut_w", "x0": x0, "y0": 0, "side": h}


# =========================================================
# 放大 + 清晰度提升
# =========================================================
def upscale_target_size(side, out_size, force_512, max_upscale):
    if force_512:
        return int(out_size)
    cap = int(round(float(side) * float(max_upscale)))
    return int(min(out_size, max(side, cap)))

def upscale_and_enhance(img_bgr, target_size,
                        denoise=False,
                        use_detail=True,
                        detail_sigma_s=10,
                        detail_sigma_r=0.15,
                        unsharp_amount=0.9,
                        unsharp_sigma=1.0):
    h, w = img_bgr.shape[:2]
    if (h != target_size) or (w != target_size):
        interp = cv2.INTER_LANCZOS4 if target_size > h else cv2.INTER_AREA
        img_bgr = cv2.resize(img_bgr, (target_size, target_size), interpolation=interp)

    if denoise:
        img_bgr = cv2.fastNlMeansDenoisingColored(img_bgr, None, 3, 3, 7, 21)

    if use_detail and hasattr(cv2, "detailEnhance"):
        img_bgr = cv2.detailEnhance(img_bgr, sigma_s=float(detail_sigma_s), sigma_r=float(detail_sigma_r))

    blur = cv2.GaussianBlur(img_bgr, (0, 0), float(unsharp_sigma))
    out = cv2.addWeighted(img_bgr, 1.0 + float(unsharp_amount), blur, -float(unsharp_amount), 0)
    return out


# =========================================================
# 圓形 mask（輸出 BGRA）
# =========================================================
def circularize_bgr(img_bgr, feather_ratio=0.02):
    h, w = img_bgr.shape[:2]
    side = min(h, w)
    cx, cy = w // 2, h // 2
    r = side // 2

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (cx, cy), r, 255, thickness=-1, lineType=cv2.LINE_AA)

    fr = float(feather_ratio)
    if fr > 0:
        k = int(round(side * fr))
        k = max(3, k)
        if k % 2 == 0:
            k += 1
        mask = cv2.GaussianBlur(mask, (k, k), 0)

    bgra = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = mask
    return bgra


# =========================================================
# Pipeline 主流程（被 GUI 呼叫）
# =========================================================
def run_pipeline(input_dir: str, output_dir: str, model_path: str):
    out_root = Path(output_dir)
    crops_dir = out_root / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    crop_manifest_csv = out_root / "crop_manifest.csv"
    multi_face_csv = out_root / "multi_face_images.csv"
    no_face_csv = out_root / "no_face_images.csv"

    face_detector = create_face_detector(model_path, min_detection_confidence=float(DETECT_CFG["fallback_min_score"]))

    image_paths = list_images(input_dir)

    crop_rows = []
    multi_rows = []
    no_face_rows = []

    try:
        for img_idx, img_path in enumerate(image_paths, start=1):
            img_name = Path(img_path).name
            img_bgr = imread_bgr_with_exif(img_path)
            if img_bgr is None:
                no_face_rows.append({"image_name": img_name, "image_path": img_path, "reason": "imread_failed"})
                continue

            base_k, dets, base_dbg = choose_base_rotation(face_detector, img_bgr)
            img_base = rotate_frame_90(img_bgr, int(base_k))

            if not dets:
                no_face_rows.append({
                    "image_name": img_name,
                    "image_path": img_path,
                    "reason": "no_face_detected",
                    "base_rotation_k": int(base_k),
                    "base_status": base_dbg.get("status", ""),
                    "weak_detect": bool(base_dbg.get("weak_detect", False)),
                })
                continue

            num_detected = int(len(dets))
            if num_detected > 1:
                multi_rows.append({
                    "image_name": img_name,
                    "image_path": img_path,
                    "num_faces_detected": num_detected,
                    "base_rotation_k": int(base_k),
                })

            base = stable_image_key(img_path)
            saved = 0

            for face_i, d in enumerate(dets, start=1):
                bbox = d["bbox_xywh"]

                crop_bgr, crop_dbg = crop_head_from_bbox(img_base, bbox)
                if crop_bgr is None:
                    crop_rows.append({
                        "image_name": img_name,
                        "image_path": img_path,
                        "base_rotation_k": int(base_k),
                        "base_status": base_dbg.get("status", ""),
                        "weak_detect": bool(base_dbg.get("weak_detect", False)),
                        "num_faces_detected": num_detected,
                        "face_idx": int(face_i),
                        "status": "fail",
                        "reason": crop_dbg.get("reason", "unknown"),
                        "out_file": "",
                        "det_score": float(d.get("det_score", 0.0)),
                    })
                    continue

                crop_upright, rot_dbg = decide_rotation_after_crop(face_detector, crop_bgr)
                ok2, vdbg = validate_crop_contains_face(face_detector, crop_upright, CROP_VALIDATE_CFG)

                refine_dbg = {"refined": False, "reason": ""}
                if (not ok2) and REFINE_CFG["enable"] and vdbg.get("reason") == "face_too_small_in_crop":
                    refined, refine_dbg = refine_crop_by_inner_face(face_detector, crop_upright)
                    if refined is not None:
                        refined2, rot_dbg2 = decide_rotation_after_crop(face_detector, refined)
                        ok3, vdbg3 = validate_crop_contains_face(face_detector, refined2, CROP_VALIDATE_CFG)
                        if ok3:
                            crop_upright = refined2
                            rot_dbg = rot_dbg2
                            ok2, vdbg = ok3, vdbg3

                if not ok2:
                    crop_rows.append({
                        "image_name": img_name,
                        "image_path": img_path,
                        "base_rotation_k": int(base_k),
                        "base_status": base_dbg.get("status", ""),
                        "weak_detect": bool(base_dbg.get("weak_detect", False)),
                        "num_faces_detected": num_detected,
                        "face_idx": int(face_i),
                        "status": "rejected",
                        "reason": vdbg.get("reason", "crop_validation_failed"),
                        "out_file": "",
                        "det_score": float(d.get("det_score", 0.0)),
                        "crop_rect": str(crop_dbg.get("rect", "")),
                        "post_orient_reason": rot_dbg.get("reason", ""),
                        "crop_val_det_score": float(vdbg.get("det_score", 0.0)) if "det_score" in vdbg else None,
                        "crop_val_area_ratio": float(vdbg.get("area_ratio", 0.0)) if "area_ratio" in vdbg else None,
                        "crop_val_center_off": float(vdbg.get("center_off", 0.0)) if "center_off" in vdbg else None,
                        "refined": bool(refine_dbg.get("refined", False)),
                        "refine_reason": str(refine_dbg.get("reason", "")),
                    })
                    continue

                crop_sq, sq_dbg = square_crop_by_cut(crop_upright, v_bias=float(SQUARE_V_BIAS))
                side = int(crop_sq.shape[0])

                target = upscale_target_size(
                    side=side,
                    out_size=int(OUTPUT_SIZE),
                    force_512=bool(FORCE_512),
                    max_upscale=float(MAX_UPSCALE),
                )

                sharp_before = laplacian_sharpness(crop_sq)
                crop_sq2 = upscale_and_enhance(
                    crop_sq,
                    target_size=int(target),
                    denoise=bool(APPLY_DENOISE),
                    use_detail=bool(DETAIL_ENHANCE),
                    detail_sigma_s=float(DETAIL_SIGMA_S),
                    detail_sigma_r=float(DETAIL_SIGMA_R),
                    unsharp_amount=float(UNSHARP_AMOUNT),
                    unsharp_sigma=float(UNSHARP_SIGMA),
                )
                sharp_after = laplacian_sharpness(crop_sq2)

                out_bgra = circularize_bgr(crop_sq2, feather_ratio=float(ALPHA_FEATHER_RATIO))

                out_name = f"{base}_p{face_i:02d}.png"
                out_path = crops_dir / out_name
                ok_save = bool(cv2.imwrite(str(out_path), out_bgra))

                saved += 1 if ok_save else 0

                crop_rows.append({
                    "image_name": img_name,
                    "image_path": img_path,
                    "base_rotation_k": int(base_k),
                    "base_status": base_dbg.get("status", ""),
                    "weak_detect": bool(base_dbg.get("weak_detect", False)),
                    "num_faces_detected": num_detected,
                    "face_idx": int(face_i),
                    "status": "ok" if ok_save else "write_failed",
                    "reason": vdbg.get("reason", "ok"),
                    "out_file": f"crops/{out_name}" if ok_save else "",
                    "det_score": float(d.get("det_score", 0.0)),
                    "crop_rect": str(crop_dbg.get("rect", "")),
                    "post_orient_reason": rot_dbg.get("reason", ""),
                    "sq_mode": sq_dbg.get("mode", ""),
                    "sq_x0": int(sq_dbg.get("x0", 0)),
                    "sq_y0": int(sq_dbg.get("y0", 0)),
                    "crop_val_det_score": float(vdbg.get("det_score", 0.0)),
                    "crop_val_area_ratio": float(vdbg.get("area_ratio", 0.0)),
                    "crop_val_center_off": float(vdbg.get("center_off", 0.0)),
                    "out_size": int(target),
                    "upscale_ratio": float(target) / float(max(1, side)),
                    "sharp_before": float(sharp_before),
                    "sharp_after": float(sharp_after),
                    "refined": bool(refine_dbg.get("refined", False)),
                    "refine_reason": str(refine_dbg.get("reason", "")),
                })

            if num_detected > 1 and multi_rows:
                multi_rows[-1]["num_faces_saved"] = int(saved)

    finally:
        try:
            face_detector.close()
        except Exception:
            pass

    if crop_rows:
        pd.DataFrame(crop_rows).to_csv(str(crop_manifest_csv), index=False, encoding="utf-8-sig")
    if multi_rows:
        pd.DataFrame(multi_rows).drop_duplicates(subset=["image_path"]).to_csv(str(multi_face_csv), index=False, encoding="utf-8-sig")
    if no_face_rows:
        pd.DataFrame(no_face_rows).to_csv(str(no_face_csv), index=False, encoding="utf-8-sig")


# =========================================================
# GUI 入口
# =========================================================
def gui_main():
    root = tk.Tk()
    root.withdraw()

    messagebox.showinfo("Face Cropper", "請先選擇輸入資料夾（包含圖片）")
    input_dir = filedialog.askdirectory(title="選擇輸入資料夾")
    if not input_dir:
        messagebox.showwarning("Face Cropper", "未選擇輸入資料夾，已取消。")
        return

    messagebox.showinfo("Face Cropper", "請選擇輸出資料夾（裁切結果與 CSV 會輸出到此）")
    output_dir = filedialog.askdirectory(title="選擇輸出資料夾")
    if not output_dir:
        messagebox.showwarning("Face Cropper", "未選擇輸出資料夾，已取消。")
        return

    try:
        model_path = materialize_model_to_output(output_dir)
        run_pipeline(input_dir, output_dir, model_path)
        messagebox.showinfo("Face Cropper", "完成。")
    except Exception as e:
        err = "".join(traceback.format_exception(type(e), e, e.__traceback__))
        messagebox.showerror("Face Cropper", f"執行失敗：\n{e}\n\n詳細：\n{err}")

if __name__ == "__main__":
    gui_main()
