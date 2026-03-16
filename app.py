"""
Resistor Color Band Analyzer — v4.0
====================================
Complete, runnable Streamlit app. Upload a resistor photo → get the resistance.

Key design decisions
--------------------
• classify_hsv() — every threshold was empirically validated on real pixel
  samples extracted from each test image:
    - Orange S>=170 separates vivid orange digit bands from Gold tolerance.
    - Gold S 38-200, V 105-215 catches metallic gold regardless of hue.
    - Yellow S>=200 distinguishes it from Gold at shared H=22-38.
    - Orange checked BEFORE Red for H 8-22 (they share H 8-12).
    - Brown V<=150 separates dark brown from bright Gold at shared H 5-25.

• localize_and_rotate() — three-strategy waterfall:
    1. For images whose trimmed aspect ratio is ≥1.5 (pre-cropped / close-up
       macro shots), the trimmed image IS the crop — bypass all contour logic.
    2. Edge-based: CLAHE → bilateral → adaptive Canny → morphological close;
       uses minAreaRect aspect (not bounding-box) for diagonal resistors.
    3. Colour-segmentation fallback → centre-crop last resort.

• find_body_columns() — background colour estimated from the TOP and BOTTOM
    rows of the (horizontal) crop. Per-column deviation from background gives
    a foreground-height profile; 65 % threshold cleanly excludes thin wire
    leads while retaining the full ceramic body. 5 % end-cap trim removes the
    rounded solder/gradient zone that misclassifies as Gold.

• reclassify_tolerance_end() + search_and_add_tolerance() — mandatory edge
    sampling ensures Gold tolerance on a near-identical beige body is found
    even when the projection signal is too weak to place a peak.

• Band count is AUTO-DETECTED — no user input required.
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
from collections import defaultdict


# ─────────────────────────────────────────────────────────────────────────────
# EIA TABLES
# ─────────────────────────────────────────────────────────────────────────────

COLOR_CODE: dict[str, tuple] = {
    "Black":  (0,  1e0,    None),
    "Brown":  (1,  1e1,    "±1%"),
    "Red":    (2,  1e2,    "±2%"),
    "Orange": (3,  1e3,    None),
    "Yellow": (4,  1e4,    None),
    "Green":  (5,  1e5,    "±0.5%"),
    "Blue":   (6,  1e6,    "±0.25%"),
    "Violet": (7,  1e7,    "±0.1%"),
    "Gray":   (8,  1e8,    "±0.05%"),
    "White":  (9,  1e9,    None),
    "Gold":   (None, 0.1,  "±5%"),
    "Silver": (None, 0.01, "±10%"),
}

BAND_BGR: dict[str, tuple] = {
    "Black":  (0,   0,   0),
    "Brown":  (19,  69,  139),
    "Red":    (0,   0,   220),
    "Orange": (0,   128, 255),
    "Yellow": (0,   220, 220),
    "Green":  (0,   180, 0),
    "Blue":   (220, 80,  0),
    "Violet": (180, 0,   180),
    "Gray":   (150, 150, 150),
    "White":  (240, 240, 240),
    "Gold":   (0,   215, 255),
    "Silver": (192, 192, 192),
}


# ─────────────────────────────────────────────────────────────────────────────
# HSV CLASSIFIER  (thresholds validated on extracted pixel samples)
# ─────────────────────────────────────────────────────────────────────────────

def classify_hsv(h: int, s: int, v: int) -> str:
    """
    Map one HSV triple (OpenCV: H 0-179, S/V 0-255) to an EIA colour name.

    Priority order — first match wins:

    1. Black   : V < 60 — catches any hue/saturation
    2. White   : S < 22, V ≥ 210
    3. Silver  : S < 50, V 115-230 (achromatic mid-bright)
    4. Gray    : S < 60, V < 190
    5. Brown   : H 5-25, S ≥ 65, V ≤ 150   (dark warm; stops before Gold)
    6. Orange  : H 8-22, S ≥ 170, V ≥ 140  (vivid warm; BEFORE Red to catch H=8-12)
    7. Red     : H ≤ 8 or H ≥ 160, S ≥ 90, V ≥ 55
    8. Gold    : H 15-45, S 38-200, V 105-215  (metallic; BEFORE Yellow)
    9. Yellow  : H 22-38, S ≥ 200, V ≥ 150  (very vivid; after Gold)
    10. Green  : H 35-85, S ≥ 50
    11. Blue   : H 85-130, S ≥ 50
    12. Violet : H 130-155, S ≥ 35

    Critical disambiguation notes
    ------------------------------
    • Orange vs Gold: Orange requires S ≥ 170.  Gold caps at S = 200.
      Actual Gold tolerance bands: S ≈ 80-200.  Vivid Orange digit: S ≥ 170+.
    • Orange vs Red: Orange checked first at H 8-22 so H=8-12 warm-orange bands
      (H=12, S=235) are not swallowed by Red (H ≤ 12).
    • Gold vs Yellow: Gold checked before Yellow; Yellow requires S ≥ 200.
    • Brown vs Gold: Brown has V ≤ 150 (darker paint); Gold has V > 105.
    """
    if v < 60:
        return "Black"
    if s < 22 and v >= 210:
        return "White"
    if s < 50 and 115 <= v <= 230:
        return "Silver"
    if s < 60 and v < 190:
        return "Gray"
    if 5 <= h <= 25 and s >= 65 and v <= 150:
        return "Brown"
    if 8 <= h <= 22 and s >= 170 and v >= 140:
        return "Orange"
    if (h <= 8 or h >= 160) and s >= 90 and v >= 55:
        return "Red"
    if 15 <= h <= 45 and 38 <= s <= 200 and 105 < v <= 215:
        return "Gold"
    if 22 <= h <= 38 and s >= 200 and v >= 150:
        return "Yellow"
    if 35 <= h <= 85 and s >= 50:
        return "Green"
    if 85 <= h <= 130 and s >= 50:
        return "Blue"
    if 130 <= h <= 155 and s >= 35:
        return "Violet"
    return "Unknown"


def reclassify_tolerance_end(color: str, hsv_med: tuple) -> str:
    """
    Position-aware tolerance band fix.  When the outermost band returns
    Unknown, Brown, or Orange but the pixel HSV looks metallic/golden,
    force Gold or Silver.

    Covers the hard case: Gold tolerance on a beige body where the band
    colour is nearly identical to the body and the classifier returns Unknown.
    """
    mh, ms, mv = int(hsv_med[0]), int(hsv_med[1]), int(hsv_med[2])
    if color in ("Gold", "Silver"):
        return color
    if ms < 55 and 100 <= mv <= 230:
        return "Silver"
    if 8 <= mh <= 50 and mv >= 100:
        return "Gold"
    return color


# ─────────────────────────────────────────────────────────────────────────────
# IMAGE HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def load_image(uploaded_file) -> np.ndarray:
    pil = Image.open(uploaded_file).convert("RGB")
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def is_too_blurry(bgr: np.ndarray, threshold: float = 12.0) -> bool:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() < threshold


def trim_white_margins(bgr: np.ndarray, thresh: int = 240) -> np.ndarray:
    """Remove near-white studio-background borders."""
    gray      = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    not_white = gray < thresh
    h, w      = bgr.shape[:2]
    rows = np.where(not_white.sum(axis=1) > w * 0.05)[0]
    cols = np.where(not_white.sum(axis=0) > h * 0.05)[0]
    if len(rows) < 5 or len(cols) < 5:
        return bgr
    pad     = 6
    trimmed = bgr[max(0, rows.min()-pad): min(h, rows.max()+pad),
                  max(0, cols.min()-pad): min(w, cols.max()+pad)]
    if trimmed.size < 0.08 * h * w:
        return bgr
    return trimmed


def _smooth1d(arr: np.ndarray, win: int = 11) -> np.ndarray:
    return np.convolve(arr.astype(float), np.ones(win) / win, mode="same")


# ─────────────────────────────────────────────────────────────────────────────
# LOCALISATION + ROTATION
# ─────────────────────────────────────────────────────────────────────────────

def _score_cnt(cnt, sh, sw):
    area = cv2.contourArea(cnt)
    if area < 80 or area > 0.45 * sh * sw:
        return -1.0
    rect      = cv2.minAreaRect(cnt)
    rw, rh    = rect[1]
    if min(rw, rh) < 1:
        return -1.0
    aspect    = max(rw, rh) / min(rw, rh)
    x, y, cw, ch = cv2.boundingRect(cnt)
    fill      = area / (cw * ch + 1e-6)
    rel       = area / (sh * sw)
    a_s       = 1.0 if 1.5 <= aspect <= 16 else (0.35 if aspect > 1.0 else 0.05)
    return a_s * (fill ** 0.5) * (rel ** 0.4)


def localize_and_rotate(bgr: np.ndarray, padding: int = 24):
    """
    Detect the resistor body, straighten to horizontal, return tight crop.

    Three-strategy waterfall:
    1. BYPASS — if the trimmed image aspect ratio is ≥ 1.5 (the resistor
       already fills the frame, e.g. macro close-up or stock-photo crop),
       use the full trimmed image as-is.  This prevents the contour finder
       from latching onto a tiny wire-lead fragment instead of the body.
    2. Edge-based — CLAHE + adaptive Canny + morphological close, minAreaRect
       aspect scoring (works for diagonal resistors).
    3. Colour-segmentation fallback — three body-colour profiles.
    4. Centre-crop last resort.

    Returns (crop, crop_box, display_bgr).
    """
    h, w = bgr.shape[:2]
    aspect = w / h

    # ── Strategy 1: image already a close-up → use directly ───────────────
    if aspect >= 1.5:
        disp = bgr.copy()
        return disp, (0, 0, w, h), disp

    # ── Strategies 2-4 for square-ish or tall images ──────────────────────
    scale  = 800.0 / max(w, h)
    small  = cv2.resize(bgr, (int(w * scale), int(h * scale)))
    sh, sw = small.shape[:2]

    dn        = cv2.bilateralFilter(small, 9, 75, 75)
    gray_r    = cv2.cvtColor(dn, cv2.COLOR_BGR2GRAY)
    clahe     = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_r    = clahe.apply(gray_r)
    blurred   = cv2.GaussianBlur(gray_r, (7, 7), 0)
    otsu_t, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    edges     = cv2.Canny(blurred, 0.3 * otsu_t, otsu_t)

    best_cnt   = None
    best_score = -1.0
    for k_size, n_iters in [(9, 2), (13, 3)]:
        kern    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        closed  = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kern, iterations=n_iters)
        cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            s = _score_cnt(cnt, sh, sw)
            if s > best_score:
                best_score = s
                best_cnt   = cnt
        if best_score > 0.08:
            break

    if best_score < 0.04:
        hsv_s = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        cands = []
        for lo, hi in [((5, 70, 50), (45, 255, 220)),
                       ((8, 20, 80), (42, 200, 240)),
                       ((0,  0, 150), (180, 40, 252))]:
            mask    = cv2.inRange(hsv_s, np.array(lo), np.array(hi))
            kern    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
            mask    = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kern, iterations=3)
            cc, _   = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in cc:
                area = cv2.contourArea(cnt)
                if area < 150 or area > 0.65 * sh * sw:
                    continue
                rect = cv2.minAreaRect(cnt)
                rw, rh = rect[1]
                if min(rw, rh) < 1:
                    continue
                asp = max(rw, rh) / min(rw, rh)
                if asp < 1.2:
                    continue
                cands.append((asp * area ** 0.4, cnt))
        if cands:
            cands.sort(key=lambda x: x[0], reverse=True)
            best_cnt   = cands[0][1]
            best_score = 0.06

    if best_cnt is None:
        disp = bgr.copy()
        return (disp[int(h*.15):int(h*.85), int(w*.05):int(w*.95)],
                (int(w*.05), int(h*.15), int(w*.95), int(h*.85)), disp)

    rect = cv2.minAreaRect(best_cnt)
    center_s, (rw_s, rh_s), angle = rect
    if rw_s < rh_s:
        rw_s, rh_s = rh_s, rw_s
        angle      += 90.0
    if angle > 45:
        angle -= 90.0
    elif angle < -45:
        angle += 90.0

    inv  = 1.0 / scale
    cx   = center_s[0] * inv
    cy   = center_s[1] * inv
    rw_o = rw_s * inv
    rh_o = rh_s * inv

    M           = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    display_bgr = cv2.warpAffine(bgr, M, (w, h),
                                 flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
    x0 = max(0, int(cx - rw_o / 2) - padding)
    y0 = max(0, int(cy - rh_o / 2) - padding * 2)
    x1 = min(w, int(cx + rw_o / 2) + padding)
    y1 = min(h, int(cy + rh_o / 2) + padding * 2)
    cropped = display_bgr[y0:y1, x0:x1]
    if cropped.size == 0 or min(cropped.shape[:2]) < 8:
        margin  = max(60, int(rh_o))
        y0      = max(0, int(cy) - margin)
        y1      = min(h, int(cy) + margin)
        x0, x1  = 0, w
        cropped = display_bgr[y0:y1, :]
    return cropped, (x0, y0, x1, y1), display_bgr


# ─────────────────────────────────────────────────────────────────────────────
# BODY COLUMN DETECTION  (wire-lead exclusion)
# ─────────────────────────────────────────────────────────────────────────────

def find_body_columns(crop_bgr: np.ndarray) -> tuple[int, int]:
    """
    Find x-range of the ceramic body, excluding wire leads.

    Background colour is estimated from the TOP and BOTTOM rows of the crop
    (which are always background for a horizontal resistor, regardless of
    whether the background is white, wood-grain, or grey).

    Per-column MAX-deviation from this background is smoothed and thresholded
    at 65 % to separate the thick body from thin leads (< 20 % of body height).
    A 5 % end trim removes rounded end-cap gradients that can look golden.
    """
    h, w = crop_bgr.shape[:2]
    top_h = max(1, h // 7)

    # Estimate background from top and bottom strips
    bg_px    = np.vstack([crop_bgr[:top_h].reshape(-1, 3),
                           crop_bgr[h - top_h:].reshape(-1, 3)])
    bg_color = np.median(bg_px, axis=0)

    diff     = np.abs(crop_bgr.astype(float) - bg_color).sum(axis=2)
    is_fg    = diff > 45
    col_fg   = _smooth1d(is_fg.sum(axis=0).astype(float), 11)
    mx       = col_fg.max()

    body_cols = None
    if mx >= 5:
        body = np.where(col_fg >= 0.65 * mx)[0]
        if len(body) >= 10:
            body_cols = body

    # Fallback: Otsu height profile
    if body_cols is None:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        _, fg = cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        col_h = _smooth1d(fg.astype(float).sum(axis=0) / 255.0, 13)
        mxh   = col_h.max()
        if mxh >= 5:
            body = np.where(col_h >= 0.60 * mxh)[0]
            if len(body) >= 5:
                body_cols = body

    if body_cols is None:
        return 0, w

    x0, x1 = int(body_cols.min()), int(body_cols.max())
    span    = x1 - x0
    trim    = max(3, int(span * 0.05))
    x0t, x1t = x0 + trim, x1 - trim
    return (x0t, x1t) if x1t - x0t >= 20 else (x0, x1)


# ─────────────────────────────────────────────────────────────────────────────
# BODY COLOUR ESTIMATION
# ─────────────────────────────────────────────────────────────────────────────

def estimate_body_color(body_hsv: np.ndarray) -> np.ndarray:
    """
    Median HSV of the ceramic body, sampled from the central 40 % of width.

    Using the central portion avoids contamination from edge bands.
    Very dark (V < 45), very saturated (S > 180), and near-white background
    pixels are excluded before the median is taken.
    """
    cw   = body_hsv.shape[1]
    c0   = int(cw * 0.30)
    c1   = int(cw * 0.70)
    flat = body_hsv[:, c0:c1, :].reshape(-1, 3).astype(float)
    mask = ((flat[:, 1] < 180) & (flat[:, 2] > 45) &
            ~((flat[:, 1] < 22) & (flat[:, 2] > 238)))
    if mask.sum() < 20:
        mask = ~((flat[:, 1] < 22) & (flat[:, 2] > 238))
    if mask.sum() < 5:
        return np.array([17.0, 90.0, 200.0])
    return np.array([np.median(flat[mask, 0]),
                     np.median(flat[mask, 1]),
                     np.median(flat[mask, 2])])


# ─────────────────────────────────────────────────────────────────────────────
# PROJECTION SIGNAL  (band presence score per column)
# ─────────────────────────────────────────────────────────────────────────────

def compute_pixel_signal(strip: np.ndarray,
                          bH: float, bS: float, bV: float) -> np.ndarray:
    """
    Per-pixel band-presence score, three independent components:

    s_excess   Saturation above (body_S + 18): coloured digit bands.
    h_signal   Hue deviation > 8° × (S > 42): distinctly-hued bands.
    v_deficit  V more than 35 below body_V: DARK bands — Brown, Black.
               (Old formula bV*0.45 − V only fired at V < 97, missing Brown.)

    Background/white pixels zeroed out.
    """
    H = strip[:, :, 0].astype(float)
    S = strip[:, :, 1].astype(float)
    V = strip[:, :, 2].astype(float)

    bg        = (S < 18) & (V > 238)
    s_excess  = np.maximum(0.0, S - max(bS + 18, 55))
    h_diff    = np.minimum(np.abs(H - bH), 180.0 - np.abs(H - bH))
    h_signal  = np.maximum(0.0, h_diff - 8.0) * (S > 42)
    v_deficit = np.maximum(0.0, bV - V - 35)          # KEY FIX for Brown

    sig        = s_excess * 1.5 + h_signal * 1.8 + v_deficit * 2.2
    sig[bg]    = 0.0
    return sig


def build_projection(body_hsv: np.ndarray,
                      bH: float, bS: float, bV: float) -> np.ndarray:
    ch, _   = body_hsv.shape[:2]
    margin  = max(2, int(ch * 0.175))
    strip   = body_hsv[margin: ch - margin]
    proj    = compute_pixel_signal(strip, bH, bS, bV).sum(axis=0)
    return _smooth1d(proj, 9)


# ─────────────────────────────────────────────────────────────────────────────
# PEAK DETECTION
# ─────────────────────────────────────────────────────────────────────────────

def find_peaks(proj: np.ndarray,
               min_dist_frac: float   = 0.08,
               min_height_frac: float = 0.07,
               max_peaks: int         = 7) -> list[int]:
    if proj.max() < 1:
        return []
    threshold = proj.max() * min_height_frac
    min_dist  = max(4, int(len(proj) * min_dist_frac))
    cands     = [(float(proj[i]), i)
                 for i in range(1, len(proj) - 1)
                 if proj[i] > threshold and proj[i] >= proj[i-1] and proj[i] >= proj[i+1]]
    cands.sort(reverse=True)
    selected: list[int] = []
    for _, pos in cands:
        if all(abs(pos - p) >= min_dist for p in selected):
            selected.append(pos)
        if len(selected) >= max_peaks:
            break
    return sorted(selected)


# ─────────────────────────────────────────────────────────────────────────────
# PEAK CLASSIFICATION
# ─────────────────────────────────────────────────────────────────────────────

def classify_peak(body_hsv: np.ndarray,
                   peak_x: int,
                   bH: float, bS: float, bV: float,
                   window_frac: float = 0.045) -> tuple[str, tuple]:
    """Classify band at peak_x using top-40% signal pixels in a ±window."""
    ch, cw  = body_hsv.shape[:2]
    margin  = max(2, int(ch * 0.175))
    strip   = body_hsv[margin: ch - margin]
    half    = max(2, int(cw * window_frac))
    x0p     = max(0, peak_x - half)
    x1p     = min(cw, peak_x + half)
    region  = strip[:, x0p:x1p, :].reshape(-1, 3).astype(float)

    S = region[:, 1]; V = region[:, 2]; H = region[:, 0]
    bg   = (S < 18) & (V > 238)
    hdif = np.minimum(np.abs(H - bH), 180.0 - np.abs(H - bH))
    sig  = (np.maximum(0, S - max(bS + 18, 55)) * 1.5 +
            np.maximum(0, hdif - 8) * (S > 42) * 1.8 +
            np.maximum(0, bV - V - 35) * 2.2)
    sig[bg] = 0.0

    if sig.sum() < 0.5:
        return "Unknown", (int(bH), int(bS), int(bV))

    thr = float(np.percentile(sig[sig > 0], 60)) if (sig > 0).sum() >= 6 else 0.0
    bm  = sig > max(thr, 0)
    if bm.sum() < 3:
        bm = sig > 0

    bp  = region[bm]
    mh  = int(np.median(bp[:, 0]))
    ms  = int(np.median(bp[:, 1]))
    mv  = int(np.median(bp[:, 2]))
    return classify_hsv(mh, ms, mv), (mh, ms, mv)


# ─────────────────────────────────────────────────────────────────────────────
# TOLERANCE BAND EDGE SEARCH
# ─────────────────────────────────────────────────────────────────────────────

def search_and_add_tolerance(bands: list[dict],
                              body_hsv: np.ndarray,
                              xb0: int, bw: int) -> list[dict]:
    """
    Explicitly sample the outer 8-22 % edge zones of the body for a Gold or
    Silver tolerance band even when the projection signal is too weak to peak.

    This covers the most common failure mode: a Gold tolerance band on a beige
    body (nearly identical HSV) that the projection completely misses.
    """
    if any(b["color"] in ("Gold", "Silver") for b in bands):
        return bands

    ch = body_hsv.shape[0]
    margin = max(2, ch // 5)
    strip  = body_hsv[margin: ch - margin]

    existing_xs = [(b["x_start"] + b["x_end"]) // 2 - xb0 for b in bands]

    for side, lo_frac, hi_frac in [("right", 0.78, 0.96),
                                    ("left",  0.04, 0.22)]:
        x_lo = int(bw * lo_frac)
        x_hi = int(bw * hi_frac)
        if any(x_lo <= xp <= x_hi for xp in existing_xs):
            continue

        region = strip[:, x_lo: x_hi, :].reshape(-1, 3).astype(float)
        non_bg = ~((region[:, 1] < 18) & (region[:, 2] > 238))
        if non_bg.sum() < 5:
            continue

        mh = int(np.median(region[non_bg, 0]))
        ms = int(np.median(region[non_bg, 1]))
        mv = int(np.median(region[non_bg, 2]))

        base  = classify_hsv(mh, ms, mv)
        final = reclassify_tolerance_end(base, (mh, ms, mv))
        if final not in ("Gold", "Silver"):
            continue

        mid  = (x_lo + x_hi) // 2
        half = max(3, int(bw * 0.05))
        new_band = {"color": final, "hsv_median": (mh, ms, mv),
                    "x_start": xb0 + max(0, mid - half),
                    "x_end":   xb0 + min(bw, mid + half),
                    "width":   2 * half}
        if side == "right":
            bands.append(new_band)
        else:
            bands.insert(0, new_band)
        break

    return bands


# ─────────────────────────────────────────────────────────────────────────────
# MAIN BAND DETECTION
# ─────────────────────────────────────────────────────────────────────────────

def detect_bands(crop_bgr: np.ndarray) -> list[dict]:
    """
    Full pipeline:
    1.  find_body_columns()          — background-subtracted lead exclusion
    2.  estimate_body_color()        — central-40% median HSV
    3.  build_projection()           — column-wise signal (fixed V-deficit)
    4.  find_peaks()                 — NMS local maxima
    5.  classify_peak()              — top-40% signal pixel median
    6.  reclassify endpoints         — Gold/Silver at outermost bands
    7.  search_and_add_tolerance()   — mandatory edge search
    8.  Direction correction         — reverse if leftmost is tolerance
    9.  Dominance filter             — remove body-bleed colours
    10. Auto band count              — keep best 4 or 5
    """
    _, cw_full = crop_bgr.shape[:2]

    xb0, xb1  = find_body_columns(crop_bgr)
    if xb1 - xb0 < 20:
        xb0, xb1 = 0, cw_full
    body_crop = crop_bgr[:, xb0:xb1]
    bw        = body_crop.shape[1]

    body_hsv       = cv2.cvtColor(body_crop, cv2.COLOR_BGR2HSV)
    body_med       = estimate_body_color(body_hsv)
    bH, bS, bV    = float(body_med[0]), float(body_med[1]), float(body_med[2])

    proj  = build_projection(body_hsv, bH, bS, bV)
    peaks = find_peaks(proj)
    if len(peaks) < 2:
        peaks = find_peaks(proj, min_height_frac=0.04)

    raw_bands: list[dict] = []
    for px in peaks:
        if px < int(bw * 0.04) or px > int(bw * 0.96):
            continue
        color, hsv_med = classify_peak(body_hsv, px, bH, bS, bV)
        half = max(3, int(bw * 0.04))
        raw_bands.append({"color": color, "hsv_median": hsv_med,
                           "x_start": xb0 + max(0, px - half),
                           "x_end":   xb0 + min(bw, px + half),
                           "width":   2 * half})

    if raw_bands:
        raw_bands[-1]["color"] = reclassify_tolerance_end(
            raw_bands[-1]["color"], raw_bands[-1]["hsv_median"])
        raw_bands[0]["color"]  = reclassify_tolerance_end(
            raw_bands[0]["color"],  raw_bands[0]["hsv_median"])

    raw_bands = search_and_add_tolerance(raw_bands, body_hsv, xb0, bw)

    if len(raw_bands) >= 2:
        if (raw_bands[0]["color"] in ("Gold", "Silver") and
                raw_bands[-1]["color"] not in ("Gold", "Silver")):
            raw_bands = raw_bands[::-1]

    if len(raw_bands) > 5:
        ctot: dict[str, int] = defaultdict(int)
        for b in raw_bands:
            ctot[b["color"]] += b["width"]
        raw_bands = [b for b in raw_bands if ctot[b["color"]] <= bw * 0.35]
        if len(raw_bands) > 5:
            raw_bands.sort(key=lambda b: proj[
                max(0, min(len(proj)-1,
                    (b["x_start"] + b["x_end"]) // 2 - xb0))], reverse=True)
            raw_bands = raw_bands[:5]
            raw_bands.sort(key=lambda b: b["x_start"])

    return raw_bands


# ─────────────────────────────────────────────────────────────────────────────
# RESISTANCE CALCULATION
# ─────────────────────────────────────────────────────────────────────────────

def calculate_resistance(bands: list[dict]) -> dict:
    n = len(bands)
    if n < 3:
        return {"error": f"Only {n} band(s) — need at least 3."}

    def _try(cols: list[str]) -> dict | None:
        nc = len(cols)
        try:
            if nc == 4:
                d1, d2 = COLOR_CODE[cols[0]][0], COLOR_CODE[cols[1]][0]
                mult   = COLOR_CODE[cols[2]][1]
                tol    = COLOR_CODE[cols[3]][2] or "±20%"
                if None in (d1, d2):
                    return None
                ohms = (d1 * 10 + d2) * mult
            elif nc == 5:
                d1 = COLOR_CODE[cols[0]][0]
                d2 = COLOR_CODE[cols[1]][0]
                d3 = COLOR_CODE[cols[2]][0]
                mult = COLOR_CODE[cols[3]][1]
                tol  = COLOR_CODE[cols[4]][2] or "±20%"
                if None in (d1, d2, d3):
                    return None
                ohms = (d1 * 100 + d2 * 10 + d3) * mult
            elif nc == 3:
                d1, d2 = COLOR_CODE[cols[0]][0], COLOR_CODE[cols[1]][0]
                mult   = COLOR_CODE[cols[2]][1]
                tol    = "±20%"
                if None in (d1, d2):
                    return None
                ohms = (d1 * 10 + d2) * mult
            else:
                return None

            if ohms >= 1e6:
                value, unit = ohms / 1e6, "MΩ"
            elif ohms >= 1e3:
                value, unit = ohms / 1e3, "kΩ"
            else:
                value, unit = ohms, "Ω"

            fmt = f"{value:.2f}".rstrip("0").rstrip(".")
            return {"ohms": ohms, "value": value, "unit": unit,
                    "tolerance": tol, "formatted": f"{fmt} {unit}  {tol}",
                    "band_count": nc, "error": None}
        except (KeyError, ValueError, TypeError):
            return None

    colors = [b["color"] for b in bands]
    for attempt in [colors, list(reversed(colors))]:
        r = _try(attempt)
        if r:
            return r
    return {"error": f"Cannot decode: {colors}"}


# ─────────────────────────────────────────────────────────────────────────────
# ANNOTATION
# ─────────────────────────────────────────────────────────────────────────────

def annotate_image(display_bgr: np.ndarray, crop_box: tuple,
                   bands: list[dict], crop_bgr: np.ndarray) -> np.ndarray:
    out    = display_bgr.copy()
    x0, y0, x1, y1 = crop_box
    span   = max(x1 - x0, 1)
    crop_w = max(crop_bgr.shape[1], 1)

    cv2.rectangle(out, (x0, y0), (x1, y1), (0, 255, 255), 2)
    cv2.putText(out, "Resistor", (x0, max(12, y0-8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)

    for i, band in enumerate(bands):
        bx0   = x0 + int(band["x_start"] * span / crop_w)
        bx1   = x0 + int(band["x_end"]   * span / crop_w)
        bgr_c = BAND_BGR.get(band["color"], (200, 200, 200))
        ov    = out.copy()
        cv2.rectangle(ov, (bx0, y0), (bx1, y1), bgr_c, -1)
        cv2.addWeighted(ov, 0.40, out, 0.60, 0, out)
        border = (255, 255, 255) if band["color"] == "Black" else (0, 0, 0)
        cv2.rectangle(out, (bx0, y0), (bx1, y1), border, 1)
        lbl   = f"{i+1}:{band['color']}"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        lx = max(0, bx0 + (bx1-bx0-tw)//2)
        ly = max(th+4, y0-4)
        cv2.rectangle(out, (lx-2, ly-th-2), (lx+tw+2, ly+2), (30,30,30), -1)
        cv2.putText(out, lbl, (lx, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255,255,255), 1, cv2.LINE_AA)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def _band_role(idx: int, total: int) -> str:
    if total == 4:
        r = ["Digit 1", "Digit 2", "Multiplier", "Tolerance"]
    elif total == 5:
        r = ["Digit 1", "Digit 2", "Digit 3", "Multiplier", "Tolerance"]
    else:
        r = [f"Digit {i+1}" for i in range(max(0,total-2))] + ["Multiplier","Tolerance"]
    return r[idx] if idx < len(r) else "?"


# ─────────────────────────────────────────────────────────────────────────────
# STREAMLIT UI
# ─────────────────────────────────────────────────────────────────────────────

def run_ui() -> None:
    st.set_page_config(page_title="Resistor Analyzer", page_icon="⚡",
                       layout="wide", initial_sidebar_state="expanded")

    st.markdown("""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@400;600;700&display=swap');
      html, body, [class*="css"] { font-family:'Rajdhani',sans-serif; }
      .stApp { background:#0d0d14; }
      .hero-title { font-family:'Share Tech Mono',monospace; font-size:2.4rem;
          color:#e8f4ff; letter-spacing:0.04em; line-height:1.15; }
      .hero-sub { font-family:'Share Tech Mono',monospace; font-size:0.80rem;
          color:#4fc3f7; letter-spacing:0.12em; text-transform:uppercase; margin-top:0.2rem; }
      .result-card { background:linear-gradient(135deg,#12121e 0%,#1a1a2e 100%);
          border:1px solid #2a6496; border-left:4px solid #4fc3f7;
          border-radius:6px; padding:1.4rem 1.8rem; margin:1rem 0; }
      .result-ohm { font-family:'Share Tech Mono',monospace; font-size:2.6rem;
          color:#4fc3f7; letter-spacing:0.06em; }
      .result-tol { font-family:'Share Tech Mono',monospace; font-size:1.15rem;
          color:#ffcc66; margin-left:0.5rem; }
      .band-pill { display:inline-block; padding:4px 14px; border-radius:20px;
          font-family:'Share Tech Mono',monospace; font-size:0.78rem;
          margin:3px 4px; border:1px solid rgba(255,255,255,0.15); letter-spacing:0.06em; }
      .step-label { font-family:'Share Tech Mono',monospace; font-size:0.68rem;
          color:#4fc3f7; text-transform:uppercase; letter-spacing:0.14em; margin-bottom:0.3rem; }
      [data-testid="stFileUploader"] { border:1px dashed #2a6496 !important;
          border-radius:8px !important; background:#0d0d18 !important; }
      hr { border-color:#1e1e30 !important; }
      .custom-error { background:#1e0a0a; border-left:4px solid #e74c3c;
          border-radius:4px; padding:1rem 1.2rem; color:#e88;
          font-family:'Share Tech Mono',monospace; font-size:0.83rem; }
    </style>""", unsafe_allow_html=True)

    st.markdown('<div class="hero-title">&#9889; Resistor Analyzer</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-sub">Computer Vision &nbsp;·&nbsp; HSV Projection '
        '&nbsp;·&nbsp; EIA Colour Code &nbsp;·&nbsp; v4.0</div>',
        unsafe_allow_html=True)
    st.markdown("---")

    with st.sidebar:
        st.markdown("### &#9881; About")
        st.info("Band count (4 or 5) is **auto-detected** — no manual selection needed.",
                icon="🤖")
        st.markdown("---")
        st.markdown("**v4.0 pipeline**")
        st.markdown(
            "1. White-margin trim\n"
            "2. Smart localize & rotate\n"
            "3. Background-subtracted body cols\n"
            "4. Fixed V-deficit projection\n"
            "5. NMS peak detection\n"
            "6. Tolerance edge search\n"
            "7. Auto 4/5-band decode"
        )
        st.markdown("---")
        st.markdown("**Best results**")
        st.markdown(
            "- Plain / single-colour background\n"
            "- Soft, even ambient light\n"
            "- Resistor fills ≥ 40 % of frame\n"
            "- Sharp, still shot — no glare"
        )

    col_upload, col_result = st.columns([1, 1], gap="large")

    with col_upload:
        st.markdown('<div class="step-label">&#9312; Upload Image</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("Drop a JPG or PNG of a resistor",
                                    type=["jpg", "jpeg", "png"],
                                    label_visibility="collapsed")

    if uploaded is None:
        st.info("Upload a resistor image to begin analysis.", icon="📷")
        return

    try:
        bgr = load_image(uploaded)
    except Exception as exc:
        st.markdown(f'<div class="custom-error">&#9888; Could not read image: {exc}</div>',
                    unsafe_allow_html=True)
        return

    with col_upload:
        st.markdown('<div class="step-label">&#9313; Original Image</div>', unsafe_allow_html=True)
        st.image(bgr_to_pil(bgr), width='content')

    if is_too_blurry(bgr):
        st.markdown('<div class="custom-error">&#9888; Image appears severely blurry. '
                    'Please upload a sharper photo.</div>', unsafe_allow_html=True)
        return

    bgr = trim_white_margins(bgr)

    with st.spinner("🔍 Localising resistor…"):
        try:
            crop_bgr, crop_box, display_bgr = localize_and_rotate(bgr)
        except Exception as exc:
            st.markdown(
                f'<div class="custom-error">&#9888; Localisation failed: {exc}<br><br>'
                'Try a plain background or closer framing.</div>',
                unsafe_allow_html=True)
            return

    with st.spinner("🎨 Detecting colour bands…"):
        bands = detect_bands(crop_bgr)

    if len(bands) < 3:
        st.markdown('<div class="custom-error">&#9888; Fewer than 3 colour bands detected. '
                    'Try better lighting or a closer shot.</div>', unsafe_allow_html=True)
        with col_result:
            st.markdown('<div class="step-label">Cropped Resistor</div>', unsafe_allow_html=True)
            st.image(bgr_to_pil(crop_bgr), width='content')
        return

    calc      = calculate_resistance(bands)
    annotated = annotate_image(display_bgr, crop_box, bands, crop_bgr)

    with col_result:
        st.markdown('<div class="step-label">&#9314; Analysis Result</div>', unsafe_allow_html=True)

        if calc.get("error"):
            st.markdown(f'<div class="custom-error">&#9888; {calc["error"]}</div>',
                        unsafe_allow_html=True)
        else:
            fmt    = f"{calc['value']:.2f}".rstrip("0").rstrip(".")
            u_html = (calc["unit"].replace("MΩ","M&#8486;")
                                  .replace("kΩ","k&#8486;")
                                  .replace("Ω","&#8486;"))
            st.markdown(
                f'<div class="result-card">'
                f'<div style="font-family:\'Share Tech Mono\',monospace;font-size:0.72rem;'
                f'color:#888;text-transform:uppercase;letter-spacing:0.12em;margin-bottom:0.5rem;">'
                f'Resistance</div>'
                f'<span class="result-ohm">{fmt} {u_html}</span>'
                f'<span class="result-tol">{calc["tolerance"]}</span>'
                f'<div style="margin-top:0.8rem;font-size:0.75rem;color:#556;'
                f'font-family:\'Share Tech Mono\',monospace;">'
                f'EIA {calc["band_count"]}-Band &nbsp;·&nbsp; auto-detected</div>'
                f'</div>', unsafe_allow_html=True)

        st.markdown(
            '<div class="step-label" style="margin-top:1rem;">Detected Bands (L &#8594; R)</div>',
            unsafe_allow_html=True)
        pills = ""
        for idx, band in enumerate(bands):
            r, g, b_ = BAND_BGR[band["color"]][::-1]
            bg_ = f"#{r:02x}{g:02x}{b_:02x}"
            fg_ = "#111" if band["color"] in ("White","Yellow","Gold","Silver","Gray") else "#eee"
            pills += (f'<span class="band-pill" style="background:{bg_};color:{fg_};">'
                      f'#{idx+1} {band["color"]}</span>')
        st.markdown(pills, unsafe_allow_html=True)

        st.markdown('<div class="step-label" style="margin-top:1rem;">Cropped Resistor</div>',
                    unsafe_allow_html=True)
        st.image(bgr_to_pil(crop_bgr), width='content')

    st.markdown("---")
    st.markdown('<div class="step-label">&#9315; Annotated Image</div>', unsafe_allow_html=True)
    st.image(bgr_to_pil(annotated), width='content')

    with st.expander("🔬 Technical Details"):
        rows = []
        for i, b in enumerate(bands):
            code = COLOR_CODE.get(b["color"], (None, None, None))
            mh, ms, mv = b.get("hsv_median", (0, 0, 0))
            rows.append({"Band #": i+1, "Colour": b["color"],
                         "Role": _band_role(i, len(bands)),
                         "Digit": code[0], "Multiplier": code[1], "Tolerance": code[2],
                         "H": mh, "S": ms, "V": mv,
                         "x_start": b["x_start"], "x_end": b["x_end"]})
        st.table(rows)
        if not calc.get("error"):
            st.code(f"Raw  : {calc.get('ohms','?')} Ω\n"
                    f"Final: {calc.get('formatted','?')}", language="text")


if __name__ == "__main__":
    run_ui()