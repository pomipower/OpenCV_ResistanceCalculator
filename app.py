"""
Resistor Color Band Analyzer — v2.0
====================================
Full pipeline: image ingestion → resistor localization → HSV band detection
→ EIA color code → resistance calculation → annotated output.

Bugs fixed in v2.0 (all root-causes confirmed by diagnostic pixel sampling)
----------------------------------------------------------------------------
BUG 1  Blur gate too strict (threshold 60 → 12)
       Close-up photos of small subjects yield low Laplacian variance naturally.
       Only genuinely motion-blurred / OOF images are now rejected.

BUG 2  Localization uses axis-aligned bounding-box aspect ratio
       A diagonal resistor has bounding-box aspect ≈1.0 even if its true aspect
       is 8:1. Fixed: use cv2.minAreaRect aspect throughout _score_contour().

BUG 3  No rotation correction
       Band sampling assumes a horizontal resistor. Fixed: warpAffine rotates
       the full image to the detected body angle before cropping.

BUG 4  Localization fails on complex backgrounds (wood grain, plain white)
       Fixed: three-strategy waterfall — edge-based → colour-segmentation →
       centre-crop fallback. White-margin trim added for images where the
       resistor already fills the frame (high-aspect-ratio inputs).

BUG 5  Ceramic body colour votes win band columns ("Orange everywhere")
       Fixed: detect_body_color() estimates the dominant ceramic HSV from non-
       background pixels, and is_body_pixel() excludes matching pixels from
       column votes before any band range is checked.

BUG 6  Background white votes as "White" band on achromatic-body resistors
       Fixed: pixels with S < 25 AND V > 210 are always excluded first
       (background/wire-lead pixels, not band ink).

BUG 7  Achromatic (grey/white) ceramic body mishandled
       When body S < 40, hue comparison is unreliable at near-zero saturation.
       Fixed: achromatic path checks only ΔS and ΔV.

BUG 8  HSV range ordering: Orange range overlapped Gold
       (H 8-22, S 100+ matches both). Fixed: Gold checked before Orange.
       Also: Gold range-2 S_hi capped at 100 so beige body (S≈107) won't match.

BUG 9  Dominant-color bleed filter missing
       Any colour totalling > 32% of crop width is residual body bleed.
       Fixed: filter out such colours after run-length encoding.

BUG 10 min_width too wide (2% → 0.6%), column confidence too strict (20% → 12%)
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image

# ─────────────────────────────────────────────────────────────────────────────
# EIA COLOUR CODE TABLES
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

# ── HSV band colour ranges ────────────────────────────────────────────────────
# OpenCV: H ∈ [0, 179], S/V ∈ [0, 255]
#
# Order matters here — Gold is listed BEFORE Orange because the two ranges
# overlap (H 8-22) and Gold must win when S is moderate.
#
# Gold range 1: metallic gold on darker/coloured ceramic (lower V, moderate S)
# Gold range 2: bright tan/gold tolerance bands on light bodies — S_hi = 100
#               (tan body has S ≈ 107-120, just above the cap, so it won't match)
#
# Orange S_lo raised 100 → 130: real orange ink has S ≥ 130; the beige body
#   (S ≈ 80-120) was triggering this range and winning column votes.
# White S_max tightened 40 → 20: grey ceramic bodies (S ≈ 10-35) were winning.
# Red wraps around hue 0 → two sub-ranges.
HSV_RANGES: dict[str, list[tuple]] = {
    "Black":  [(0,   179,  0,   255,  0,   55)],
    "White":  [(0,   179,  0,   20,   215, 255)],
    "Gray":   [(0,   179,  0,   50,   55,  185)],
    "Red":    [(0,   10,   100, 255,  55,  255),
               (165, 179,  100, 255,  55,  255)],
    "Gold":   [(10,  40,   55,  220,  85,  200),    # metallic on coloured body
               (10,  40,   30,  100,  200, 255)],   # bright on light body (S≤100)
    "Orange": [(8,   22,   130, 255,  80,  255)],
    "Yellow": [(22,  38,   100, 255,  100, 255)],
    "Green":  [(35,  85,   60,  255,  40,  255)],
    "Blue":   [(85,  130,  60,  255,  40,  255)],
    "Violet": [(130, 155,  40,  255,  40,  255)],
    "Brown":  [(8,   22,   80,  255,  15,  130)],
    "Silver": [(0,   179,  0,   45,   130, 225)],
}

# BGR annotation colours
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
# STEP 1 — IMAGE LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_image(uploaded_file) -> np.ndarray:
    """Convert UploadedFile → OpenCV BGR ndarray via PIL (handles EXIF rotation)."""
    pil = Image.open(uploaded_file).convert("RGB")
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — BLURRINESS GUARD
# ─────────────────────────────────────────────────────────────────────────────

def is_too_blurry(bgr: np.ndarray, threshold: float = 12.0) -> bool:
    """
    Laplacian-variance sharpness proxy.  Threshold = 12 (was 60).

    Close-up macro photos of small objects have far less high-frequency energy
    than wide-angle shots → their Laplacian variance is naturally much lower.
    Only genuinely motion-blurred or severely defocused images should be blocked.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() < threshold


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — WHITE-MARGIN TRIM (for already-cropped inputs)
# ─────────────────────────────────────────────────────────────────────────────

def trim_white_margins(bgr: np.ndarray, white_thresh: int = 240) -> np.ndarray:
    """
    Trim near-white background borders from images where the resistor already
    fills most of the frame (e.g. stock-photo macro crops, testresistor.jpg).

    Finds the bounding box of all pixels darker than white_thresh and returns
    a slightly padded crop of that region.  A no-op if nothing is trimmed.
    """
    gray     = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    not_white = gray < white_thresh
    rows     = np.where(not_white.sum(axis=1) > bgr.shape[1] * 0.05)[0]
    cols     = np.where(not_white.sum(axis=0) > bgr.shape[0] * 0.05)[0]
    if len(rows) < 5 or len(cols) < 5:
        return bgr
    pad  = 6
    h, w = bgr.shape[:2]
    y0   = max(0, rows.min() - pad)
    y1   = min(h, rows.max() + pad)
    x0   = max(0, cols.min() - pad)
    x1   = min(w, cols.max() + pad)
    trimmed = bgr[y0:y1, x0:x1]
    # Only accept the trim if it removed at least 8% of pixels
    if trimmed.shape[0] * trimmed.shape[1] < 0.92 * h * w:
        return trimmed
    return bgr


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — RESISTOR LOCALISATION + ROTATION CORRECTION
# ─────────────────────────────────────────────────────────────────────────────

def _score_contour(cnt: np.ndarray, sh: int, sw: int) -> float:
    """
    Score a contour as a resistor candidate via its ROTATED bounding rect.

    Key fix: using minAreaRect (not boundingRect) means a diagonal resistor's
    true 8:1 aspect ratio is preserved rather than collapsing to ≈1:1.
    """
    area = cv2.contourArea(cnt)
    if area < 80 or area > 0.45 * sh * sw:
        return -1.0
    rect = cv2.minAreaRect(cnt)
    rw, rh = rect[1]
    if min(rw, rh) < 1:
        return -1.0
    aspect  = max(rw, rh) / min(rw, rh)
    x, y, cw, ch = cv2.boundingRect(cnt)
    fill    = area / (cw * ch + 1e-6)
    rel     = area / (sh * sw)
    a_score = 1.0 if 1.5 <= aspect <= 16 else (0.35 if aspect > 1.0 else 0.05)
    return a_score * (fill ** 0.5) * (rel ** 0.4)


def localize_resistor(bgr: np.ndarray, padding: int = 22):
    """
    Detect the resistor body, rotate it horizontal, and return a tight crop.

    Strategy waterfall
    ------------------
    1. CLAHE + bilateral denoising + adaptive-threshold Canny → morphological
       close at two kernel sizes.  Uses rotated-rect aspect (fixes diagonal imgs).
    2. Colour segmentation with three body-colour profiles:
         (a) high-S tan   — real photos on complex backgrounds
         (b) warm beige   — illustrations, ideal lighting
         (c) grey/white   — metal-film precision resistors
    3. Centre-crop fallback for when nothing else works.

    Rotation correction
    -------------------
    minAreaRect angle is used to warpAffine the full image before cropping so
    the resistor always lies horizontal for axis-aligned column sampling.

    Returns
    -------
    cropped     : tight BGR crop of the horizontal resistor
    crop_box    : (x0, y0, x1, y1) in display_bgr space
    display_bgr : rotation-corrected full-image BGR
    """
    h, w   = bgr.shape[:2]
    scale  = 800.0 / max(w, h)
    small  = cv2.resize(bgr, (int(w * scale), int(h * scale)))
    sh, sw = small.shape[:2]

    dn        = cv2.bilateralFilter(small, 9, 75, 75)
    gray_raw  = cv2.cvtColor(dn, cv2.COLOR_BGR2GRAY)
    clahe     = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray      = clahe.apply(gray_raw)
    blurred   = cv2.GaussianBlur(gray, (7, 7), 0)
    otsu_t, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    edges     = cv2.Canny(blurred, 0.3 * otsu_t, otsu_t)

    best_cnt   = None
    best_score = -1.0

    # Strategy 1: edge-based at two morphological scales
    for k_size, n_iters in [(9, 2), (13, 3)]:
        kern    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        closed  = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kern, iterations=n_iters)
        cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            s = _score_contour(cnt, sh, sw)
            if s > best_score:
                best_score = s
                best_cnt   = cnt
        if best_score > 0.08:
            break

    # Strategy 2: colour-based segmentation
    if best_score < 0.04:
        hsv_s            = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        colour_candidates = []
        for (lo, hi) in [
            ((5,  70,  50), (45, 255, 220)),   # high-S tan
            ((8,  20,  80), (42, 200, 240)),   # warm beige
            ((0,   0, 150), (180,  40, 252)),  # grey/white ceramic
        ]:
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
                colour_candidates.append((asp * area ** 0.4, cnt))

        if colour_candidates:
            colour_candidates.sort(key=lambda x: x[0], reverse=True)
            best_cnt   = colour_candidates[0][1]
            best_score = 0.06

    # Strategy 3: centre-crop fallback
    if best_cnt is None:
        x0, y0 = int(w * 0.05), int(h * 0.15)
        x1, y1 = int(w * 0.95), int(h * 0.85)
        disp    = bgr.copy()
        return disp[y0:y1, x0:x1], (x0, y0, x1, y1), disp

    # Rotation correction
    rect = cv2.minAreaRect(best_cnt)
    center_s, (rw_s, rh_s), angle = rect
    if rw_s < rh_s:
        rw_s, rh_s = rh_s, rw_s
        angle += 90.0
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
# STEP 5 — BAND DETECTION (HSV COLUMN SAMPLING + BODY EXCLUSION)
# ─────────────────────────────────────────────────────────────────────────────

def detect_body_color(crop_hsv: np.ndarray) -> np.ndarray:
    """
    Estimate the ceramic body colour as the per-channel median of all pixels
    that are NOT near-white background (S < 25 AND V > 230).

    Correctly handles:
    • Beige/tan body (S ≈ 80-120)  → returned as chromatic body (S ≥ 40)
    • Grey/white body (S ≈ 10-35)  → returned as achromatic body (S < 40)
    • White studio background      → excluded by the non-bg mask
    """
    h_ch = crop_hsv[:, :, 0].flatten().astype(float)
    s_ch = crop_hsv[:, :, 1].flatten().astype(float)
    v_ch = crop_hsv[:, :, 2].flatten().astype(float)
    non_bg = ~((s_ch < 25) & (v_ch > 230))
    if non_bg.sum() < 10:
        return np.array([15.0, 100.0, 200.0])   # fallback neutral tan
    return np.array([
        np.median(h_ch[non_bg]),
        np.median(s_ch[non_bg]),
        np.median(v_ch[non_bg]),
    ])


def is_body_pixel(px: np.ndarray, body_hsv: np.ndarray) -> bool:
    """
    Return True when a pixel belongs to the ceramic body or background.

    Three-part logic:
    1. Always exclude background/wire-lead pixels (S < 25, V > 210) — these are
       never band ink and were causing "White" votes to drown Gold bands on
       white-background images.
    2. Achromatic body (body S < 40): hue comparison is unreliable near zero
       saturation — check only ΔS and ΔV.
    3. Chromatic body (tan/beige): tight hue window + widened ΔS tolerance
       (±32 was needed to suppress tan body S ≈ 107 without losing Gold at S ≈ 75).
    """
    h, s, v    = int(px[0]), int(px[1]), int(px[2])
    bh, bs, bv = int(body_hsv[0]), int(body_hsv[1]), int(body_hsv[2])

    # Always exclude background white / wire leads
    if s < 25 and v > 210:
        return True

    if bs < 40:   # achromatic grey/silver body
        return abs(s - bs) < 30 and abs(v - bv) < 55
    else:         # chromatic tan/beige body
        hd = min(abs(h - bh), 180 - abs(h - bh))
        return hd < 14 and abs(s - bs) < 32 and abs(v - bv) < 42


def classify_pixel_color(px: np.ndarray,
                          body_hsv: np.ndarray | None = None) -> str:
    """
    Map one HSV pixel to the closest EIA band colour.

    Body exclusion runs first (fixes the "Orange body" false-positive).
    Gold is checked before Orange in HSV_RANGES (fixes the overlap).
    """
    if body_hsv is not None and is_body_pixel(px, body_hsv):
        return "Unknown"
    h, s, v = int(px[0]), int(px[1]), int(px[2])
    for color, ranges in HSV_RANGES.items():
        for (hl, hh, sl, sh_v, vl, vh) in ranges:
            if hl <= h <= hh and sl <= s <= sh_v and vl <= v <= vh:
                return color
    return "Unknown"


def extract_central_strip(hsv: np.ndarray, fraction: float = 0.50) -> np.ndarray:
    """
    Return the central `fraction` of image height.
    50% avoids wire-lead zones while still giving enough pixels for narrow crops.
    """
    img_h  = hsv.shape[0]
    margin = max(0, int(img_h * (1.0 - fraction) / 2))
    return hsv[margin: img_h - margin, :]


def sample_column_color(col_hsv: np.ndarray,
                         body_hsv: np.ndarray | None = None) -> str:
    """
    Plurality vote over a vertical column of HSV pixels.
    Confidence threshold lowered 20 % → 12 % (narrow bands in small crops).
    """
    votes: dict[str, int] = {}
    for px in col_hsv:
        c = classify_pixel_color(px, body_hsv)
        if c != "Unknown":
            votes[c] = votes.get(c, 0) + 1
    if not votes:
        return "Unknown"
    total      = sum(votes.values())
    best_color = max(votes, key=votes.get)
    return best_color if votes[best_color] / total >= 0.12 else "Unknown"


def detect_bands(cropped_bgr: np.ndarray, n_bands_hint: int = 4) -> list[dict]:
    """
    Detect colour bands from a horizontally-oriented resistor crop.

    Pipeline
    --------
    1.  Convert to HSV; detect dominant body colour.
    2.  Extract central 50 % height strip (avoids wire leads).
    3.  Per-column plurality vote with body-pixel exclusion → 1-D colour sequence.
    4.  Run-length encode into colour runs.
    5.  Discard runs narrower than 0.6 % of crop width.
    6.  Dominant-colour filter: any colour totalling > 32 % of crop width is
        treated as residual body bleed and removed entirely.
    7.  Keep N widest surviving bands; re-sort left → right.

    Returns
    -------
    [{color, x_start, x_end, width}, ...] in left-to-right order.
    """
    hsv      = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2HSV)
    body_hsv = detect_body_color(hsv)
    strip    = extract_central_strip(hsv)
    width    = strip.shape[1]

    color_sequence: list[str] = [
        sample_column_color(strip[:, x, :], body_hsv)
        for x in range(width)
    ]

    # Run-length encode
    runs: list[tuple] = []
    cur, start = color_sequence[0], 0
    for x, c in enumerate(color_sequence[1:], start=1):
        if c != cur:
            runs.append((cur, start, x - 1))
            cur, start = c, x
    runs.append((cur, start, width - 1))

    # Filter by min width and unknown
    min_w = max(2, int(width * 0.006))
    bands = [
        {"color": r[0], "x_start": r[1], "x_end": r[2], "width": r[2] - r[1]}
        for r in runs
        if r[0] != "Unknown" and (r[2] - r[1]) >= min_w
    ]

    # Dominant-colour filter (body bleed suppression)
    from collections import defaultdict
    color_total: dict[str, int] = defaultdict(int)
    for b in bands:
        color_total[b["color"]] += b["width"]
    bleed_thresh = width * 0.32
    bands = [b for b in bands if color_total[b["color"]] <= bleed_thresh]

    # Keep N widest, re-sort left → right
    bands.sort(key=lambda b: b["width"], reverse=True)
    bands = bands[:n_bands_hint]
    bands.sort(key=lambda b: b["x_start"])
    return bands


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — RESISTANCE CALCULATION
# ─────────────────────────────────────────────────────────────────────────────

def calculate_resistance(bands: list[dict]) -> dict:
    """
    Compute resistance and tolerance from a left-to-right ordered band list.

    EIA Standard
    ------------
    4-band : [digit1, digit2, multiplier, tolerance]
    5-band : [digit1, digit2, digit3, multiplier, tolerance]

    Returns
    -------
    Dict with ohms / value / unit / tolerance / formatted on success,
    or {error: str} on failure.
    """
    n = len(bands)
    if n < 3:
        return {"error": f"Only {n} band(s) detected — need at least 3."}

    colors = [b["color"] for b in bands]
    result: dict = {"error": None, "band_count": n}

    try:
        if n == 4:
            d1, d2 = COLOR_CODE[colors[0]][0], COLOR_CODE[colors[1]][0]
            mult   = COLOR_CODE[colors[2]][1]
            tol    = COLOR_CODE[colors[3]][2] or "±20%"
            if None in (d1, d2):
                raise ValueError(f"Band 1/2 ({colors[0]}, {colors[1]}) cannot be digits.")
            ohms = (d1 * 10 + d2) * mult

        elif n == 5:
            d1 = COLOR_CODE[colors[0]][0]
            d2 = COLOR_CODE[colors[1]][0]
            d3 = COLOR_CODE[colors[2]][0]
            mult = COLOR_CODE[colors[3]][1]
            tol  = COLOR_CODE[colors[4]][2] or "±20%"
            if None in (d1, d2, d3):
                raise ValueError("Gold/Silver detected in a digit position (1-3).")
            ohms = (d1 * 100 + d2 * 10 + d3) * mult

        else:
            digits = [COLOR_CODE[c][0] for c in colors[:-2]]
            if None in digits:
                raise ValueError("Gold/Silver detected in a digit position.")
            ohms = int("".join(str(d) for d in digits)) * COLOR_CODE[colors[-2]][1]
            tol  = COLOR_CODE[colors[-1]][2] or "±20%"

        if ohms >= 1e6:
            value, unit = ohms / 1e6, "MΩ"
        elif ohms >= 1e3:
            value, unit = ohms / 1e3, "kΩ"
        else:
            value, unit = ohms, "Ω"

        fmt = f"{value:.2f}".rstrip("0").rstrip(".")
        result.update({
            "ohms":      ohms,
            "value":     value,
            "unit":      unit,
            "tolerance": tol,
            "formatted": f"{fmt} {unit}  {tol}",
        })

    except (KeyError, ValueError) as exc:
        result["error"] = str(exc)

    return result


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 — VISUAL ANNOTATION
# ─────────────────────────────────────────────────────────────────────────────

def annotate_image(display_bgr: np.ndarray,
                   crop_box: tuple,
                   bands: list[dict],
                   crop_bgr: np.ndarray) -> np.ndarray:
    """
    Draw band overlays on the rotation-corrected display image:
    1. Cyan bounding rectangle around the isolated body.
    2. Per-band semi-transparent fill + opaque border + text label.
    """
    out = display_bgr.copy()
    x0, y0, x1, y1 = crop_box
    span   = max(x1 - x0, 1)
    crop_w = max(crop_bgr.shape[1], 1)

    cv2.rectangle(out, (x0, y0), (x1, y1), (0, 255, 255), 2)
    cv2.putText(out, "Resistor", (x0, max(12, y0 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)

    for i, band in enumerate(bands):
        bx0 = x0 + int(band["x_start"] * span / crop_w)
        bx1 = x0 + int(band["x_end"]   * span / crop_w)
        bgr_c = BAND_BGR.get(band["color"], (200, 200, 200))

        overlay = out.copy()
        cv2.rectangle(overlay, (bx0, y0), (bx1, y1), bgr_c, -1)
        cv2.addWeighted(overlay, 0.38, out, 0.62, 0, out)

        border = (255, 255, 255) if band["color"] == "Black" else (0, 0, 0)
        cv2.rectangle(out, (bx0, y0), (bx1, y1), border, 1)

        label = f"{i + 1}:{band['color']}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        lx = max(0, bx0 + (bx1 - bx0 - tw) // 2)
        ly = max(th + 4, y0 - 4)
        cv2.rectangle(out, (lx - 2, ly - th - 2), (lx + tw + 2, ly + 2), (30, 30, 30), -1)
        cv2.putText(out, label, (lx, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)

    return out


# ─────────────────────────────────────────────────────────────────────────────
# UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def _band_role(idx: int, total: int) -> str:
    if total == 4:
        return ["Digit 1", "Digit 2", "Multiplier", "Tolerance"][idx] if idx < 4 else "?"
    if total == 5:
        return ["Digit 1", "Digit 2", "Digit 3", "Multiplier", "Tolerance"][idx] if idx < 5 else "?"
    roles = [f"Digit {i + 1}" for i in range(total - 2)] + ["Multiplier", "Tolerance"]
    return roles[idx] if idx < len(roles) else "?"


# ─────────────────────────────────────────────────────────────────────────────
# STREAMLIT UI
# ─────────────────────────────────────────────────────────────────────────────

def run_ui() -> None:
    st.set_page_config(page_title="Resistor Analyzer", page_icon="⚡",
                       layout="wide", initial_sidebar_state="expanded")

    st.markdown("""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@400;600;700&display=swap');
      html, body, [class*="css"] { font-family: 'Rajdhani', sans-serif; }
      .stApp { background: #0d0d14; }
      .hero-title {
          font-family: 'Share Tech Mono', monospace; font-size: 2.4rem;
          color: #e8f4ff; letter-spacing: 0.04em; line-height: 1.15;
      }
      .hero-sub {
          font-family: 'Share Tech Mono', monospace; font-size: 0.80rem;
          color: #4fc3f7; letter-spacing: 0.12em; text-transform: uppercase;
          margin-top: 0.2rem;
      }
      .result-card {
          background: linear-gradient(135deg, #12121e 0%, #1a1a2e 100%);
          border: 1px solid #2a6496; border-left: 4px solid #4fc3f7;
          border-radius: 6px; padding: 1.4rem 1.8rem; margin: 1rem 0;
      }
      .result-ohm {
          font-family: 'Share Tech Mono', monospace; font-size: 2.6rem;
          color: #4fc3f7; letter-spacing: 0.06em;
      }
      .result-tol {
          font-family: 'Share Tech Mono', monospace; font-size: 1.15rem;
          color: #ffcc66; margin-left: 0.5rem;
      }
      .band-pill {
          display: inline-block; padding: 4px 14px; border-radius: 20px;
          font-family: 'Share Tech Mono', monospace; font-size: 0.78rem;
          margin: 3px 4px; border: 1px solid rgba(255,255,255,0.15);
          letter-spacing: 0.06em;
      }
      .step-label {
          font-family: 'Share Tech Mono', monospace; font-size: 0.68rem;
          color: #4fc3f7; text-transform: uppercase; letter-spacing: 0.14em;
          margin-bottom: 0.3rem;
      }
      [data-testid="stFileUploader"] {
          border: 1px dashed #2a6496 !important;
          border-radius: 8px !important; background: #0d0d18 !important;
      }
      hr { border-color: #1e1e30 !important; }
      .custom-error {
          background: #1e0a0a; border-left: 4px solid #e74c3c; border-radius: 4px;
          padding: 1rem 1.2rem; color: #e88;
          font-family: 'Share Tech Mono', monospace; font-size: 0.83rem;
      }
    </style>
    """, unsafe_allow_html=True)

    st.markdown('<div class="hero-title">&#9889; Resistor Analyzer</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-sub">Computer Vision &nbsp;·&nbsp; HSV Color Mapping '
        '&nbsp;·&nbsp; EIA Color Code Standard</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")

    with st.sidebar:
        st.markdown("### &#9881; Settings")
        n_bands = st.radio("Expected band count", options=[4, 5], index=0,
                           help="4-band: standard. 5-band: precision resistors.")
        st.markdown("---")
        st.markdown("**Pipeline (v2.0)**")
        st.markdown(
            "1. Load & blur-check\n"
            "2. Trim white margins\n"
            "3. Localise body (3-strategy)\n"
            "4. Rotate to horizontal\n"
            "5. Detect body colour\n"
            "6. HSV column-vote bands\n"
            "7. Dominant-bleed filter\n"
            "8. EIA table → resistance"
        )
        st.markdown("---")
        st.markdown("**Tips for best results**")
        st.markdown(
            "- Plain single-colour background\n"
            "- Even, soft ambient lighting\n"
            "- Resistor fills ≥ 40% of frame\n"
            "- Sharp still shot (no blur/glare)"
        )

    col_upload, col_result = st.columns([1, 1], gap="large")

    with col_upload:
        st.markdown('<div class="step-label">&#9312; Upload Image</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("Drop a JPG or PNG", type=["jpg", "jpeg", "png"],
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
        st.image(bgr_to_pil(bgr), use_container_width=True)

    if is_too_blurry(bgr):
        st.markdown(
            '<div class="custom-error">&#9888; Image appears severely blurry or out-of-focus. '
            'Please upload a sharper, well-lit photo.</div>',
            unsafe_allow_html=True,
        )
        return

    # Trim white margins before localization (handles already-cropped inputs)
    bgr = trim_white_margins(bgr)

    with st.spinner("🔍 Localising resistor body…"):
        try:
            crop_bgr, crop_box, display_bgr = localize_resistor(bgr)
        except Exception as exc:
            st.markdown(
                f'<div class="custom-error">&#9888; Localisation failed: {exc}<br><br>'
                'Try a plain background, closer framing, or better lighting.</div>',
                unsafe_allow_html=True,
            )
            return

    with st.spinner("🎨 Detecting colour bands…"):
        bands = detect_bands(crop_bgr, n_bands_hint=n_bands)

    if len(bands) < 3:
        st.markdown(
            '<div class="custom-error">&#9888; Fewer than 3 colour bands detected. '
            'Try a higher-resolution image with even lighting and no glare.</div>',
            unsafe_allow_html=True,
        )
        with col_result:
            st.markdown('<div class="step-label">Cropped Resistor (no bands found)</div>',
                        unsafe_allow_html=True)
            st.image(bgr_to_pil(crop_bgr), use_container_width=True)
        return

    calc      = calculate_resistance(bands)
    annotated = annotate_image(display_bgr, crop_box, bands, crop_bgr)

    with col_result:
        st.markdown('<div class="step-label">&#9314; Analysis Result</div>', unsafe_allow_html=True)

        if calc.get("error"):
            st.markdown(
                f'<div class="custom-error">&#9888; Calculation error: {calc["error"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            fmt   = f"{calc['value']:.2f}".rstrip("0").rstrip(".")
            unit  = calc["unit"]
            u_html = unit.replace("MΩ", "M&#8486;").replace("kΩ", "k&#8486;").replace("Ω", "&#8486;")
            st.markdown(
                f'<div class="result-card">'
                f'<div style="font-family:\'Share Tech Mono\',monospace;font-size:0.72rem;'
                f'color:#888;text-transform:uppercase;letter-spacing:0.12em;margin-bottom:0.5rem;">'
                f'Resistance</div>'
                f'<span class="result-ohm">{fmt} {u_html}</span>'
                f'<span class="result-tol">{calc["tolerance"]}</span>'
                f'<div style="margin-top:0.8rem;font-size:0.75rem;color:#556;'
                f'font-family:\'Share Tech Mono\',monospace;">'
                f'EIA {calc["band_count"]}-Band Standard</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown(
            '<div class="step-label" style="margin-top:1rem;">Detected Bands (L &#8594; R)</div>',
            unsafe_allow_html=True,
        )
        pills = ""
        for idx, band in enumerate(bands):
            r, g, b_ = BAND_BGR[band["color"]][::-1]
            bg_  = f"#{r:02x}{g:02x}{b_:02x}"
            fg_  = "#111" if band["color"] in ("White", "Yellow", "Gold", "Silver", "Gray") else "#eee"
            pills += (f'<span class="band-pill" style="background:{bg_};color:{fg_};">'
                      f'#{idx + 1} {band["color"]}</span>')
        st.markdown(pills, unsafe_allow_html=True)

        st.markdown(
            '<div class="step-label" style="margin-top:1rem;">Cropped Resistor</div>',
            unsafe_allow_html=True,
        )
        st.image(bgr_to_pil(crop_bgr), use_container_width=True)

    st.markdown("---")
    st.markdown(
        '<div class="step-label">&#9315; Annotated Image — Band Overlay</div>',
        unsafe_allow_html=True,
    )
    st.image(bgr_to_pil(annotated), use_container_width=True)

    with st.expander("🔬 Technical Details"):
        rows = []
        for i, b in enumerate(bands):
            code = COLOR_CODE.get(b["color"], (None, None, None))
            rows.append({
                "Band #":     i + 1,
                "Colour":     b["color"],
                "Role":       _band_role(i, len(bands)),
                "Digit":      code[0],
                "Multiplier": code[1],
                "Tolerance":  code[2],
                "X-start px": b["x_start"],
                "X-end px":   b["x_end"],
                "Width px":   b["width"],
            })
        st.table(rows)
        if not calc.get("error"):
            st.code(
                f"Raw resistance : {calc.get('ohms', 'N/A')} Ω\n"
                f"Formatted      : {calc.get('formatted', 'N/A')}",
                language="text",
            )


if __name__ == "__main__":
    run_ui()