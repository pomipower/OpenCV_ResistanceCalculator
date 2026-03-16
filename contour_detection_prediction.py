"""
Resistor Color Code Reader - Streamlit App
Author: (Senior CV Engineer style)
Date: 2026-03-15

This Streamlit app accepts a single resistor photo, isolates the resistor body,
rotates it to horizontal, segments vertical color bands using KMeans in HSV
space, maps the detected band colors to EIA color codes, decodes the resistance
value and tolerance, and visualizes intermediate processing steps.

Key CV steps:
 - Gaussian blur -> Canny edges -> contour selection for resistor localization
 - minAreaRect-based rotation to align resistor horizontally
 - Sample central strip, cluster HSV pixels with KMeans to find color clusters
 - Per-column cluster voting to locate vertical band runs
 - Map cluster HSV centers to the nearest standard color by HSV distance
"""

import streamlit as st
import numpy as np
import cv2
from sklearn.cluster import KMeans
from collections import Counter
import math
from typing import Tuple, List, Dict

# -------------------------
# Utility / mapping tables
# -------------------------

# Standard EIA color values (RGB) as rough reference for mapping cluster centers.
# Values chosen to represent typical paint colors; mapping is done via HSV distance.
EIA_RGB = {
    "black": (0, 0, 0),
    "brown": (150, 75, 0),
    "red": (255, 0, 0),
    "orange": (255, 165, 0),
    "yellow": (255, 255, 0),
    "green": (0, 128, 0),
    "blue": (0, 0, 255),
    "violet": (148, 0, 211),
    "gray": (128, 128, 128),
    "white": (255, 255, 255),
    "gold": (212, 175, 55),
    "silver": (192, 192, 192),
}

# Digit mapping for color->digit
COLOR_TO_DIGIT = {
    "black": 0, "brown": 1, "red": 2, "orange": 3, "yellow": 4,
    "green": 5, "blue": 6, "violet": 7, "gray": 8, "white": 9
}

# Multiplier mapping (color -> 10^n). gold/silver are fractional multipliers.
COLOR_TO_MULTIPLIER = {
    "black": 1, "brown": 10, "red": 100, "orange": 1_000,
    "yellow": 10_000, "green": 100_000, "blue": 1_000_000, "violet": 10_000_000,
    "gray": 100_000_000, "white": 1_000_000_000,
    "gold": 0.1, "silver": 0.01
}

# Tolerance mapping
COLOR_TO_TOLERANCE = {
    "brown": 1.0, "red": 2.0, "green": 0.5, "blue": 0.25,
    "violet": 0.1, "gray": 0.05, "gold": 5.0, "silver": 10.0
}
# default if none present
DEFAULT_TOLERANCE = 20.0

# Convert the EIA_RGB dictionary to HSV centers for distance mapping
def rgb_to_hsv_tuple(rgb):
    arr = np.uint8([[list(rgb)]])  # BGR not needed here since cv2 uses BGR by default,
    bgr = np.array([[[rgb[2], rgb[1], rgb[0]]]], dtype=np.uint8)  # convert RGB->BGR for cv2
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[0, 0]  # H, S, V
    return tuple(int(x) for x in hsv)

EIA_HSV = {name: rgb_to_hsv_tuple(rgb) for name, rgb in EIA_RGB.items()}

# -------------------------
# CV + processing functions
# -------------------------

def load_image_from_upload(uploaded_file) -> np.ndarray:
    """Load image from Streamlit upload into BGR OpenCV ndarray."""
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    return img

def load_image_from_path(path: str) -> np.ndarray:
    """Load image from disk path (BGR)."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    return img

def ensure_color(img: np.ndarray) -> np.ndarray:
    """Ensure image has 3 channels."""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img

def find_resistor_contour(img_bgr: np.ndarray, debug=False) -> Tuple[np.ndarray, dict]:
    """
    Locate the resistor body using edge detection and contour filtering.
    Returns the best contour and metadata (minAreaRect).
    """
    img = img_bgr.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # mild blur to reduce noise
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    # adaptive equalization to handle lighting
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    eq = clahe.apply(blur)
    edges = cv2.Canny(eq, 40, 120)
    # dilate edges to close gaps
    kernel = np.ones((3,3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No contours found - image may be too blurry or empty.")
    # Choose the contour with largest area and elongated shape (aspect ratio)
    best = None
    best_score = -1
    best_rect = None
    img_area = img.shape[0] * img.shape[1]
    for c in contours:
        area = cv2.contourArea(c)
        if area < 0.0005 * img_area:  # skip tiny
            continue
        rect = cv2.minAreaRect(c)
        width, height = rect[1]
        if width == 0 or height == 0:
            continue
        aspect = max(width, height) / (min(width, height) + 1e-6)
        # prefer large and elongated shapes
        score = area * aspect
        if score > best_score:
            best_score = score
            best = c
            best_rect = rect
    if best is None:
        raise ValueError("Couldn't find a suitable resistor contour.")
    meta = {"rect": best_rect}
    return best, meta, {"gray": gray, "blur": blur, "edges": edges, "eq": eq}

def rotate_and_crop(img_bgr: np.ndarray, rect) -> Tuple[np.ndarray, np.ndarray]:
    """
    Rotate the image so that the minAreaRect is horizontal and crop tightly with padding.
    Returns cropped_rotated_img and rotation matrix (for future mapping).
    """
    box = cv2.boxPoints(rect)
    box = np.int0(box)
    center = tuple(map(int, rect[0]))
    width, height = rect[1]
    if width < height:
        angle = rect[2] + 90
        new_w, new_h = int(height), int(width)
    else:
        angle = rect[2]
        new_w, new_h = int(width), int(height)
    # rotation matrix
    M = cv2.getRotationMatrix2D(rect[0], angle, 1.0)
    h, w = img_bgr.shape[:2]
    rotated = cv2.warpAffine(img_bgr, M, (w, h), flags=cv2.INTER_CUBIC)
    # compute new bounding box center and crop
    cx, cy = int(rect[0][0]), int(rect[0][1])
    # crop with some padding
    pad_x = int(new_w * 0.2) + 2
    pad_y = int(new_h * 0.4) + 2
    x1 = max(0, int(cx - new_w//2) - pad_x)
    y1 = max(0, int(cy - new_h//2) - pad_y)
    x2 = min(rotated.shape[1], int(cx + new_w//2) + pad_x)
    y2 = min(rotated.shape[0], int(cy + new_h//2) + pad_y)
    cropped = rotated[y1:y2, x1:x2].copy()
    return cropped, M, (x1, y1, x2, y2)

def hsv_kmeans_segmentation(crop_bgr: np.ndarray, n_clusters=6, sample_fraction=0.7) -> dict:
    """
    Cluster pixel colors in the central region using KMeans in HSV.
    Returns cluster labels map, cluster centers (HSV), KMeans object and visualization.
    """
    h, w = crop_bgr.shape[:2]
    # focus on central horizontal strip to avoid leads/background
    strip_h = max(10, int(h * 0.5))
    y1 = h // 2 - strip_h//2
    y2 = y1 + strip_h
    strip = crop_bgr[y1:y2, :]
    hsv_strip = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    # sample pixels for clustering to speed up
    pixels = hsv_strip.reshape(-1, 3).astype(np.float32)
    if sample_fraction < 1.0:
        rng = np.random.default_rng(42)
        idx = rng.choice(pixels.shape[0], size=int(pixels.shape[0]*sample_fraction), replace=False)
        sample = pixels[idx]
    else:
        sample = pixels
    # KMeans (on HSV)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    kmeans.fit(sample)
    # assign full strip pixels to nearest cluster
    labels = kmeans.predict(pixels).reshape(hsv_strip.shape[0], hsv_strip.shape[1])
    # create full image label map by predicting for all crop pixels (use cropped hsv)
    hsv_full = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    full_labels = kmeans.predict(hsv_full).reshape(crop_bgr.shape[0], crop_bgr.shape[1])
    centers = kmeans.cluster_centers_.astype(int)  # HSV centers
    return {
        "labels_strip": labels,
        "labels_full": full_labels,
        "centers": centers,
        "kmeans": kmeans,
        "strip_coords": (y1, y2)
    }

def map_hsv_to_eia(hsv_tuple: Tuple[int,int,int]) -> str:
    """
    Map an HSV triple to the nearest EIA color name using Euclidean distance in HSV space.
    Returns the color name as a string.
    """
    min_dist = float("inf")
    best = None
    h1, s1, v1 = hsv_tuple
    for name, (h2, s2, v2) in EIA_HSV.items():
        # Hue is circular - convert difference appropriately
        dh = min(abs(int(h1) - int(h2)), 180 - abs(int(h1) - int(h2)))  # Hue range 0-180 in OpenCV
        ds = int(s1) - int(s2)
        dv = int(v1) - int(v2)
        dist = math.sqrt(dh*dh + ds*ds + dv*dv)
        if dist < min_dist:
            min_dist = dist
            best = name
    return best

def detect_vertical_band_runs(labels_per_col: np.ndarray, min_run_frac=0.03) -> List[dict]:
    """
    Given a per-column label array (length = width), detect contiguous runs of same label.
    Filters runs that are too narrow (< min_run_frac*width).
    Returns list of dicts: {'label': int, 'x1': int, 'x2': int, 'width': int}
    """
    w = len(labels_per_col)
    runs = []
    start = 0
    for i in range(1, w+1):
        if i == w or labels_per_col[i] != labels_per_col[start]:
            run_label = int(labels_per_col[start])
            runs.append({"label": run_label, "x1": start, "x2": i-1, "width": i-start})
            start = i
    # filter narrow runs
    filtered = [r for r in runs if r["width"] >= max(1, int(min_run_frac * w))]
    return filtered

def per_column_label_vote(labels_strip: np.ndarray) -> np.ndarray:
    """
    For each column in the strip labels array, compute the most common label (mode).
    Returns 1D label per column.
    """
    h, w = labels_strip.shape
    col_labels = np.zeros(w, dtype=int)
    for col in range(w):
        col_vals = labels_strip[:, col]
        # mode
        cnt = Counter(int(x) for x in col_vals)
        most_label, _ = cnt.most_common(1)[0]
        col_labels[col] = most_label
    return col_labels

def decode_bands_to_resistance(mapped_colors: List[str]) -> Tuple[float, float, str]:
    """
    Given a list of mapped color names (left-to-right), determine if it's 4-band or 5-band
    and compute resistance value and tolerance. Returns (value_ohms, tolerance_percent, formula_str)
    """
    # remove any 'background' encoded names if necessary (none here)
    colors = mapped_colors.copy()
    # Determine orientation: tolerance (gold/silver/brown) is usually last (rightmost)
    # If rightmost color is not a known tolerance color but leftmost is, flip
    possible_tolerance_colors = set(COLOR_TO_TOLERANCE.keys())
    if len(colors) >= 1 and colors[-1] in possible_tolerance_colors:
        orientation = "normal"
    elif len(colors) >= 1 and colors[0] in possible_tolerance_colors:
        orientation = "flipped"
        colors = list(reversed(colors))
    else:
        orientation = "unknown"

    # Filter colors to only EIA standard ones (some mapping may produce background; we assume it didn't)
    # Decide band count: if len(colors) >= 5 -> assume 5-band; otherwise 4-band
    # But sometimes KMeans finds extra runs; we try to heuristically pick the middle group runs.
    n = len(colors)
    if n >= 5:
        # take last 5 that look like band colors (common case).
        # We'll attempt to identify the core 4- or 5-band sequences by scanning:
        # Prefer 5-band if at least 5 valid digit/multiplier/tolerance mappings present.
        chosen = colors[-5:]
        # Interpret as: d1, d2, d3, multiplier, tolerance
        # validate digits
        try:
            d1 = COLOR_TO_DIGIT[chosen[0]]
            d2 = COLOR_TO_DIGIT[chosen[1]]
            d3 = COLOR_TO_DIGIT[chosen[2]]
            mult = COLOR_TO_MULTIPLIER[chosen[3]]
            tol = COLOR_TO_TOLERANCE.get(chosen[4], DEFAULT_TOLERANCE)
            value = (d1*100 + d2*10 + d3) * mult
            return float(value), float(tol), f"{chosen[0]} {chosen[1]} {chosen[2]} {chosen[3]} {chosen[4]}"
        except Exception:
            pass
    # fallback to 4-band
    if n >= 4:
        chosen = colors[-4:]
        try:
            d1 = COLOR_TO_DIGIT[chosen[0]]
            d2 = COLOR_TO_DIGIT[chosen[1]]
            mult = COLOR_TO_MULTIPLIER[chosen[2]]
            tol = COLOR_TO_TOLERANCE.get(chosen[3], DEFAULT_TOLERANCE)
            value = (d1*10 + d2) * mult
            return float(value), float(tol), f"{chosen[0]} {chosen[1]} {chosen[2]} {chosen[3]}"
        except Exception:
            pass
    # We couldn't decode reliably
    raise ValueError("Unable to deduce resistor band sequence confidently.")

def human_readable_ohms(value_ohms: float) -> str:
    """
    Format numeric ohm value into human-friendly string with SI suffix.
    """
    abs_v = abs(value_ohms)
    if abs_v >= 1e6:
        return f"{value_ohms/1e6:.3g} MΩ"
    if abs_v >= 1e3:
        return f"{value_ohms/1e3:.3g} kΩ"
    return f"{value_ohms:.3g} Ω"

def annotate_detected_bands_on_image(orig_img: np.ndarray, crop_box: Tuple[int,int,int,int],
                                     band_runs: List[dict], mapped_colors: List[str]) -> np.ndarray:
    """
    Draw rectangles around detected bands on the original image using crop coordinates.
    crop_box contains (x1,y1,x2,y2) used while cropping. band_runs are given in crop coordinates.
    """
    annotated = orig_img.copy()
    x1c, y1c, _, _ = crop_box
    h, w = annotated.shape[:2]
    # choose contrasting text color
    for i, br in enumerate(band_runs):
        x1 = x1c + br["x1"]
        x2 = x1c + br["x2"]
        y1 = y1c
        y2 = y1c + (orig_img.shape[0]//6 if orig_img.shape[0]//6>10 else 20)  # small height visual
        # Draw thick rectangle around band (up/down scaled to full crop height)
        cv2.rectangle(annotated, (x1, y1c), (x2, y1c + (y2 - y1)), (0,255,0), 2)
        # Put color name
        color_name = mapped_colors[i] if i < len(mapped_colors) else "?"
        cv2.putText(annotated, color_name, (x1, max(5, y1c-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1, cv2.LINE_AA)
    return annotated

# -------------------------
# Streamlit UI
# -------------------------

st.set_page_config(page_title="Resistor Color Code Reader", layout="wide")
st.title("Resistor Color Code Reader (Streamlit + OpenCV + KMeans)")

col1, col2 = st.columns([1, 1])

with col1:
    st.header("Upload")
    uploaded = st.file_uploader("Upload resistor image (JPG/PNG)", type=["jpg","jpeg","png"])
    use_sample = st.checkbox("Use sample image from /mnt/data/testresistor.jpg", value=True)
    n_clusters = st.slider("KMeans clusters (increase if bands blend with background)", 3, 10, 6)
    min_run_frac = st.slider("Minimum band width fraction (filter tiny runs)", 0.01, 0.2, 0.03, step=0.01)
    run_button = st.button("Process Image")

with col2:
    st.header("Results & Intermediate Outputs")
    # placeholders for images
    orig_placeholder = st.empty()
    crop_placeholder = st.empty()
    intermediate1 = st.empty()
    intermediate2 = st.empty()
    segmentation_placeholder = st.empty()
    annotated_placeholder = st.empty()
    result_text = st.empty()

# load image (either uploaded or sample)
img_bgr = None
if uploaded is None and use_sample:
    try:
        img_bgr = load_image_from_path("/mnt/data/testresistor.jpg")
        if img_bgr is None:
            # fallback: try other developer-specified paths
            img_bgr = load_image_from_path("/mnt/data/1k.jpg")
    except Exception:
        img_bgr = None
elif uploaded is not None:
    try:
        img_bgr = load_image_from_upload(uploaded)
    except Exception as e:
        st.error(f"Failed to read uploaded image: {e}")

if img_bgr is not None:
    # Show original image
    orig_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    orig_placeholder.image(orig_rgb, caption="Original image", use_column_width=True)

# Don't run unless user clicks or if auto sample present and run_button True
if run_button and img_bgr is None:
    st.error("No image available. Please upload or enable sample image.")
elif run_button and img_bgr is not None:
    try:
        img_bgr = ensure_color(img_bgr)
        # Step 1: resistor localization
        contour, meta, intermediates = find_resistor_contour(img_bgr)
        # draw detected contour for debug view
        debug_draw = img_bgr.copy()
        cv2.drawContours(debug_draw, [contour], -1, (0,255,0), 2)
        intermediate1.image(cv2.cvtColor(debug_draw, cv2.COLOR_BGR2RGB), caption="Contour detection (green)", use_column_width=True)
        # Step 2: rotate & crop
        crop, M, crop_box = rotate_and_crop(img_bgr, meta["rect"])
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        crop_placeholder.image(crop_rgb, caption="Rotated & Cropped resistor", use_column_width=True)
        # Show grayscale, blur, edges
        inter_vis = np.hstack([
            cv2.cvtColor(intermediates["gray"], cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(intermediates["eq"], cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(intermediates["edges"], cv2.COLOR_GRAY2BGR)
        ])
        intermediate2.image(cv2.cvtColor(inter_vis, cv2.COLOR_BGR2RGB), caption="Gray | CLAHE eq | Canny edges", use_column_width=True)
        # Step 3: HSV KMeans segmentation
        seg = hsv_kmeans_segmentation(crop, n_clusters=n_clusters)
        labels_strip = seg["labels_strip"]
        labels_full = seg["labels_full"]
        centers = seg["centers"]
        # visualize centers mapped to EIA colors
        centers_names = [map_hsv_to_eia(tuple(c)) for c in centers]
        st.write("KMeans cluster centers (HSV) mapped to nearest EIA color:", centers_names)
        # Per column voting
        col_labels = per_column_label_vote(labels_strip)
        # detect runs
        runs = detect_vertical_band_runs(col_labels, min_run_frac=min_run_frac)
        # Compute mapped color per run by using cluster center of that label
        mapped_colors = []
        for r in runs:
            lbl = r["label"]
            hsv_center = tuple(int(x) for x in centers[lbl])
            name = map_hsv_to_eia(hsv_center)
            mapped_colors.append(name)
        # If too few runs found, try lenient filter and reduce min_run
        if len(mapped_colors) < 3:
            st.warning("Too few band runs detected; trying a lenient run filter.")
            runs = detect_vertical_band_runs(col_labels, min_run_frac=0.01)
            mapped_colors = [map_hsv_to_eia(tuple(int(x) for x in centers[r["label"]])) for r in runs]
        # prepare visualization for segmentation: color each cluster by its mapped EIA color RGB
        seg_vis = np.zeros_like(crop)
        for i in range(crop.shape[0]):
            for j in range(crop.shape[1]):
                lab = labels_full[i, j]
                # map cluster center to nearest EIA -> get RGB
                name = map_hsv_to_eia(tuple(int(x) for x in centers[lab]))
                rgb = EIA_RGB.get(name, (0,0,0))
                seg_vis[i, j, 0] = rgb[2]  # B
                seg_vis[i, j, 1] = rgb[1]
                seg_vis[i, j, 2] = rgb[0]
        segmentation_placeholder.image(cv2.cvtColor(seg_vis, cv2.COLOR_BGR2RGB), caption="Segmentation visualization (clusters -> nearest EIA color)", use_column_width=True)
        # Now decode bands
        # Filter runs that lie in the central 90% horizontally to avoid lead regions
        crop_h, crop_w = crop.shape[:2]
        central_left = int(0.02 * crop_w)
        central_right = int(0.98 * crop_w)
        filtered_runs = [r for r in runs if r["x1"] >= central_left and r["x2"] <= central_right]
        if not filtered_runs:
            filtered_runs = runs  # fallback
        # recompute mapped colors after filtering
        mapped_colors = [map_hsv_to_eia(tuple(int(x) for x in centers[r["label"]])) for r in filtered_runs]
        # Attempt to decode
        value_ohms, tol_pct, formula = decode_bands_to_resistance(mapped_colors)
        pretty = human_readable_ohms(value_ohms)
        result_str = f"Detected colors (left→right): {', '.join(mapped_colors)}\nDecoded: {pretty}  ±{tol_pct}%\nBand sequence used: {formula}"
        result_text.success(result_str)
        # Annotate original image with band boxes
        annotated = annotate_detected_bands_on_image(img_bgr, crop_box, filtered_runs, mapped_colors)
        annotated_placeholder.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Annotated original image with detected bands", use_column_width=True)
        # final numeric output
        st.markdown(f"### Final result: **{pretty} ±{tol_pct}%**")
    except Exception as e:
        st.error(f"Processing failed: {e}")
        st.stop()
else:
    st.info("Upload a resistor photo and press 'Process Image' (or use sample).")