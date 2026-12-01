"""OpenCV flood segmentation, EXIF GPS extraction, and optional YOLO / heuristic object detection."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from PIL import ExifTags, Image


@dataclass
class DetectionItem:
    id: str
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    center_norm: tuple[float, float]
    in_flood_zone: bool
    provenance: str  # "MODEL_OUTPUT" or "EXPERIMENTAL_HEURISTIC"


@dataclass
class FloodZone:
    id: str
    area_pct: float
    bbox: tuple[int, int, int, int]
    center_norm: tuple[float, float]
    severity: str
    damage_category: str
    provenance: str = "EXPERIMENTAL_HEURISTIC"


@dataclass
class VisionOutput:
    flood_coverage_pct: float
    before_water_pct: float | None
    newly_inundated_pct: float | None
    flood_mask: np.ndarray
    overlay_image: np.ndarray
    annotated_image: np.ndarray
    diff_image: np.ndarray | None
    zones: list[FloodZone] = field(default_factory=list)
    detections: list[DetectionItem] = field(default_factory=list)
    detector_mode: str = "EXPERIMENTAL_HEURISTIC"
    detector_note: str = ""
    gps_coords: tuple[float, float] | None = None
    gps_source: str = "NONE"


def _dms_to_deg(dms: Any, ref: str) -> float | None:
    """Convert EXIF DMS tuple to signed decimal degrees."""
    try:
        d, m, s = [float(x) for x in dms]
        deg = d + (m / 60.0) + (s / 3600.0)
        if ref in ("S", "W"):
            deg = -deg
        return round(deg, 6)
    except Exception:
        return None


def extract_exif_gps(pil_image: Image.Image) -> tuple[float, float] | None:
    """Extract decimal (lat, lon) from image EXIF metadata if present."""
    try:
        exif = pil_image.getexif()
        if not exif:
            return None
        gps_ifd = exif.get_ifd(0x8825) if hasattr(exif, "get_ifd") else None
        if not gps_ifd:
            tag_map = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
            gps_ifd = tag_map.get("GPSInfo")
        if not isinstance(gps_ifd, dict):
            return None
        gps_tags = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}
        lat = _dms_to_deg(gps_tags.get("GPSLatitude"), gps_tags.get("GPSLatitudeRef", "N"))
        lon = _dms_to_deg(gps_tags.get("GPSLongitude"), gps_tags.get("GPSLongitudeRef", "E"))
        if lat is not None and lon is not None:
            return (lat, lon)
    except Exception:
        return None
    return None


def compute_water_mask(rgb_img: np.ndarray) -> np.ndarray:
    """Estimate water/flood pixels using HSV + LAB color & low-texture heuristics (0/255 uint8)."""
    hsv = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2LAB)
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)

    h, s, v = cv2.split(hsv)
    l_ch, a_ch, b_ch = cv2.split(lab)

    # 1) Turbid / muddy floodwater: brownish-ochre, moderate saturation, muted red/green separation
    muddy_mask = (
        (h >= 8) & (h <= 32)
        & (s >= 30) & (s <= 145)
        & (v >= 55) & (v <= 175)
        & (a_ch >= 122) & (a_ch <= 148)
        & (b_ch >= 132) & (b_ch <= 165)
    )

    # 2) Clear / deep / shadowed water: blue-teal hue or dark smooth surface
    blue_water_mask = (
        (h >= 82) & (h <= 135)
        & (s >= 35)
        & (v >= 35) & (v <= 185)
    )

    # Local texture check (water tends to have smoother local gradient than roofs/trees)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(grad_x, grad_y)
    smooth_mask = cv2.GaussianBlur(grad_mag, (11, 11), 0) < 28.0

    raw_mask = ((muddy_mask | blue_water_mask) & smooth_mask).astype(np.uint8) * 255

    # Morphological cleanup
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel_close)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel_open)
    return cleaned


def _classify_zone_heuristic(area_pct: float, overlap_with_edges: float) -> tuple[str, str]:
    """Assign experimental heuristic severity and damage category."""
    if area_pct >= 12.0:
        severity = "High"
        category = "Extensive Inundation Zone (Heuristic)"
    elif area_pct >= 4.0:
        severity = "Medium"
        category = "Moderate Flood Pocket (Heuristic)"
    else:
        severity = "Low"
        category = "Localized Pooling (Heuristic)"

    if overlap_with_edges > 0.22 and area_pct >= 3.0:
        category = "Inundated Road / Structure Zone (Heuristic)"
    return severity, category


def extract_flood_zones(rgb_img: np.ndarray, flood_mask: np.ndarray) -> list[FloodZone]:
    """Extract connected flood regions with bounding boxes and experimental heuristic categories."""
    h, w = flood_mask.shape
    total_px = float(h * w)
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 70, 160) > 0

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(flood_mask, connectivity=8)
    zones: list[FloodZone] = []
    idx = 1
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        area_pct = (area / total_px) * 100.0
        if area_pct < 0.35:
            continue
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        cx, cy = centroids[lbl]

        comp_mask = labels == lbl
        edge_density = float(np.mean(edges[comp_mask])) if area > 0 else 0.0
        severity, category = _classify_zone_heuristic(area_pct, edge_density)

        zones.append(
            FloodZone(
                id=f"FZ-{idx}",
                area_pct=round(area_pct, 2),
                bbox=(x, y, x + bw, y + bh),
                center_norm=(round(float(cx) / w, 4), round(float(cy) / h, 4)),
                severity=severity,
                damage_category=category,
            )
        )
        idx += 1

    zones.sort(key=lambda z: z.area_pct, reverse=True)
    return zones[:8]


def _heuristic_object_detection(rgb_img: np.ndarray, flood_mask: np.ndarray) -> list[DetectionItem]:
    """OpenCV fallback detector when pretrained YOLO is unavailable (labelled Experimental Heuristic)."""
    h, w, _ = rgb_img.shape
    hsv = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)

    # Look for distinct high-contrast compact objects (vehicles, boats/rafts, roof/debris clusters)
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    # Bright/saturated small-to-medium blobs (rescue craft, vehicles, bright roofs)
    bright_or_vivid = (((v_ch > 185) & (s_ch < 60)) | (s_ch > 125)).astype(np.uint8) * 255
    edges = cv2.Canny(gray, 90, 200)
    combined = cv2.bitwise_or(bright_or_vivid, edges)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    items: list[DetectionItem] = []
    det_idx = 1

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 220 or area > (h * w * 0.08):
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        # Skip watermark text strip at very top-left
        if y < 38 and x < 360:
            continue
        aspect = max(bw, bh) / max(1, min(bw, bh))
        if aspect > 5.0:
            continue

        cx = x + bw // 2
        cy = y + bh // 2
        roi_flood = flood_mask[max(0, y) : min(h, y + bh), max(0, x) : min(w, x + bw)]
        flood_ratio = float(np.mean(roi_flood > 0)) if roi_flood.size else 0.0
        in_flood = flood_ratio >= 0.25

        roi_hsv = hsv[max(0, y) : min(h, y + bh), max(0, x) : min(w, x + bw)]
        mean_h = float(np.mean(roi_hsv[:, :, 0])) if roi_hsv.size else 0.0
        mean_s = float(np.mean(roi_hsv[:, :, 1])) if roi_hsv.size else 0.0

        if area > 4500:
            label = "structure_cluster"
            score = 0.56
        elif in_flood and mean_h <= 24 and mean_s > 110:
            label = "rescue_craft_candidate"
            score = 0.64
        elif in_flood:
            label = "vehicle_or_debris_candidate"
            score = 0.58
        else:
            label = "vehicle_candidate"
            score = 0.52

        items.append(
            DetectionItem(
                id=f"OBJ-{det_idx}",
                label=label,
                confidence=round(score, 2),
                bbox=(x, y, x + bw, y + bh),
                center_norm=(round(cx / w, 4), round(cy / h, 4)),
                in_flood_zone=in_flood,
                provenance="EXPERIMENTAL_HEURISTIC",
            )
        )
        det_idx += 1
        if det_idx > 14:
            break

    return items


def detect_objects(rgb_img: np.ndarray, flood_mask: np.ndarray, conf_thresh: float = 0.28) -> tuple[list[DetectionItem], str, str]:
    """Run pretrained COCO YOLOv8n if available; otherwise fall back cleanly to OpenCV heuristics."""
    h, w, _ = rgb_img.shape
    try:
        from ultralytics import YOLO  # type: ignore

        model = YOLO("yolov8n.pt")
        results = model.predict(rgb_img, conf=conf_thresh, verbose=False)
        items: list[DetectionItem] = []
        idx = 1
        for res in results:
            if res.boxes is None:
                continue
            for box in res.boxes:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                cls_id = int(box.cls[0].item())
                label = str(model.names.get(cls_id, f"class_{cls_id}"))
                conf = round(float(box.conf[0].item()), 2)
                roi = flood_mask[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
                in_flood = bool(np.mean(roi > 0) >= 0.25) if roi.size else False
                items.append(
                    DetectionItem(
                        id=f"YOLO-{idx}",
                        label=label,
                        confidence=conf,
                        bbox=(x1, y1, x2, y2),
                        center_norm=(round(((x1 + x2) / 2.0) / w, 4), round(((y1 + y2) / 2.0) / h, 4)),
                        in_flood_zone=in_flood,
                        provenance="MODEL_OUTPUT",
                    )
                )
                idx += 1
        note = (
            "Pretrained COCO YOLOv8n ran locally. Note: COCO YOLO detects everyday classes "
            "(person, car, truck, boat, etc.) and is NOT trained on flood damage."
        )
        return items, "MODEL_OUTPUT", note
    except Exception as exc:
        items = _heuristic_object_detection(rgb_img, flood_mask)
        note = (
            f"Pretrained YOLO unavailable ({type(exc).__name__}); using clearly labelled "
            "OpenCV experimental heuristic detector fallback."
        )
        return items, "EXPERIMENTAL_HEURISTIC", note


def render_overlay_image(rgb_img: np.ndarray, flood_mask: np.ndarray, zones: list[FloodZone]) -> np.ndarray:
    """Create translucent flood-mask overlay image with zone labels."""
    overlay = rgb_img.copy()
    tint = np.zeros_like(rgb_img)
    tint[flood_mask > 0] = (255, 122, 26)  # Highlight flood mask in orange-amber
    blended = cv2.addWeighted(overlay, 0.70, tint, 0.30, 0)

    contours, _ = cv2.findContours(flood_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(blended, contours, -1, (255, 190, 90), 2)

    for z in zones:
        x1, y1, x2, y2 = z.bbox
        cv2.rectangle(blended, (x1, y1), (x2, y2), (56, 189, 248), 2)
        cv2.putText(
            blended,
            f"{z.id} ({z.area_pct:.1f}% | {z.severity})",
            (x1 + 4, max(20, y1 + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return blended


def render_annotated_image(rgb_img: np.ndarray, detections: list[DetectionItem]) -> np.ndarray:
    """Draw bounding boxes, labels, and confidence/score on image."""
    annotated = rgb_img.copy()
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        color = (255, 122, 26) if det.in_flood_zone else (56, 189, 248)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        tag = f"{det.label} {det.confidence:.2f}"
        if det.in_flood_zone:
            tag += " [IN FLOOD]"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        y_top = max(0, y1 - th - 8)
        cv2.rectangle(annotated, (x1, y_top), (x1 + tw + 8, y_top + th + 8), color, -1)
        cv2.putText(
            annotated,
            tag,
            (x1 + 4, y_top + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (11, 20, 38),
            1,
            cv2.LINE_AA,
        )
    return annotated


def run_vision_pipeline(
    after_pil: Image.Image,
    before_pil: Image.Image | None = None,
    conf_thresh: float = 0.28,
) -> VisionOutput:
    """Execute OpenCV flood segmentation, optional before/after comparison, and object detection."""
    after_rgb = np.array(after_pil.convert("RGB"))
    flood_mask = compute_water_mask(after_rgb)
    flood_pct = round(float(np.mean(flood_mask > 0)) * 100.0, 2)

    before_water_pct = None
    newly_inundated_pct = None
    diff_img = None

    if before_pil is not None:
        before_resized = before_pil.convert("RGB").resize((after_rgb.shape[1], after_rgb.shape[0]))
        before_rgb = np.array(before_resized)
        before_mask = compute_water_mask(before_rgb)
        before_water_pct = round(float(np.mean(before_mask > 0)) * 100.0, 2)

        new_water = (flood_mask > 0) & (before_mask == 0)
        newly_inundated_pct = round(float(np.mean(new_water)) * 100.0, 2)

        # Build visual difference highlight
        diff_img = after_rgb.copy()
        diff_img[new_water] = np.clip(
            diff_img[new_water].astype(np.float32) * 0.45 + np.array([255, 95, 20]) * 0.55,
            0,
            255,
        ).astype(np.uint8)

    zones = extract_flood_zones(after_rgb, flood_mask)
    detections, det_mode, det_note = detect_objects(after_rgb, flood_mask, conf_thresh=conf_thresh)
    overlay_img = render_overlay_image(after_rgb, flood_mask, zones)
    annotated_img = render_annotated_image(after_rgb, detections)

    gps = extract_exif_gps(after_pil)
    gps_source = "EXIF_GPS" if gps is not None else "NONE"

    return VisionOutput(
        flood_coverage_pct=flood_pct,
        before_water_pct=before_water_pct,
        newly_inundated_pct=newly_inundated_pct,
        flood_mask=flood_mask,
        overlay_image=overlay_img,
        annotated_image=annotated_img,
        diff_image=diff_img,
        zones=zones,
        detections=detections,
        detector_mode=det_mode,
        detector_note=det_note,
        gps_coords=gps,
        gps_source=gps_source,
    )


def pil_to_png_bytes(rgb_array: np.ndarray) -> bytes:
    """Encode an RGB uint8 numpy image to PNG bytes for Streamlit downloads."""
    buf = io.BytesIO()
    Image.fromarray(rgb_array).save(buf, format="PNG")
    return buf.getvalue()
