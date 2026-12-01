"""Central orchestrator coordinating 7 specialized Python pipeline functions (NOT LLM agents)."""

from __future__ import annotations

import csv
import io
import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import requests
from PIL import Image

from demo_data import SIMULATED_DEFAULT_CENTER, get_simulated_facilities, get_simulated_roads
from vision_pipeline import (
    DetectionItem,
    FloodZone,
    VisionOutput,
    compute_water_mask,
    detect_objects,
    extract_exif_gps,
    extract_flood_zones,
    render_annotated_image,
    render_overlay_image,
)


@dataclass
class AgentStepLog:
    agent_name: str
    function_name: str
    role: str
    status: str
    runtime_ms: float
    provenance: str
    summary: str
    metrics: dict[str, Any] = field(default_factory=dict)


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in meters."""
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _norm_to_latlon(cx: float, cy: float, center_lat: float, center_lon: float) -> tuple[float, float]:
    """Project normalized image coordinate (0..1, 0..1) into ~2.4km x 1.5km reference frame."""
    lat_span = 0.014
    lon_span = 0.022
    lat = center_lat + (0.5 - cy) * lat_span
    lon = center_lon + (cx - 0.5) * lon_span
    return round(lat, 6), round(lon, 6)


def fetch_osm_facilities(center_lat: float, center_lon: float, radius_m: int = 3500) -> list[dict]:
    """Optional real OpenStreetMap Overpass query for hospitals/shelters. Returns [] on failure."""
    query = (
        f"[out:json][timeout:10];("
        f'node["amenity"="hospital"](around:{radius_m},{center_lat},{center_lon});'
        f'node["amenity"="shelter"](around:{radius_m},{center_lat},{center_lon});'
        f'node["social_facility"="shelter"](around:{radius_m},{center_lat},{center_lon});'
        f");out body 12;"
    )
    try:
        resp = requests.post("https://overpass-api.de/api/interpreter", data={"data": query}, timeout=10)
        resp.raise_for_status()
        elements = resp.json().get("elements", [])
        facilities = []
        for idx, el in enumerate(elements, start=1):
            tags = el.get("tags", {})
            amenity = tags.get("amenity") or tags.get("social_facility") or "facility"
            ftype = "hospital" if amenity == "hospital" else "shelter"
            facilities.append(
                {
                    "id": f"OSM-{idx}",
                    "name": tags.get("name", f"OSM {ftype.title()} #{idx}"),
                    "type": ftype,
                    "lat": round(float(el["lat"]), 6),
                    "lon": round(float(el["lon"]), 6),
                    "capacity": tags.get("capacity", "Unknown"),
                    "provenance": "REAL_OSM",
                }
            )
        return facilities
    except Exception:
        return []


def parse_facilities_csv(csv_bytes_or_text: str | bytes) -> list[dict]:
    """Validate and normalize a user-uploaded facilities CSV (columns: name, type, lat, lon)."""
    text = csv_bytes_or_text.decode("utf-8-sig") if isinstance(csv_bytes_or_text, bytes) else csv_bytes_or_text
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("Facilities CSV is empty.")
    cols = {c.lower().strip(): c for c in reader.fieldnames}
    required = {"name", "type", "lat", "lon"}
    if not required.issubset(cols.keys()):
        raise ValueError("Facilities CSV must include columns: name, type, lat, lon")
    facilities = []
    for idx, row in enumerate(reader):
        ftype = str(row[cols["type"]]).strip().lower()
        if ftype not in ("hospital", "shelter"):
            ftype = "shelter" if "shelter" in ftype else "hospital"
        facilities.append(
            {
                "id": f"CSV-{idx + 1}",
                "name": str(row[cols["name"]]).strip(),
                "type": ftype,
                "lat": round(float(row[cols["lat"]]), 6),
                "lon": round(float(row[cols["lon"]]), 6),
                "capacity": row[cols["capacity"]] if "capacity" in cols else "Unknown",
                "provenance": "REAL_CSV",
            }
        )
    return facilities


# ---------------------------------------------------------------------------
# 7 Specialized Python Pipeline Functions (NOT independent LLM agents)
# ---------------------------------------------------------------------------


def agent_image_analysis(after_pil: Image.Image, before_pil: Image.Image | None) -> tuple[dict, AgentStepLog]:
    """Agent 1: OpenCV HSV/LAB water segmentation & optional before/after change detection."""
    t0 = time.perf_counter()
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
        diff_img = after_rgb.copy()
        diff_img[new_water] = np.clip(
            diff_img[new_water].astype(np.float32) * 0.45 + np.array([255, 95, 20]) * 0.55, 0, 255
        ).astype(np.uint8)

    zones = extract_flood_zones(after_rgb, flood_mask)
    overlay_img = render_overlay_image(after_rgb, flood_mask, zones)
    dt = round((time.perf_counter() - t0) * 1000.0, 1)

    log = AgentStepLog(
        agent_name="Image Analysis",
        function_name="agent_image_analysis",
        role="OpenCV flood-water segmentation & before/after change mask",
        status="Completed",
        runtime_ms=dt,
        provenance="EXPERIMENTAL_HEURISTIC",
        summary=f"Segmented {flood_pct:.1f}% surface water across {len(zones)} connected zones.",
        metrics={
            "flood_coverage_pct": flood_pct,
            "before_water_pct": before_water_pct,
            "newly_inundated_pct": newly_inundated_pct,
            "zone_count": len(zones),
        },
    )
    payload = {
        "after_rgb": after_rgb,
        "flood_mask": flood_mask,
        "flood_coverage_pct": flood_pct,
        "before_water_pct": before_water_pct,
        "newly_inundated_pct": newly_inundated_pct,
        "diff_image": diff_img,
        "overlay_image": overlay_img,
        "zones": zones,
    }
    return payload, log


def agent_object_detection(
    after_rgb: np.ndarray, flood_mask: np.ndarray, conf_thresh: float
) -> tuple[dict, AgentStepLog]:
    """Agent 2: Pretrained COCO YOLO (optional) with OpenCV heuristic fallback."""
    t0 = time.perf_counter()
    detections, mode, note = detect_objects(after_rgb, flood_mask, conf_thresh=conf_thresh)
    annotated_img = render_annotated_image(after_rgb, detections)
    in_flood_count = sum(1 for d in detections if d.in_flood_zone)
    dt = round((time.perf_counter() - t0) * 1000.0, 1)

    log = AgentStepLog(
        agent_name="Object Detection",
        function_name="agent_object_detection",
        role="COCO YOLO inference or OpenCV heuristic candidate detection",
        status="Completed",
        runtime_ms=dt,
        provenance=mode,
        summary=f"Detected {len(detections)} items ({in_flood_count} inside flood mask). {note}",
        metrics={
            "total_detections": len(detections),
            "in_flood_detections": in_flood_count,
            "mode": mode,
        },
    )
    return {"detections": detections, "annotated_image": annotated_img, "mode": mode, "note": note}, log


def agent_damage_assessment(
    flood_pct: float,
    newly_inundated_pct: float | None,
    zones: list[FloodZone],
    detections: list[DetectionItem],
) -> tuple[dict, AgentStepLog]:
    """Agent 3: Experimental heuristic flood severity & damage-category breakdown."""
    t0 = time.perf_counter()
    in_flood_objs = sum(1 for d in detections if d.in_flood_zone)
    high_zones = sum(1 for z in zones if z.severity == "High")
    med_zones = sum(1 for z in zones if z.severity == "Medium")

    if flood_pct >= 35.0 or high_zones >= 2 or (newly_inundated_pct is not None and newly_inundated_pct >= 25.0):
        overall_tier = "Severe (Heuristic)"
    elif flood_pct >= 15.0 or high_zones >= 1 or in_flood_objs >= 2:
        overall_tier = "Moderate-High (Heuristic)"
    elif flood_pct >= 5.0:
        overall_tier = "Moderate (Heuristic)"
    else:
        overall_tier = "Low / Localized (Heuristic)"

    category_counts: dict[str, int] = {}
    for z in zones:
        category_counts[z.damage_category] = category_counts.get(z.damage_category, 0) + 1
    if in_flood_objs > 0:
        category_counts["Objects / Vehicles Inside Flood Mask (Heuristic)"] = in_flood_objs

    dt = round((time.perf_counter() - t0) * 1000.0, 1)
    log = AgentStepLog(
        agent_name="Damage Assessment",
        function_name="agent_damage_assessment",
        role="Heuristic severity tiering and flood damage categorization",
        status="Completed",
        runtime_ms=dt,
        provenance="EXPERIMENTAL_HEURISTIC",
        summary=f"Classified scene as {overall_tier} with {high_zones} high-severity and {med_zones} medium-severity zones.",
        metrics={"overall_tier": overall_tier, "high_zones": high_zones, "categories": category_counts},
    )
    return {"overall_tier": overall_tier, "category_counts": category_counts}, log


def agent_geospatial_intelligence(
    after_pil: Image.Image,
    zones: list[FloodZone],
    detections: list[DetectionItem],
    manual_lat: float | None,
    manual_lon: float | None,
    uploaded_facilities: list[dict] | None,
    use_osm: bool,
) -> tuple[dict, AgentStepLog]:
    """Agent 4: Resolve real GPS (EXIF / manual / CSV / OSM) or tag SIMULATED placeholder coordinates."""
    t0 = time.perf_counter()
    exif_gps = extract_exif_gps(after_pil)

    if manual_lat is not None and manual_lon is not None:
        center = (round(manual_lat, 6), round(manual_lon, 6))
        coord_source = "MANUAL_INPUT"
        is_simulated_coords = False
    elif exif_gps is not None:
        center = exif_gps
        coord_source = "EXIF_GPS"
        is_simulated_coords = False
    else:
        center = SIMULATED_DEFAULT_CENTER
        coord_source = "SIMULATED_PLACEHOLDER"
        is_simulated_coords = True

    # Project image zones & detections into geographic bounds around center
    geo_zones = []
    for z in zones:
        lat, lon = _norm_to_latlon(z.center_norm[0], z.center_norm[1], center[0], center[1])
        geo_zones.append(
            {
                "id": z.id,
                "lat": lat,
                "lon": lon,
                "area_pct": z.area_pct,
                "severity": z.severity,
                "damage_category": z.damage_category,
                "radius_m": max(110, int(math.sqrt(z.area_pct) * 145)),
                "provenance": "SIMULATED" if is_simulated_coords else "EXPERIMENTAL_HEURISTIC",
            }
        )

    geo_detections = []
    for d in detections:
        lat, lon = _norm_to_latlon(d.center_norm[0], d.center_norm[1], center[0], center[1])
        geo_detections.append(
            {
                "id": d.id,
                "label": d.label,
                "confidence": d.confidence,
                "lat": lat,
                "lon": lon,
                "in_flood_zone": d.in_flood_zone,
                "provenance": f"{d.provenance}{' + SIMULATED COORDS' if is_simulated_coords else ''}",
            }
        )

    facilities: list[dict] = []
    facility_source = "SIMULATED"
    if uploaded_facilities:
        facilities = uploaded_facilities
        facility_source = "REAL_CSV"
    elif use_osm and not is_simulated_coords:
        osm_res = fetch_osm_facilities(center[0], center[1])
        if osm_res:
            facilities = osm_res
            facility_source = "REAL_OSM"

    if not facilities:
        facilities = get_simulated_facilities(center[0], center[1])
        facility_source = "SIMULATED"

    roads = get_simulated_roads(center[0], center[1])
    dt = round((time.perf_counter() - t0) * 1000.0, 1)

    log = AgentStepLog(
        agent_name="Geospatial Intelligence",
        function_name="agent_geospatial_intelligence",
        role="Coordinate resolution (EXIF/Manual/CSV/OSM) and spatial projection",
        status="Completed",
        runtime_ms=dt,
        provenance="SIMULATED" if is_simulated_coords else "REAL_INPUT",
        summary=(
            f"Reference center ({center[0]:.4f}, {center[1]:.4f}) via {coord_source}; "
            f"facilities source: {facility_source}."
        ),
        metrics={
            "center": center,
            "coord_source": coord_source,
            "is_simulated_coords": is_simulated_coords,
            "facility_source": facility_source,
            "facility_count": len(facilities),
        },
    )
    return {
        "center": center,
        "coord_source": coord_source,
        "is_simulated_coords": is_simulated_coords,
        "facility_source": facility_source,
        "geo_zones": geo_zones,
        "geo_detections": geo_detections,
        "facilities": facilities,
        "roads": roads,
    }, log


def agent_spatial_reasoning(
    flood_mask: np.ndarray,
    geo_zones: list[dict],
    geo_detections: list[dict],
    facilities: list[dict],
    roads: list[dict],
) -> tuple[dict, AgentStepLog]:
    """Agent 5: Assess road inundation risk, priority sectors, and facility proximity."""
    t0 = time.perf_counter()
    h, w = flood_mask.shape

    road_assessments = []
    for rd in roads:
        x0n, y0n, x1n, y1n = rd["norm_box"]
        roi = flood_mask[int(y0n * h) : max(1, int(y1n * h)), int(x0n * w) : max(1, int(x1n * w))]
        overlap_pct = round(float(np.mean(roi > 0)) * 100.0, 1) if roi.size else 0.0
        if overlap_pct >= 28.0:
            status = "Potentially Inaccessible"
        elif overlap_pct >= 10.0:
            status = "Caution / Partial Water"
        else:
            status = "Likely Passable"
        road_assessments.append(
            {
                **rd,
                "flood_overlap_pct": overlap_pct,
                "status": status,
            }
        )

    priority_zones = []
    for gz in geo_zones:
        nearby_objs = sum(
            1
            for gd in geo_detections
            if _haversine_m(gz["lat"], gz["lon"], gd["lat"], gd["lon"]) <= max(350, gz["radius_m"] * 1.4)
            and gd["in_flood_zone"]
        )
        score = round(gz["area_pct"] * 2.2 + nearby_objs * 18.0 + (20.0 if gz["severity"] == "High" else 8.0), 1)

        nearest_hosp = min(
            [f for f in facilities if f["type"] == "hospital"] or facilities,
            key=lambda f: _haversine_m(gz["lat"], gz["lon"], f["lat"], f["lon"]),
        )
        dist_m = int(_haversine_m(gz["lat"], gz["lon"], nearest_hosp["lat"], nearest_hosp["lon"]))

        priority_zones.append(
            {
                **gz,
                "priority_score": score,
                "nearby_in_flood_objects": nearby_objs,
                "nearest_hospital": nearest_hosp["name"],
                "nearest_hospital_m": dist_m,
            }
        )

    priority_zones.sort(key=lambda p: p["priority_score"], reverse=True)
    dt = round((time.perf_counter() - t0) * 1000.0, 1)

    blocked_roads = sum(1 for r in road_assessments if r["status"] == "Potentially Inaccessible")
    log = AgentStepLog(
        agent_name="Spatial Reasoning",
        function_name="agent_spatial_reasoning",
        role="Road flood-overlap analysis, priority ranking, and facility distance computation",
        status="Completed",
        runtime_ms=dt,
        provenance="EXPERIMENTAL_HEURISTIC",
        summary=f"Ranked {len(priority_zones)} priority zones; flagged {blocked_roads} potentially inaccessible road corridor(s).",
        metrics={"blocked_roads": blocked_roads, "priority_zone_count": len(priority_zones)},
    )
    return {"road_assessments": road_assessments, "priority_zones": priority_zones}, log


def agent_emergency_planning(
    flood_pct: float,
    overall_tier: str,
    priority_zones: list[dict],
    road_assessments: list[dict],
    facilities: list[dict],
    geo_detections: list[dict],
    is_simulated_coords: bool,
    facility_source: str,
) -> tuple[dict, AgentStepLog]:
    """Agent 6: Generate explainable recommendations (Why, Evidence, Basis)."""
    t0 = time.perf_counter()
    recommendations: list[dict] = []

    coord_tag = "SIMULATED coordinates" if is_simulated_coords else "resolved coordinates"
    fac_tag = "SIMULATED placeholder facility data" if facility_source == "SIMULATED" else f"{facility_source} facility data"

    # 1. Priority sector dispatch
    if priority_zones:
        top = priority_zones[0]
        recommendations.append(
            {
                "category": "Priority Area Dispatch",
                "priority": "P1 - Immediate",
                "title": f"Deploy swift-water / high-clearance reconnaissance to {top['id']}",
                "why": f"{top['id']} has the highest heuristic priority score ({top['priority_score']}) due to extent and nearby objects.",
                "evidence": (
                    f"Flood zone covers {top['area_pct']:.1f}% of scene ({top['severity']} heuristic tier) "
                    f"with {top['nearby_in_flood_objects']} detected object(s) in flood mask; nearest hospital "
                    f"{top['nearest_hospital']} is ~{top['nearest_hospital_m']} m away."
                ),
                "basis": f"Experimental Heuristic + {coord_tag} + {fac_tag}",
            }
        )

    # 2. Road accessibility warning
    inaccessible = [r for r in road_assessments if r["status"] != "Likely Passable"]
    if inaccessible:
        rd_names = ", ".join(f"{r['name']} ({r['flood_overlap_pct']}% overlap)" for r in inaccessible)
        recommendations.append(
            {
                "category": "Potentially Inaccessible Roads",
                "priority": "P1 - Routing Alert",
                "title": f"Flag {len(inaccessible)} road corridor(s) as potentially impassable; reroute emergency vehicles",
                "why": "Surface water mask overlaps corridor bounding bands above safe passage heuristic thresholds.",
                "evidence": f"Affected corridors: {rd_names}.",
                "basis": "Experimental Heuristic (OpenCV flood mask x SIMULATED road corridors)",
            }
        )

    # 3. Nearby hospital / shelter staging
    shelters = [f for f in facilities if f["type"] == "shelter"]
    hospitals = [f for f in facilities if f["type"] == "hospital"]
    if shelters or hospitals:
        target_fac = (shelters[0] if shelters else hospitals[0])
        recommendations.append(
            {
                "category": "Nearby Facilities & Staging",
                "priority": "P2 - Staging",
                "title": f"Pre-stage triage & relief supplies at {target_fac['name']}",
                "why": "Provides nearest dry-perimeter staging capacity outside primary inundation plume.",
                "evidence": (
                    f"Facility type: {target_fac['type'].title()} | Capacity: {target_fac.get('capacity', 'Unknown')} | "
                    f"Location: ({target_fac['lat']:.4f}, {target_fac['lon']:.4f})."
                ),
                "basis": f"{fac_tag}",
            }
        )

    # 4. Stranded object / rescue craft support
    in_flood_objs = [d for d in geo_detections if d["in_flood_zone"]]
    if in_flood_objs:
        labels = ", ".join(sorted({d["label"] for d in in_flood_objs}))
        recommendations.append(
            {
                "category": "Suggested Resource Deployment",
                "priority": "P1 - Rescue Support",
                "title": f"Dispatch rescue boat team & drone verification for {len(in_flood_objs)} in-flood detection(s)",
                "why": "Detected objects overlap the segmented water mask, indicating potential stranded vehicles or active craft.",
                "evidence": f"Detected classes inside flood mask: {labels} ({len(in_flood_objs)} total).",
                "basis": "Model/Heuristic Object Detection + OpenCV Flood Mask Overlap",
            }
        )
    else:
        recommendations.append(
            {
                "category": "Suggested Resource Deployment",
                "priority": "P2 - Monitoring",
                "title": "Maintain aerial drone sweep & deploy rapid pump/drainage unit to largest water pocket",
                "why": "No objects overlapped the flood mask, so priority shifts to infrastructure drainage and verification.",
                "evidence": f"Overall scene water coverage is {flood_pct:.1f}% ({overall_tier}).",
                "basis": "Experimental Heuristic Rule",
            }
        )

    summary = (
        f"Heuristic assessment indicates {overall_tier} flood impact ({flood_pct:.1f}% scene water coverage). "
        f"{len(inaccessible)} simulated corridor(s) flagged for water overlap and {len(in_flood_objs)} detected object(s) "
        f"located inside the flood mask. All outputs require human field verification."
    )
    dt = round((time.perf_counter() - t0) * 1000.0, 1)

    log = AgentStepLog(
        agent_name="Emergency Planning",
        function_name="agent_emergency_planning",
        role="Rule-based explainable emergency action & resource recommendations",
        status="Completed",
        runtime_ms=dt,
        provenance="EXPERIMENTAL_HEURISTIC",
        summary=f"Generated {len(recommendations)} explainable recommendations with Why / Evidence / Basis.",
        metrics={"recommendation_count": len(recommendations)},
    )
    return {"recommendations": recommendations, "executive_summary": summary}, log


def agent_report_generation(state_bundle: dict) -> tuple[dict, AgentStepLog]:
    """Agent 7: Assemble CSV, GeoJSON FeatureCollection, and Markdown report exports."""
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    # 1. CSV export (zones + detections + recommendations unified or multi-section table)
    rows = []
    for z in state_bundle["priority_zones"]:
        rows.append(
            {
                "record_type": "flood_zone",
                "id": z["id"],
                "label": z["damage_category"],
                "severity_or_priority": z["severity"],
                "metric_pct_or_conf": z["area_pct"],
                "lat": z["lat"],
                "lon": z["lon"],
                "provenance": z["provenance"],
            }
        )
    for d in state_bundle["geo_detections"]:
        rows.append(
            {
                "record_type": "detected_object",
                "id": d["id"],
                "label": d["label"],
                "severity_or_priority": "IN_FLOOD" if d["in_flood_zone"] else "OUTSIDE_FLOOD",
                "metric_pct_or_conf": d["confidence"],
                "lat": d["lat"],
                "lon": d["lon"],
                "provenance": d["provenance"],
            }
        )
    for f in state_bundle["facilities"]:
        rows.append(
            {
                "record_type": f"facility_{f['type']}",
                "id": f["id"],
                "label": f["name"],
                "severity_or_priority": str(f.get("capacity", "Unknown")),
                "metric_pct_or_conf": "",
                "lat": f["lat"],
                "lon": f["lon"],
                "provenance": f["provenance"],
            }
        )
    csv_buf = io.StringIO()
    fieldnames = ["record_type", "id", "label", "severity_or_priority", "metric_pct_or_conf", "lat", "lon", "provenance"]
    writer = csv.DictWriter(csv_buf, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    csv_text = csv_buf.getvalue()

    # 2. GeoJSON export
    features = []
    for z in state_bundle["priority_zones"]:
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [z["lon"], z["lat"]]},
                "properties": {
                    "feature_type": "flood_zone",
                    "id": z["id"],
                    "severity": z["severity"],
                    "damage_category": z["damage_category"],
                    "area_pct": z["area_pct"],
                    "priority_score": z["priority_score"],
                    "radius_m": z["radius_m"],
                    "provenance": z["provenance"],
                },
            }
        )
    for d in state_bundle["geo_detections"]:
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [d["lon"], d["lat"]]},
                "properties": {
                    "feature_type": "detected_object",
                    "id": d["id"],
                    "label": d["label"],
                    "confidence_or_score": d["confidence"],
                    "in_flood_zone": d["in_flood_zone"],
                    "provenance": d["provenance"],
                },
            }
        )
    for f in state_bundle["facilities"]:
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [f["lon"], f["lat"]]},
                "properties": {
                    "feature_type": f"facility_{f['type']}",
                    "id": f["id"],
                    "name": f["name"],
                    "capacity": f.get("capacity", "Unknown"),
                    "provenance": f["provenance"],
                },
            }
        )
    for r in state_bundle["road_assessments"]:
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[pt[1], pt[0]] for pt in r["coords"]],
                },
                "properties": {
                    "feature_type": "road_corridor",
                    "id": r["id"],
                    "name": r["name"],
                    "status": r["status"],
                    "flood_overlap_pct": r["flood_overlap_pct"],
                    "provenance": r["provenance"],
                },
            }
        )

    geojson_obj = {
        "type": "FeatureCollection",
        "metadata": {
            "generated_utc": ts,
            "coord_source": state_bundle["coord_source"],
            "is_simulated_coords": state_bundle["is_simulated_coords"],
            "facility_source": state_bundle["facility_source"],
            "note": "Includes experimental heuristic zones and/or SIMULATED coordinates where labelled.",
        },
        "features": features,
    }
    geojson_text = json.dumps(geojson_obj, indent=2)

    # 3. Markdown report
    md_lines = [
        "# Disaster Assessment & Emergency Response Report",
        f"- **Generated:** {ts}",
        f"- **Image Source:** {state_bundle['image_source_label']}",
        f"- **Coordinate Source:** {state_bundle['coord_source']} ({'SIMULATED PLACEHOLDER' if state_bundle['is_simulated_coords'] else 'REAL/USER GPS'})",
        f"- **Facilities Source:** {state_bundle['facility_source']}",
        f"- **Object Detector:** {state_bundle['detector_mode']} — {state_bundle['detector_note']}",
        "",
        "## Honesty & Limitations Notice",
        "- Pretrained COCO YOLO (when active) is NOT trained for flood damage or structural collapse.",
        "- Flood coverage, damage categories, road status, and priority scores are **experimental heuristics** derived from OpenCV color/texture masks.",
        "- No unmeasured AI accuracy numbers are reported.",
        "",
        "## Executive Summary",
        state_bundle["executive_summary"],
        "",
        "## Key Metrics",
        f"- **Estimated Flood Coverage:** {state_bundle['flood_coverage_pct']:.2f}% (Experimental Heuristic)",
        f"- **Before-Image Water Coverage:** {state_bundle['before_water_pct'] if state_bundle['before_water_pct'] is not None else 'N/A'}%",
        f"- **Newly Inundated Area:** {state_bundle['newly_inundated_pct'] if state_bundle['newly_inundated_pct'] is not None else 'N/A'}%",
        f"- **Overall Heuristic Tier:** {state_bundle['overall_tier']}",
        f"- **Total Detected Objects:** {len(state_bundle['geo_detections'])}",
        "",
        "## Explainable Emergency Recommendations",
    ]
    for rec in state_bundle["recommendations"]:
        md_lines.extend(
            [
                f"### [{rec['priority']}] {rec['title']}",
                f"- **Category:** {rec['category']}",
                f"- **Why:** {rec['why']}",
                f"- **Evidence:** {rec['evidence']}",
                f"- **Basis:** {rec['basis']}",
                "",
            ]
        )

    md_lines.append("## Road Corridor Status (Heuristic Overlap)")
    for r in state_bundle["road_assessments"]:
        md_lines.append(
            f"- **{r['name']}** (`{r['provenance']}`): **{r['status']}** ({r['flood_overlap_pct']}% flood mask overlap)"
        )

    md_text = "\n".join(md_lines)
    dt = round((time.perf_counter() - t0) * 1000.0, 1)

    log = AgentStepLog(
        agent_name="Report Generation",
        function_name="agent_report_generation",
        role="Assemble CSV, GeoJSON, and Markdown assessment reports",
        status="Completed",
        runtime_ms=dt,
        provenance="EXPERIMENTAL_HEURISTIC",
        summary=f"Generated CSV ({len(rows)} rows), GeoJSON ({len(features)} features), and Markdown report.",
        metrics={"csv_rows": len(rows), "geojson_features": len(features)},
    )
    return {"csv_text": csv_text, "geojson_text": geojson_text, "markdown_text": md_text}, log


def run_orchestrator(
    after_pil: Image.Image,
    before_pil: Image.Image | None = None,
    image_source_label: str = "Uploaded Image",
    conf_thresh: float = 0.28,
    manual_lat: float | None = None,
    manual_lon: float | None = None,
    uploaded_facilities: list[dict] | None = None,
    use_osm: bool = False,
) -> dict[str, Any]:
    """Central orchestrator running all 7 deterministic/heuristic Python functions in sequence."""
    logs: list[AgentStepLog] = []

    p1, l1 = agent_image_analysis(after_pil, before_pil)
    logs.append(l1)

    p2, l2 = agent_object_detection(p1["after_rgb"], p1["flood_mask"], conf_thresh=conf_thresh)
    logs.append(l2)

    p3, l3 = agent_damage_assessment(
        p1["flood_coverage_pct"], p1["newly_inundated_pct"], p1["zones"], p2["detections"]
    )
    logs.append(l3)

    p4, l4 = agent_geospatial_intelligence(
        after_pil,
        p1["zones"],
        p2["detections"],
        manual_lat=manual_lat,
        manual_lon=manual_lon,
        uploaded_facilities=uploaded_facilities,
        use_osm=use_osm,
    )
    logs.append(l4)

    p5, l5 = agent_spatial_reasoning(
        p1["flood_mask"], p4["geo_zones"], p4["geo_detections"], p4["facilities"], p4["roads"]
    )
    logs.append(l5)

    p6, l6 = agent_emergency_planning(
        p1["flood_coverage_pct"],
        p3["overall_tier"],
        p5["priority_zones"],
        p5["road_assessments"],
        p4["facilities"],
        p4["geo_detections"],
        p4["is_simulated_coords"],
        p4["facility_source"],
    )
    logs.append(l6)

    bundle: dict[str, Any] = {
        "image_source_label": image_source_label,
        "after_rgb": p1["after_rgb"],
        "before_pil": before_pil,
        "flood_mask": p1["flood_mask"],
        "flood_coverage_pct": p1["flood_coverage_pct"],
        "before_water_pct": p1["before_water_pct"],
        "newly_inundated_pct": p1["newly_inundated_pct"],
        "diff_image": p1["diff_image"],
        "overlay_image": p1["overlay_image"],
        "annotated_image": p2["annotated_image"],
        "zones": p1["zones"],
        "detections": p2["detections"],
        "detector_mode": p2["mode"],
        "detector_note": p2["note"],
        "overall_tier": p3["overall_tier"],
        "category_counts": p3["category_counts"],
        "center": p4["center"],
        "coord_source": p4["coord_source"],
        "is_simulated_coords": p4["is_simulated_coords"],
        "facility_source": p4["facility_source"],
        "geo_zones": p4["geo_zones"],
        "geo_detections": p4["geo_detections"],
        "facilities": p4["facilities"],
        "road_assessments": p5["road_assessments"],
        "priority_zones": p5["priority_zones"],
        "recommendations": p6["recommendations"],
        "executive_summary": p6["executive_summary"],
    }

    p7, l7 = agent_report_generation(bundle)
    logs.append(l7)
    bundle["exports"] = p7
    bundle["agent_logs"] = logs
    bundle["total_runtime_ms"] = round(sum(x.runtime_ms for x in logs), 1)
    return bundle
