"""Synthetic before/after flood scene generator and simulated placeholder GIS data."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

# Placeholder reference center (explicitly tagged SIMULATED everywhere in UI/map/reports)
SIMULATED_DEFAULT_CENTER = (13.0827, 80.2707)


def _draw_base_scene(width: int = 960, height: int = 540, seed: int = 42) -> np.ndarray:
    """Create a deterministic synthetic aerial neighborhood (RGB uint8)."""
    rng = np.random.default_rng(seed)
    img = np.zeros((height, width, 3), dtype=np.uint8)

    # Terrain grass / ground base with subtle variation
    img[:, :] = (66, 108, 62)
    noise = rng.integers(-10, 11, size=(height, width, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Normal river channel along left-diagonal
    river_pts = np.array(
        [[0, 90], [210, 130], [380, 240], [500, 410], [560, 540], [430, 540], [360, 410], [220, 250], [0, 195]],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [river_pts], (35, 92, 138))

    # Main asphalt road network (horizontal + vertical avenue)
    cv2.rectangle(img, (0, 270), (width, 325), (68, 74, 84), -1)
    cv2.rectangle(img, (575, 0), (630, height), (68, 74, 84), -1)
    # Road lane dashes
    for x in range(20, width, 45):
        cv2.line(img, (x, 297), (x + 22, 297), (210, 210, 190), 2)
    for y in range(20, height, 45):
        cv2.line(img, (602, y), (602, y + 22), (210, 210, 190), 2)

    # Bridge / causeway crossing river on main road
    cv2.rectangle(img, (320, 268), (445, 327), (95, 100, 108), -1)

    # Residential / commercial building roofs (terracotta, slate, light concrete)
    buildings = [
        (110, 355, 200, 425, (168, 92, 72)),
        (225, 360, 320, 440, (186, 178, 165)),
        (465, 135, 555, 225, (152, 82, 68)),
        (665, 85, 775, 185, (188, 184, 172)),
        (670, 355, 795, 455, (140, 152, 168)),
        (820, 120, 915, 225, (175, 98, 76)),
        (825, 360, 920, 445, (192, 186, 176)),
        (120, 40, 230, 105, (170, 164, 152)),
    ]
    for x1, y1, x2, y2, color in buildings:
        cv2.rectangle(img, (x1 + 5, y1 + 5), (x2 + 5, y2 + 5), (40, 62, 38), -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (45, 48, 55), 2)

    # Trees / parks
    trees = [(85, 230), (145, 240), (505, 80), (740, 245), (860, 250), (495, 470), (760, 505), (900, 500)]
    for cx, cy in trees:
        cv2.circle(img, (cx, cy), 18, (36, 82, 42), -1)
        cv2.circle(img, (cx - 4, cy - 4), 10, (52, 105, 55), -1)

    # Normal dry-day vehicles on road
    vehicles = [
        (690, 278, 728, 294, (220, 225, 230)),
        (780, 302, 818, 318, (205, 65, 55)),
        (585, 140, 600, 178, (235, 195, 65)),
    ]
    for x1, y1, x2, y2, color in vehicles:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (30, 30, 35), 1)

    return img


def generate_synthetic_flood_scene(width: int = 960, height: int = 540) -> tuple[Image.Image, Image.Image]:
    """Return (before_pil, after_pil) synthetic aerial flood scene images."""
    before = _draw_base_scene(width=width, height=height, seed=42)
    after = before.copy()

    # Create muddy / turbid floodwater inundation mask covering low-lying left/center & road segment
    flood_mask = np.zeros((height, width), dtype=np.uint8)
    main_plume = np.array(
        [
            [0, 60],
            [270, 95],
            [495, 165],
            [645, 255],
            [680, 360],
            [625, 495],
            [560, 540],
            [0, 540],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(flood_mask, [main_plume], 255)

    # Secondary isolated flood pocket on eastern low-lying road/block
    east_pocket = np.array(
        [[690, 262], [860, 265], [885, 345], [765, 395], [680, 335]],
        dtype=np.int32,
    )
    cv2.fillPoly(flood_mask, [east_pocket], 255)

    # Feather edges slightly for realistic transition
    flood_alpha = cv2.GaussianBlur(flood_mask.astype(np.float32) / 255.0, (21, 21), 0)

    # Muddy brown-teal floodwater texture
    rng = np.random.default_rng(99)
    water_layer = np.zeros_like(after, dtype=np.float32)
    water_layer[:, :] = (118, 98, 72)  # turbid brown-ochre in RGB
    ripples = rng.normal(0, 7.0, size=(height, width, 1)).astype(np.float32)
    water_layer = np.clip(water_layer + ripples, 0, 255)

    # Deeper channel stays slightly darker teal-brown
    deep_mask = (before[:, :, 2] > 115) & (before[:, :, 0] < 60)
    water_layer[deep_mask] = (62, 86, 98)

    alpha_3 = np.repeat(flood_alpha[:, :, None] * 0.84, 3, axis=2)
    after = np.clip(after.astype(np.float32) * (1.0 - alpha_3) + water_layer * alpha_3, 0, 255).astype(np.uint8)

    # Add stranded vehicles / floating debris / rescue raft shapes inside flooded area
    # Stranded white van on submerged main road
    cv2.rectangle(after, (460, 282), (506, 304), (236, 238, 242), -1)
    cv2.rectangle(after, (460, 282), (506, 304), (40, 40, 45), 2)
    # Stranded red car near intersection
    cv2.rectangle(after, (582, 312), (620, 332), (210, 58, 48), -1)
    cv2.rectangle(after, (582, 312), (620, 332), (35, 35, 35), 2)
    # Bright orange rescue raft / inflatable boat
    cv2.ellipse(after, (315, 295), (22, 11), 12, 0, 360, (255, 118, 26), -1)
    cv2.ellipse(after, (315, 295), (22, 11), 12, 0, 360, (40, 25, 15), 2)
    # Debris cluster near bridge
    cv2.circle(after, (410, 265), 11, (90, 72, 52), -1)
    cv2.circle(after, (425, 272), 8, (76, 60, 44), -1)

    # Explicit watermark stamps so synthetic provenance is unmistakable
    cv2.putText(
        before,
        "SYNTHETIC DEMO - BEFORE",
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        after,
        "SYNTHETIC DEMO - AFTER FLOOD",
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 180, 90),
        2,
        cv2.LINE_AA,
    )

    return Image.fromarray(before), Image.fromarray(after)


def get_simulated_facilities(center_lat: float, center_lon: float) -> list[dict]:
    """Generate clearly labelled SIMULATED nearby hospitals and shelters around a center coordinate."""
    return [
        {
            "id": "SIM-HOSP-1",
            "name": "Simulated General Hospital North",
            "type": "hospital",
            "lat": round(center_lat + 0.0115, 6),
            "lon": round(center_lon + 0.0145, 6),
            "capacity": 240,
            "provenance": "SIMULATED",
        },
        {
            "id": "SIM-HOSP-2",
            "name": "Simulated Trauma & Triage Center East",
            "type": "hospital",
            "lat": round(center_lat - 0.0095, 6),
            "lon": round(center_lon + 0.0180, 6),
            "capacity": 120,
            "provenance": "SIMULATED",
        },
        {
            "id": "SIM-SHELTER-1",
            "name": "Simulated High-Ground School Shelter",
            "type": "shelter",
            "lat": round(center_lat + 0.0085, 6),
            "lon": round(center_lon - 0.0120, 6),
            "capacity": 450,
            "provenance": "SIMULATED",
        },
        {
            "id": "SIM-SHELTER-2",
            "name": "Simulated Civic Relief Hall",
            "type": "shelter",
            "lat": round(center_lat - 0.0125, 6),
            "lon": round(center_lon - 0.0090, 6),
            "capacity": 320,
            "provenance": "SIMULATED",
        },
    ]


def get_simulated_roads(center_lat: float, center_lon: float) -> list[dict]:
    """Generate clearly labelled SIMULATED road segments spanning the reference area."""
    return [
        {
            "id": "SIM-RD-1",
            "name": "Simulated Main Causeway (West-East)",
            "coords": [
                [center_lat + 0.0005, center_lon - 0.014],
                [center_lat + 0.0005, center_lon + 0.014],
            ],
            "norm_box": (0.0, 0.48, 1.0, 0.62),
            "provenance": "SIMULATED",
        },
        {
            "id": "SIM-RD-2",
            "name": "Simulated Central Avenue (North-South)",
            "coords": [
                [center_lat + 0.010, center_lon + 0.003],
                [center_lat - 0.010, center_lon + 0.003],
            ],
            "norm_box": (0.58, 0.0, 0.67, 1.0),
            "provenance": "SIMULATED",
        },
        {
            "id": "SIM-RD-3",
            "name": "Simulated Eastern Bypass",
            "coords": [
                [center_lat + 0.011, center_lon + 0.012],
                [center_lat - 0.009, center_lon + 0.014],
            ],
            "norm_box": (0.85, 0.05, 0.96, 0.95),
            "provenance": "SIMULATED",
        },
    ]
