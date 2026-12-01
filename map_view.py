"""Interactive Folium geospatial map with explicit provenance layers and layer control."""

from __future__ import annotations

from typing import Any

import folium


def build_disaster_map(bundle: dict[str, Any]) -> folium.Map:
    """Build Folium map with flood overlay, affected zones, detections, facilities, roads, and priority zones."""
    center_lat, center_lon = bundle["center"]
    is_sim = bundle["is_simulated_coords"]
    sim_tag = " [SIMULATED COORDS]" if is_sim else ""

    m = folium.Map(location=[center_lat, center_lon], zoom_start=14, tiles=None)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri",
        name="Satellite Imagery (Esri)",
    ).add_to(m)

    # 1. Flood Overlay (raster image projected onto the reference bbox)
    lat_span = 0.014
    lon_span = 0.022
    bounds = [
        [center_lat - lat_span / 2.0, center_lon - lon_span / 2.0],
        [center_lat + lat_span / 2.0, center_lon + lon_span / 2.0],
    ]
    fg_overlay = folium.FeatureGroup(name=f"Flood Overlay (Heuristic){sim_tag}", show=True)
    folium.raster_layers.ImageOverlay(
        image=bundle["overlay_image"],
        bounds=bounds,
        opacity=0.55,
        interactive=True,
        cross_origin=False,
        zindex=1,
    ).add_to(fg_overlay)
    fg_overlay.add_to(m)

    # 2. Affected Zones
    fg_zones = folium.FeatureGroup(name=f"Affected Zones (Heuristic){sim_tag}", show=True)
    sev_color = {"High": "#EF4444", "Medium": "#FF7A1A", "Low": "#FACC15"}
    for gz in bundle["geo_zones"]:
        color = sev_color.get(gz["severity"], "#FF7A1A")
        folium.Circle(
            location=[gz["lat"], gz["lon"]],
            radius=gz["radius_m"],
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.25,
            popup=folium.Popup(
                f"<b>{gz['id']}</b><br>"
                f"Category: {gz['damage_category']}<br>"
                f"Severity: {gz['severity']}<br>"
                f"Area: {gz['area_pct']}%<br>"
                f"Provenance: {gz['provenance']}",
                max_width=280,
            ),
            tooltip=f"{gz['id']} ({gz['severity']} | {gz['area_pct']}%)",
        ).add_to(fg_zones)
    fg_zones.add_to(m)

    # 3. Priority Zones (top 3 ranked)
    fg_priority = folium.FeatureGroup(name=f"Priority Zones (Top Ranked){sim_tag}", show=True)
    for rank, pz in enumerate(bundle["priority_zones"][:3], start=1):
        folium.Marker(
            location=[pz["lat"], pz["lon"]],
            icon=folium.DivIcon(
                html=(
                    f'<div style="background:#FF7A1A;color:#0B1426;font-weight:800;'
                    f'padding:3px 7px;border-radius:12px;border:2px solid #FFF;'
                    f'font-size:11px;white-space:nowrap;">P{rank}: {pz["id"]}</div>'
                )
            ),
            popup=folium.Popup(
                f"<b>Priority #{rank}: {pz['id']}</b><br>"
                f"Score: {pz['priority_score']}<br>"
                f"In-flood objects: {pz['nearby_in_flood_objects']}<br>"
                f"Nearest Hospital: {pz['nearest_hospital']} (~{pz['nearest_hospital_m']} m)<br>"
                f"Provenance: {pz['provenance']}",
                max_width=300,
            ),
        ).add_to(fg_priority)
    fg_priority.add_to(m)

    # 4. Detected Objects
    fg_objs = folium.FeatureGroup(name=f"Detected Objects{sim_tag}", show=True)
    for gd in bundle["geo_detections"]:
        color = "#FF7A1A" if gd["in_flood_zone"] else "#38BDF8"
        folium.CircleMarker(
            location=[gd["lat"], gd["lon"]],
            radius=6,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.9,
            popup=folium.Popup(
                f"<b>{gd['id']}: {gd['label']}</b><br>"
                f"Score/Conf: {gd['confidence']}<br>"
                f"In Flood Mask: {gd['in_flood_zone']}<br>"
                f"Provenance: {gd['provenance']}",
                max_width=260,
            ),
            tooltip=f"{gd['label']} ({gd['confidence']})",
        ).add_to(fg_objs)
    fg_objs.add_to(m)

    # 5. Hospitals & Shelters (separate layers)
    fac_tag = " [SIMULATED]" if bundle["facility_source"] == "SIMULATED" else f" [{bundle['facility_source']}]"
    fg_hosp = folium.FeatureGroup(name=f"Hospitals{fac_tag}", show=True)
    fg_shelt = folium.FeatureGroup(name=f"Shelters{fac_tag}", show=True)

    for fac in bundle["facilities"]:
        is_hosp = fac["type"] == "hospital"
        icon = folium.Icon(color="red" if is_hosp else "green", icon="plus-sign" if is_hosp else "home")
        marker = folium.Marker(
            location=[fac["lat"], fac["lon"]],
            icon=icon,
            popup=folium.Popup(
                f"<b>{fac['name']}</b><br>"
                f"Type: {fac['type'].title()}<br>"
                f"Capacity: {fac.get('capacity', 'Unknown')}<br>"
                f"Provenance: {fac['provenance']}",
                max_width=260,
            ),
            tooltip=f"{fac['name']} ({fac['provenance']})",
        )
        marker.add_to(fg_hosp if is_hosp else fg_shelt)

    fg_hosp.add_to(m)
    fg_shelt.add_to(m)

    # 6. Road Status
    fg_roads = folium.FeatureGroup(name="Road Status (Heuristic x SIMULATED)", show=True)
    road_colors = {
        "Potentially Inaccessible": "#EF4444",
        "Caution / Partial Water": "#FACC15",
        "Likely Passable": "#34D399",
    }
    for rd in bundle["road_assessments"]:
        rcol = road_colors.get(rd["status"], "#94A3B8")
        folium.PolyLine(
            locations=rd["coords"],
            color=rcol,
            weight=5,
            opacity=0.88,
            popup=folium.Popup(
                f"<b>{rd['name']}</b><br>"
                f"Status: {rd['status']}<br>"
                f"Flood Overlap: {rd['flood_overlap_pct']}%<br>"
                f"Provenance: {rd['provenance']}",
                max_width=270,
            ),
            tooltip=f"{rd['name']} — {rd['status']}",
        ).add_to(fg_roads)
    fg_roads.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    return m
