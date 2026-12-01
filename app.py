"""Streamlit application: Agentic AI-Powered Disaster Assessment & Emergency Response System."""

from __future__ import annotations

import csv
import html
import io

import plotly.graph_objects as go
import streamlit as st
from PIL import Image
from streamlit_folium import st_folium

from demo_data import generate_synthetic_flood_scene
from map_view import build_disaster_map
from orchestrator import parse_facilities_csv, run_orchestrator
from styles import (
    ORANGE_ACCENT,
    inject_css,
    provenance_badge_html,
    render_header,
    render_honesty_notice,
    render_kpi_card,
    style_plotly,
)
from vision_pipeline import pil_to_png_bytes

st.set_page_config(
    page_title="Disaster Command | Flood Assessment & Response",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()

PAGES = [
    "Command Centre",
    "Upload & Analysis",
    "Flood Assessment",
    "Geospatial Map",
    "Agent Monitor",
    "Recommendations",
    "Reports",
]


def _init_state() -> None:
    defaults = {
        "page": "Command Centre",
        "after_pil": None,
        "before_pil": None,
        "image_source_label": "None",
        "is_synthetic": False,
        "bundle": None,
        "conf_thresh": 0.28,
        "manual_lat_str": "",
        "manual_lon_str": "",
        "uploaded_facilities": None,
        "use_osm": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _parse_optional_coords() -> tuple[float | None, float | None, str | None]:
    lat_s = st.session_state.manual_lat_str.strip()
    lon_s = st.session_state.manual_lon_str.strip()
    if not lat_s and not lon_s:
        return None, None, None
    try:
        lat = float(lat_s)
        lon = float(lon_s)
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            return None, None, "Latitude must be in [-90, 90] and longitude in [-180, 180]."
        return lat, lon, None
    except ValueError:
        return None, None, "Manual coordinates must be valid numbers."


def _trigger_synthetic_demo(auto_run: bool = True) -> None:
    before_pil, after_pil = generate_synthetic_flood_scene()
    st.session_state.before_pil = before_pil
    st.session_state.after_pil = after_pil
    st.session_state.image_source_label = "SYNTHETIC DEMO IMAGE (Generated Before/After Flood Scene)"
    st.session_state.is_synthetic = True
    if auto_run:
        _run_analysis()


def _run_analysis() -> None:
    if st.session_state.after_pil is None:
        st.warning("Load synthetic demo images or upload a flood image first.")
        return
    m_lat, m_lon, err = _parse_optional_coords()
    if err:
        st.error(err)
        return
    with st.spinner("Running 7-function orchestrator pipeline..."):
        bundle = run_orchestrator(
            after_pil=st.session_state.after_pil,
            before_pil=st.session_state.before_pil,
            image_source_label=st.session_state.image_source_label,
            conf_thresh=float(st.session_state.conf_thresh),
            manual_lat=m_lat,
            manual_lon=m_lon,
            uploaded_facilities=st.session_state.uploaded_facilities,
            use_osm=bool(st.session_state.use_osm),
        )
    st.session_state.bundle = bundle


_init_state()

# ---------------------------------------------------------------------------
# Sidebar Navigation & Quick Demo Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f"""
        <div style="padding:0.4rem 0 0.8rem 0;border-bottom:1px solid #1F3356;">
            <div style="font-size:1.18rem;font-weight:800;color:#F1F5F9;">
                <span style="color:{ORANGE_ACCENT};">DISASTER</span> COMMAND
            </div>
            <div style="font-size:0.78rem;color:#94A3B8;">
                PromptWars x TechSpark Demo
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    selected_page = st.radio(
        "Navigation",
        PAGES,
        index=PAGES.index(st.session_state.page),
        label_visibility="collapsed",
    )
    st.session_state.page = selected_page

    st.divider()
    st.markdown("**Quick 1-Click Demo**")
    if st.button("Load synthetic demo images", type="primary", width="stretch"):
        _trigger_synthetic_demo(auto_run=True)
        st.rerun()

    if st.session_state.after_pil is not None:
        if st.button("Re-run 7-Agent Analysis", width="stretch"):
            _run_analysis()
            st.rerun()

    st.divider()
    bundle = st.session_state.bundle
    if bundle:
        st.caption("Pipeline Status: **Ready**")
        st.caption(f"Source: `{bundle['image_source_label'][:34]}`")
        st.caption(f"Detector: `{bundle['detector_mode']}`")
        st.caption(f"Location: `{'SIMULATED' if bundle['is_simulated_coords'] else bundle['coord_source']}`")
    else:
        st.caption("Pipeline Status: **Waiting for image**")
        st.caption("Click **Load synthetic demo images** or go to **Upload & Analysis**.")


def _require_bundle() -> dict | None:
    b = st.session_state.bundle
    if b is None:
        render_honesty_notice(
            "No analysis results yet. Click 'Load synthetic demo images' in the sidebar (or below) to run the full pipeline in seconds."
        )
        if st.button("Load synthetic demo images & run pipeline", type="primary", key="empty_state_demo"):
            _trigger_synthetic_demo(auto_run=True)
            st.rerun()
        return None
    return b


# ---------------------------------------------------------------------------
# PAGE 1: Command Centre
# ---------------------------------------------------------------------------
if st.session_state.page == "Command Centre":
    render_header(
        "Command Centre",
        "Operational overview combining image flood segmentation, object detection, spatial reasoning, and explainable dispatch.",
        badges=[
            ("EXPERIMENTAL_HEURISTIC", "OpenCV Flood & Risk Heuristics"),
            ("SIMULATED" if (not bundle or bundle["is_simulated_coords"]) else "REAL_INPUT", None),
        ],
    )
    render_honesty_notice(
        "Honesty Notice: Pretrained COCO YOLO is NOT trained for flood damage. Flood percentages, damage tiers, and road statuses "
        "are experimental heuristics, not ground-truth engineering measurements. No unmeasured accuracy metrics are displayed."
    )

    b = _require_bundle()
    if b:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card(
                "Estimated Flood Coverage",
                f"{b['flood_coverage_pct']:.1f}%",
                "OpenCV surface water mask",
                "EXPERIMENTAL_HEURISTIC",
            )
        with c2:
            new_str = f"{b['newly_inundated_pct']:.1f}%" if b["newly_inundated_pct"] is not None else "Single Image"
            render_kpi_card(
                "Newly Inundated Area",
                new_str,
                "Before/after pixel delta",
                "EXPERIMENTAL_HEURISTIC",
            )
        with c3:
            in_flood = sum(1 for d in b["detections"] if d.in_flood_zone)
            render_kpi_card(
                "Detected Objects",
                f"{len(b['detections'])} ({in_flood} in flood)",
                b["detector_mode"].replace("_", " ").title(),
                b["detector_mode"],
            )
        with c4:
            blocked = sum(1 for r in b["road_assessments"] if r["status"] == "Potentially Inaccessible")
            render_kpi_card(
                "Corridors Flagged",
                f"{blocked} / {len(b['road_assessments'])}",
                "Simulated road overlap check",
                "SIMULATED" if b["is_simulated_coords"] else "EXPERIMENTAL_HEURISTIC",
            )

        st.write("")
        left, right = st.columns([1.15, 1.0])
        with left:
            st.subheader("Annotated Detection & Flood Overlay Preview")
            tab_ov, tab_ann = st.tabs(["Flood Overlay (Heuristic)", f"Object Detection ({b['detector_mode']})"])
            with tab_ov:
                st.image(b["overlay_image"], caption=f"Flood overlay | {b['image_source_label']}", width="stretch")
            with tab_ann:
                st.image(b["annotated_image"], caption=b["detector_note"], width="stretch")

        with right:
            st.subheader("Zone Severity & Area Breakdown")
            if b["zones"]:
                sev_colors = {"High": "#EF4444", "Medium": ORANGE_ACCENT, "Low": "#FACC15"}
                fig_z = go.Figure(
                    go.Bar(
                        x=[z.id for z in b["zones"]],
                        y=[z.area_pct for z in b["zones"]],
                        marker_color=[sev_colors.get(z.severity, ORANGE_ACCENT) for z in b["zones"]],
                        text=[z.severity for z in b["zones"]],
                        textposition="auto",
                    )
                )
                fig_z.update_layout(title="Segmented Flood Zones (% of Scene)", xaxis_title="Zone", yaxis_title="Area %")
                st.plotly_chart(style_plotly(fig_z, height=300), width="stretch")
            else:
                st.info("No connected flood zones exceeded the minimum area threshold (0.35%).")

            st.subheader("Executive Summary")
            st.markdown(f"<div class='panel-card'>{html.escape(b['executive_summary'])}</div>", unsafe_allow_html=True)

        # Bottom chart row: Detection classes & Road risk
        ch1, ch2 = st.columns(2)
        with ch1:
            if b["detections"]:
                classes = sorted({d.label for d in b["detections"]})
                in_counts = [sum(1 for d in b["detections"] if d.label == c and d.in_flood_zone) for c in classes]
                out_counts = [sum(1 for d in b["detections"] if d.label == c and not d.in_flood_zone) for c in classes]
                fig_d = go.Figure(
                    [
                        go.Bar(name="In Flood Mask", x=classes, y=in_counts, marker_color=ORANGE_ACCENT),
                        go.Bar(name="Dry Perimeter", x=classes, y=out_counts, marker_color="#38BDF8"),
                    ]
                )
                fig_d.update_layout(barmode="stack", title="Detected Objects by Class & Flood Overlap")
                st.plotly_chart(style_plotly(fig_d, height=280), width="stretch")
            else:
                st.info("No objects detected above current threshold.")
        with ch2:
            fig_r = go.Figure(
                go.Bar(
                    x=[r["flood_overlap_pct"] for r in b["road_assessments"]],
                    y=[r["name"] for r in b["road_assessments"]],
                    orientation="h",
                    marker_color=[
                        "#EF4444" if r["status"] == "Potentially Inaccessible" else (ORANGE_ACCENT if "Caution" in r["status"] else "#34D399")
                        for r in b["road_assessments"]
                    ],
                )
            )
            fig_r.update_layout(title="Road Corridor Flood Overlap % (Simulated Roads)")
            st.plotly_chart(style_plotly(fig_r, height=280), width="stretch")


# ---------------------------------------------------------------------------
# PAGE 2: Upload & Analysis
# ---------------------------------------------------------------------------
elif st.session_state.page == "Upload & Analysis":
    render_header(
        "Upload & Analysis",
        "Upload post-disaster (and optional pre-disaster) JPG/PNG imagery or load the synthetic flood demo scene.",
        badges=[("SYNTHETIC", "Synthetic Demo Supported"), ("MODEL_OUTPUT", "Optional COCO YOLO + OpenCV Fallback")],
    )
    render_honesty_notice(
        "Important: Pretrained COCO YOLO is NOT trained for flood damage or disaster severity. If YOLO weights or ultralytics "
        "are unavailable, the system switches to a clearly labelled OpenCV Experimental Heuristic detector instead of crashing."
    )

    col_demo, col_cfg = st.columns([1.2, 1.0])
    with col_demo:
        st.subheader("1. Imagery Input")
        if st.button("Load synthetic demo images (Before + After)", type="primary", width="stretch"):
            _trigger_synthetic_demo(auto_run=True)
            st.success("Synthetic before/after flood scene generated and analyzed.")
            st.rerun()

        up_after = st.file_uploader("Upload Post-Disaster / Flood Image (JPG/PNG)", type=["jpg", "jpeg", "png"])
        up_before = st.file_uploader("Optional: Upload Pre-Disaster 'Before' Image (JPG/PNG)", type=["jpg", "jpeg", "png"])

        if up_after is not None:
            up_after.seek(0)
            st.session_state.after_pil = Image.open(up_after)
            st.session_state.image_source_label = f"Uploaded Image: {up_after.name}"
            st.session_state.is_synthetic = False
            if up_before is not None:
                up_before.seek(0)
                st.session_state.before_pil = Image.open(up_before)
            else:
                st.session_state.before_pil = None

    with col_cfg:
        st.subheader("2. Detection & Real Geospatial Inputs (Optional)")
        st.session_state.conf_thresh = st.slider(
            "Detection Confidence Threshold", 0.15, 0.80, float(st.session_state.conf_thresh), 0.05
        )
        c_lat, c_lon = st.columns(2)
        with c_lat:
            st.session_state.manual_lat_str = st.text_input(
                "Manual Latitude (optional)", value=st.session_state.manual_lat_str, placeholder="e.g. 13.0827"
            )
        with c_lon:
            st.session_state.manual_lon_str = st.text_input(
                "Manual Longitude (optional)", value=st.session_state.manual_lon_str, placeholder="e.g. 80.2707"
            )
        fac_csv = st.file_uploader("Optional Facilities CSV (columns: name, type, lat, lon)", type=["csv"])
        if fac_csv is not None:
            try:
                st.session_state.uploaded_facilities = parse_facilities_csv(fac_csv.getvalue())
                st.success(f"Loaded {len(st.session_state.uploaded_facilities)} facilities from CSV.")
            except Exception as exc:
                st.error(f"Invalid CSV: {exc}")
        st.session_state.use_osm = st.checkbox(
            "Query OpenStreetMap Overpass for nearby hospitals/shelters (when real GPS is provided)",
            value=bool(st.session_state.use_osm),
        )

        if st.button("Run Analysis Pipeline", type="primary", width="stretch"):
            _run_analysis()
            st.rerun()

    st.divider()
    if st.session_state.after_pil is not None:
        st.subheader("Loaded Input Preview")
        p1, p2 = st.columns(2)
        with p1:
            if st.session_state.before_pil is not None:
                st.image(st.session_state.before_pil, caption="Pre-Disaster (Before)", width="stretch")
            else:
                st.info("No 'Before' image loaded — running in single-image flood assessment mode.")
        with p2:
            st.image(
                st.session_state.after_pil,
                caption=f"Post-Disaster (After) — {st.session_state.image_source_label}",
                width="stretch",
            )

    b = st.session_state.bundle
    if b:
        st.subheader("Object Detection Output")
        st.markdown(provenance_badge_html(b["detector_mode"]) + f" {b['detector_note']}", unsafe_allow_html=True)
        c_img, c_tbl = st.columns([1.25, 1.0])
        with c_img:
            st.image(b["annotated_image"], caption="Annotated Output (Bounding Boxes, Labels, Scores)", width="stretch")
        with c_tbl:
            if b["detections"]:
                det_rows = [
                    {
                        "ID": d.id,
                        "Label": d.label,
                        "Confidence / Score": d.confidence,
                        "In Flood Mask": d.in_flood_zone,
                        "Provenance": d.provenance,
                    }
                    for d in b["detections"]
                ]
                st.dataframe(det_rows, width="stretch", hide_index=True)
            else:
                st.info("No objects detected above the configured threshold.")


# ---------------------------------------------------------------------------
# PAGE 3: Flood Assessment
# ---------------------------------------------------------------------------
elif st.session_state.page == "Flood Assessment":
    render_header(
        "Flood Assessment",
        "Single-image water segmentation, optional before/after change detection, affected-area overlay, and heuristic damage categories.",
        badges=[("EXPERIMENTAL_HEURISTIC", "OpenCV HSV/LAB Segmentation + Heuristic Categories")],
    )
    b = _require_bundle()
    if b:
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card("Flood Surface %", f"{b['flood_coverage_pct']:.2f}%", "Post-disaster mask", "EXPERIMENTAL_HEURISTIC")
        with m2:
            bw = f"{b['before_water_pct']:.2f}%" if b["before_water_pct"] is not None else "N/A"
            render_kpi_card("Before Water %", bw, "Baseline water body", "EXPERIMENTAL_HEURISTIC")
        with m3:
            nw = f"{b['newly_inundated_pct']:.2f}%" if b["newly_inundated_pct"] is not None else "N/A"
            render_kpi_card("Newly Flooded %", nw, "After minus Before", "EXPERIMENTAL_HEURISTIC")
        with m4:
            render_kpi_card("Overall Tier", b["overall_tier"], "Heuristic classification", "EXPERIMENTAL_HEURISTIC")

        st.write("")
        st.subheader("Before / After Comparison & Affected-Area Overlay")
        if b["before_pil"] is not None and b["diff_image"] is not None:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.image(b["before_pil"], caption="Before Scene", width="stretch")
            with c2:
                st.image(b["overlay_image"], caption="After + Flood Overlay (Heuristic)", width="stretch")
            with c3:
                st.image(b["diff_image"], caption="Newly Inundated Change Highlight (Orange)", width="stretch")
        else:
            c1, c2 = st.columns(2)
            with c1:
                st.image(b["after_rgb"], caption="Uploaded Post-Disaster Image", width="stretch")
            with c2:
                st.image(b["overlay_image"], caption="Single-Image Flood Overlay (Heuristic)", width="stretch")

        st.subheader("Damage Categories & Connected Zones (Experimental Heuristic)")
        col_chart, col_tab = st.columns([1.0, 1.2])
        with col_chart:
            if b["category_counts"]:
                fig_cat = go.Figure(
                    go.Pie(
                        labels=list(b["category_counts"].keys()),
                        values=list(b["category_counts"].values()),
                        hole=0.45,
                        marker=dict(colors=[ORANGE_ACCENT, "#38BDF8", "#EF4444", "#FACC15", "#C084FC"]),
                    )
                )
                fig_cat.update_layout(title="Heuristic Damage Category Distribution")
                st.plotly_chart(style_plotly(fig_cat, height=320), width="stretch")
            else:
                st.info("No flood damage categories triggered.")
        with col_tab:
            if b["zones"]:
                z_rows = [
                    {
                        "Zone ID": z.id,
                        "Area %": z.area_pct,
                        "Severity": z.severity,
                        "Damage Category": z.damage_category,
                        "Provenance": z.provenance,
                    }
                    for z in b["zones"]
                ]
                st.dataframe(z_rows, width="stretch", hide_index=True)
            else:
                st.info("No zones exceeded minimum cluster area.")


# ---------------------------------------------------------------------------
# PAGE 4: Geospatial Map
# ---------------------------------------------------------------------------
elif st.session_state.page == "Geospatial Map":
    render_header(
        "Geospatial Map",
        "Interactive Folium operational map with flood overlay, affected zones, detected objects, facilities, priority markers, and road status.",
        badges=[
            ("SIMULATED" if (not bundle or bundle["is_simulated_coords"]) else "REAL_INPUT", None),
            ("EXPERIMENTAL_HEURISTIC", "Heuristic Spatial Projection"),
        ],
    )
    b = _require_bundle()
    if b:
        if b["is_simulated_coords"]:
            render_honesty_notice(
                f"SIMULATED COORDINATES ACTIVE: No EXIF GPS or manual coordinates were supplied. Map is anchored at "
                f"placeholder reference ({b['center'][0]:.4f}, {b['center'][1]:.4f}) and facilities/roads are SIMULATED."
            )
        else:
            st.success(
                f"Reference center ({b['center'][0]:.4f}, {b['center'][1]:.4f}) resolved from {b['coord_source']}. "
                f"Facilities source: {b['facility_source']}."
            )

        fmap = build_disaster_map(b)
        st_folium(fmap, width=None, height=540, returned_objects=[])

        t1, t2 = st.columns(2)
        with t1:
            st.subheader("Road Corridor Status")
            road_rows = [
                {k: r[k] for k in ("id", "name", "status", "flood_overlap_pct", "provenance")}
                for r in b["road_assessments"]
            ]
            st.dataframe(road_rows, width="stretch", hide_index=True)
        with t2:
            st.subheader("Nearby Hospitals & Shelters")
            fac_rows = [
                {k: f.get(k, "") for k in ("id", "name", "type", "capacity", "lat", "lon", "provenance")}
                for f in b["facilities"]
            ]
            st.dataframe(fac_rows, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 5: Agent Monitor
# ---------------------------------------------------------------------------
elif st.session_state.page == "Agent Monitor":
    render_header(
        "Agent Monitor",
        "Execution trace of the 7 specialized Python pipeline functions coordinated by the central orchestrator.",
        badges=[("EXPERIMENTAL_HEURISTIC", "Deterministic / Heuristic Python Functions — NOT LLM Agents")],
    )
    render_honesty_notice(
        "Architecture Transparency: These 7 'agents' are specialized Python functions with structured outputs coordinated by "
        "orchestrator.py — they are NOT independent LLM agents and make no generative AI calls."
    )
    b = _require_bundle()
    if b:
        k1, k2, k3 = st.columns(3)
        with k1:
            render_kpi_card("Pipeline Functions Executed", f"{len(b['agent_logs'])} / 7", "Sequential orchestrator", "EXPERIMENTAL_HEURISTIC")
        with k2:
            render_kpi_card("Total Pipeline Runtime", f"{b['total_runtime_ms']:.1f} ms", "Local CPU execution", "EXPERIMENTAL_HEURISTIC")
        with k3:
            render_kpi_card("Object Detector Mode", b["detector_mode"].replace("_", " ").title(), "YOLO or OpenCV fallback", b["detector_mode"])

        st.write("")
        prov_colors = {
            "EXPERIMENTAL_HEURISTIC": ORANGE_ACCENT,
            "MODEL_OUTPUT": "#38BDF8",
            "SIMULATED": "#FACC15",
            "REAL_INPUT": "#34D399",
        }
        fig_rt = go.Figure(
            go.Bar(
                x=[log.runtime_ms for log in b["agent_logs"]],
                y=[log.agent_name for log in b["agent_logs"]],
                orientation="h",
                marker_color=[prov_colors.get(log.provenance, ORANGE_ACCENT) for log in b["agent_logs"]],
                text=[f"{log.runtime_ms} ms" for log in b["agent_logs"]],
                textposition="auto",
            )
        )
        fig_rt.update_layout(title="Orchestrator Step Execution Latency (ms)")
        st.plotly_chart(style_plotly(fig_rt, height=300), width="stretch")

        st.subheader("Structured Step Outputs")
        for idx, log in enumerate(b["agent_logs"], start=1):
            with st.expander(f"{idx}. {log.agent_name} (`{log.function_name}`) — {log.status} ({log.runtime_ms} ms)", expanded=(idx <= 2)):
                st.markdown(provenance_badge_html(log.provenance) + f" **Role:** {log.role}", unsafe_allow_html=True)
                st.write(log.summary)
                st.json(log.metrics)


# ---------------------------------------------------------------------------
# PAGE 6: Recommendations
# ---------------------------------------------------------------------------
elif st.session_state.page == "Recommendations":
    render_header(
        "Explainable Emergency Recommendations",
        "Actionable priorities, inaccessible road alerts, staging facilities, and resource suggestions — each with Why, Evidence, and Basis.",
        badges=[
            ("EXPERIMENTAL_HEURISTIC", "Rule-Based Spatial Reasoning"),
            ("SIMULATED" if (not bundle or bundle["is_simulated_coords"]) else "REAL_INPUT", None),
        ],
    )
    b = _require_bundle()
    if b:
        st.subheader("Operational Summary")
        st.markdown(f"<div class='panel-card'>{html.escape(b['executive_summary'])}</div>", unsafe_allow_html=True)

        st.subheader("Explainable Action Items")
        for rec in b["recommendations"]:
            st.markdown(
                f"""
                <div class="rec-card">
                    <div style="font-size:0.78rem;color:{ORANGE_ACCENT};font-weight:700;text-transform:uppercase;">
                        {html.escape(rec['category'])} &bull; {html.escape(rec['priority'])}
                    </div>
                    <div style="font-size:1.08rem;font-weight:700;margin:0.25rem 0 0.5rem 0;">
                        {html.escape(rec['title'])}
                    </div>
                    <div style="font-size:0.88rem;margin-bottom:0.25rem;"><b>Why:</b> {html.escape(rec['why'])}</div>
                    <div style="font-size:0.88rem;margin-bottom:0.25rem;"><b>Evidence:</b> {html.escape(rec['evidence'])}</div>
                    <div style="font-size:0.84rem;color:#94A3B8;"><b>Basis:</b> {html.escape(rec['basis'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if b["priority_zones"]:
            st.subheader("Ranked Priority Sectors")
            pz_rows = [
                {
                    k: pz[k]
                    for k in (
                        "id",
                        "priority_score",
                        "severity",
                        "area_pct",
                        "nearby_in_flood_objects",
                        "nearest_hospital",
                        "nearest_hospital_m",
                        "provenance",
                    )
                }
                for pz in b["priority_zones"]
            ]
            st.dataframe(pz_rows, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 7: Reports
# ---------------------------------------------------------------------------
elif st.session_state.page == "Reports":
    render_header(
        "Reports & Exports",
        "Download structured assessment data (CSV, GeoJSON), Markdown report, annotated detections image, and flood overlay image.",
        badges=[("EXPERIMENTAL_HEURISTIC", "Provenance Tagged in All Exports")],
    )
    b = _require_bundle()
    if b:
        st.subheader("1. Download Artifacts")
        d1, d2, d3, d4, d5 = st.columns(5)
        with d1:
            st.download_button(
                "Download CSV",
                data=b["exports"]["csv_text"],
                file_name="disaster_assessment.csv",
                mime="text/csv",
                width="stretch",
            )
        with d2:
            st.download_button(
                "Download GeoJSON",
                data=b["exports"]["geojson_text"],
                file_name="disaster_assessment.geojson",
                mime="application/geo+json",
                width="stretch",
            )
        with d3:
            st.download_button(
                "Download Report (.md)",
                data=b["exports"]["markdown_text"],
                file_name="disaster_assessment_report.md",
                mime="text/markdown",
                width="stretch",
            )
        with d4:
            st.download_button(
                "Annotated Image (.png)",
                data=pil_to_png_bytes(b["annotated_image"]),
                file_name="annotated_detections.png",
                mime="image/png",
                width="stretch",
            )
        with d5:
            st.download_button(
                "Flood Overlay (.png)",
                data=pil_to_png_bytes(b["overlay_image"]),
                file_name="flood_overlay.png",
                mime="image/png",
                width="stretch",
            )

        st.write("")
        tab_md, tab_csv, tab_geo = st.tabs(["Markdown Report Preview", "CSV Preview", "GeoJSON Preview"])
        with tab_md:
            st.markdown(b["exports"]["markdown_text"])
        with tab_csv:
            csv_rows = list(csv.DictReader(io.StringIO(b["exports"]["csv_text"])))
            st.dataframe(csv_rows, width="stretch", hide_index=True)
        with tab_geo:
            st.code(b["exports"]["geojson_text"], language="json")
