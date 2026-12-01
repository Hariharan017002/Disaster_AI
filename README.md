# Disaster Command — Flood Assessment & Emergency Response Demo

Hackathon demo built with Python, Streamlit, OpenCV, optional pretrained YOLO (`ultralytics`), Plotly, Folium, Pandas, and GeoJSON.

## Install & Run

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Optional pretrained COCO object detection (`yolov8n.pt`):
```powershell
pip install ultralytics
```
If `ultralytics` is not installed or weights cannot be loaded, the app falls back to a clearly labelled **OpenCV Experimental Heuristic** detector without crashing.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (`https://github.com/Hariharan017002/Disaster_AI.git`).
2. Go to [share.streamlit.io](https://share.streamlit.io) -> **New app**.
3. Select repository `Hariharan017002/Disaster_AI`, branch `main`, and main file path `app.py`.
4. Click **Deploy** (`requirements.txt` uses `opencv-python-headless` for Linux cloud compatibility and `.streamlit/config.toml` sets the dark navy `#0B1426` / orange `#FF7A1A` theme).

## Quick 1-Minute Demo Flow

1. Open the app (`streamlit run app.py`).
2. Click **Load synthetic demo images** in the sidebar (or on **Upload & Analysis**).
3. Browse all 7 pages: **Command Centre**, **Upload & Analysis**, **Flood Assessment**, **Geospatial Map**, **Agent Monitor**, **Recommendations**, and **Reports**.
4. Optionally upload any real JPG/PNG image (and optional facilities CSV or manual GPS coordinates) on **Upload & Analysis**.

## Real vs Experimental vs Simulated

| Component | Classification | Notes |
|---|---|---|
| Image EXIF GPS, manual lat/lon, uploaded Facilities CSV, optional OpenStreetMap Overpass query | **Real Input** | Used verbatim when provided by the user or image metadata. |
| Pretrained COCO YOLOv8n bounding boxes & confidence scores (when enabled) | **Model Output** | Pretrained on COCO everyday objects (person, car, boat, etc.) — **not** trained on flood damage. |
| OpenCV HSV/LAB water segmentation, flood coverage %, damage categories, road overlap status, priority scores, fallback object detector | **Experimental Heuristic** | Deterministic pixel/contour/rule heuristics for rapid triage; no unmeasured accuracy claims are made. |
| Synthetic before/after flood images, placeholder center coordinates (when no EXIF/manual GPS exists), placeholder hospitals/shelters/roads | **SIMULATED** | Explicitly tagged `SIMULATED` or `SYNTHETIC` in the UI, map layers, popups, and exported reports. |
| 7 Orchestrator Agents (`orchestrator.py`) | **Python Pipeline Functions** | Specialized deterministic/heuristic Python functions with structured outputs — **not** independent LLM agents. |
