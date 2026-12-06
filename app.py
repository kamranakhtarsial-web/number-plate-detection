"""Streamlit Command Center UI for Automatic Number Plate Recognition & E-Challan."""

from __future__ import annotations

import html
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from challan_service import (
    ChallanRecord,
    ChallanService,
    DEFAULT_DB_PATH,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_RULES_PATH,
    VehicleRecord,
    normalize_plate,
)
from number_plate_detection import (
    DEFAULT_DETECTION_CONF,
    DEFAULT_OCR_CONF,
    IMAGE_EXTENSIONS,
    NumberPlateRecognizer,
    PlateDetection,
    configure_logging,
)
from violation_detector import process_frame_violation, process_video_violations

BASE_DIR = Path(__file__).resolve().parent
TEST_IMAGES_DIR = BASE_DIR / "test_images"
UPLOADS_DIR = DEFAULT_OUTPUT_DIR / "ui_uploads"

st.set_page_config(
    page_title="ANPR & E-Challan Command Center",
    page_icon="🚔",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1400px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 60%, #0C4A6E 100%);
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 16px;
        padding: 1.35rem 1.65rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.25);
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        color: #CBD5E1;
        font-size: 0.96rem;
        margin: 0 0 0.85rem 0;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(15, 23, 42, 0.7);
        border: 1px solid rgba(148, 163, 184, 0.28);
        color: #E2E8F0;
    }
    .pill-accent {
        border-color: rgba(56, 189, 248, 0.45);
        color: #7DD3FC;
    }
    .pill-green {
        border-color: rgba(52, 211, 153, 0.45);
        color: #6EE7B7;
    }
    .pill-amber {
        border-color: rgba(251, 191, 36, 0.45);
        color: #FDE68A;
    }
    .kpi-card {
        background: #111827;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-top: 3px solid #38BDF8;
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
        margin-bottom: 0.5rem;
    }
    .kpi-card.kpi-danger { border-top-color: #F43F5E; }
    .kpi-card.kpi-success { border-top-color: #10B981; }
    .kpi-card.kpi-amber { border-top-color: #F59E0B; }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.76rem;
        color: #64748B;
        margin-top: 0.2rem;
    }
    .det-card {
        background: #111827;
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
    }
    .plate-badge {
        display: inline-block;
        background: linear-gradient(180deg, #F8FAFC 0%, #E2E8F0 100%);
        color: #0F172A;
        border: 2px solid #0F172A;
        border-left: 8px solid #0284C7;
        border-radius: 7px;
        padding: 0.22rem 0.75rem;
        font-family: "Consolas", "Courier New", monospace;
        font-weight: 800;
        font-size: 1.18rem;
        letter-spacing: 0.12em;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25);
    }
    .plate-badge-muted {
        border-left-color: #64748B;
        color: #475569;
    }
    .badge {
        display: inline-block;
        padding: 0.18rem 0.58rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.03em;
    }
    .badge-unpaid { background: rgba(244, 63, 94, 0.18); color: #FDA4AF; border: 1px solid rgba(244, 63, 94, 0.45); }
    .badge-paid { background: rgba(16, 185, 129, 0.18); color: #6EE7B7; border: 1px solid rgba(16, 185, 129, 0.45); }
    .badge-warn { background: rgba(245, 158, 11, 0.18); color: #FDE68A; border: 1px solid rgba(245, 158, 11, 0.45); }
    .badge-info { background: rgba(56, 189, 248, 0.18); color: #7DD3FC; border: 1px solid rgba(56, 189, 248, 0.45); }
    div[data-testid="stTabs"] button[role="tab"] {
        font-weight: 600;
        font-size: 0.94rem;
        padding: 0.55rem 1rem;
    }
</style>
"""


@st.cache_resource(show_spinner="Loading YOLOv8 license plate detector & EasyOCR engine...")
def load_recognizer(device: str) -> NumberPlateRecognizer:
    """Load and cache the ANPR model pair once per selected compute device."""
    return NumberPlateRecognizer(device=device)


def get_recognizer(device: str, conf: float, ocr_conf: float) -> NumberPlateRecognizer:
    """Return cached recognizer with up-to-date confidence thresholds."""
    recognizer = load_recognizer(device)
    recognizer.conf_threshold = conf
    recognizer.ocr_conf_threshold = ocr_conf
    return recognizer


def get_challan_service() -> ChallanService:
    """Instantiate ChallanService backed by SQLite and rules.json."""
    return ChallanService(
        db_path=DEFAULT_DB_PATH,
        rules_path=DEFAULT_RULES_PATH,
        output_dir=DEFAULT_OUTPUT_DIR,
    )


def get_sample_images() -> list[Path]:
    """Collect default car.jpg and sample images under test_images/."""
    samples: list[Path] = []
    default_car = BASE_DIR / "car.jpg"
    if default_car.is_file():
        samples.append(default_car)
    if TEST_IMAGES_DIR.is_dir():
        for path in sorted(TEST_IMAGES_DIR.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                samples.append(path)
    return samples


def decode_uploaded_image(uploaded_file) -> np.ndarray | None:
    """Decode a Streamlit UploadedFile or CameraInput into a BGR OpenCV image."""
    raw = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert BGR OpenCV image to RGB for Streamlit rendering."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def encode_image_bytes(image: np.ndarray, ext: str = ".png") -> bytes:
    """Encode an OpenCV BGR image into downloadable bytes."""
    ok, buf = cv2.imencode(ext, image)
    return buf.tobytes() if ok else b""


def resolve_challan_asset(raw_path: str) -> Path:
    """Resolve a stored challan slip/evidence path, falling back to local outputs/challans."""
    candidate = Path(raw_path)
    if candidate.is_file():
        return candidate
    fallback = DEFAULT_OUTPUT_DIR / "challans" / candidate.name
    return fallback if fallback.is_file() else candidate


def smtp_configured() -> bool:
    """Return True if live SMTP credentials are configured in the environment."""
    return bool(
        os.getenv("SMTP_HOST", "").strip()
        and os.getenv("SMTP_USER", "").strip()
        and os.getenv("SMTP_PASSWORD", "").strip()
    )


def render_kpi_card(label: str, value: str, subtitle: str = "", variant: str = "") -> str:
    """Build HTML markup for a styled KPI metric card."""
    cls = f"kpi-card {variant}".strip()
    return (
        f'<div class="{cls}">'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f'<div class="kpi-sub">{html.escape(subtitle)}</div>'
        f"</div>"
    )


def render_status_badge(status: str) -> str:
    """Return a styled pill badge for challan status."""
    upper = status.upper()
    if upper == "PAID":
        cls = "badge-paid"
    elif upper == "UNPAID":
        cls = "badge-unpaid"
    elif upper in {"DISPUTED", "CANCELLED"}:
        cls = "badge-warn"
    else:
        cls = "badge-info"
    return f'<span class="badge {cls}">{html.escape(upper)}</span>'


def render_plate_badge(text: str) -> str:
    """Render a license plate pill badge."""
    if text:
        return f'<span class="plate-badge">{html.escape(text)}</span>'
    return '<span class="plate-badge plate-badge-muted">UNREADABLE</span>'


def render_detection_cards(detections: list[PlateDetection], service: ChallanService) -> None:
    """Render detailed cards for each detected license plate."""
    if not detections:
        st.warning("No license plates were detected at the current confidence threshold. Try lowering Detection Confidence in the sidebar.")
        return

    for idx, det in enumerate(detections, 1):
        owner = service.lookup_vehicle(det.text) if det.text else None
        gray_crop, enhanced_crop = NumberPlateRecognizer.preprocess_plate(det.crop)

        with st.container(border=True):
            c_plate, c_meta, c_owner = st.columns([1.25, 1.35, 1.4])
            with c_plate:
                st.markdown(f"**Plate #{idx}** &nbsp; {render_plate_badge(det.text)}", unsafe_allow_html=True)
                p1, p2 = st.columns(2)
                with p1:
                    st.image(bgr_to_rgb(det.crop), caption="Raw Crop", width="stretch")
                with p2:
                    st.image(enhanced_crop, caption="CLAHE OCR View", width="stretch")

            with c_meta:
                st.markdown("**Confidence & Geometry**")
                st.caption(f"YOLOv8 Detection: **{det.detection_confidence:.1%}**")
                st.progress(min(max(det.detection_confidence, 0.0), 1.0))
                st.caption(f"EasyOCR Readability: **{det.ocr_confidence:.1%}**")
                st.progress(min(max(det.ocr_confidence, 0.0), 1.0))
                st.caption(f"Bounding Box: `{list(det.bbox)}`")

            with c_owner:
                st.markdown("**SQLite Vehicle Registry Match**")
                if owner is not None:
                    st.markdown('<span class="badge badge-paid">REGISTERED OWNER</span>', unsafe_allow_html=True)
                    st.markdown(
                        f"**Owner:** {owner.owner_name}  \n"
                        f"**Vehicle:** {owner.vehicle_model}  \n"
                        f"**Phone:** {owner.phone or 'N/A'}  \n"
                        f"**Email:** {owner.email or 'N/A'}"
                    )
                else:
                    st.markdown('<span class="badge badge-warn">UNREGISTERED PLATE</span>', unsafe_allow_html=True)
                    st.caption("No owner record found in SQLite. Register this plate in the **Registry & Rules** tab.")


def render_sidebar(service: ChallanService) -> tuple[str, float, float]:
    """Render sidebar controls and return (device, det_conf, ocr_conf)."""
    with st.sidebar:
        st.markdown("## 🚔 ANPR Control Center")
        st.caption("Configure detection thresholds and monitor system status.")

        st.markdown("### Model & Inference")
        device = st.selectbox("Compute Device", options=["auto", "cpu", "cuda"], index=0)
        det_conf = st.slider("Plate Detection Confidence", min_value=0.10, max_value=0.95, value=DEFAULT_DETECTION_CONF, step=0.05)
        ocr_conf = st.slider("EasyOCR Confidence", min_value=0.05, max_value=0.95, value=DEFAULT_OCR_CONF, step=0.05)

        st.divider()
        st.markdown("### Active Rules Summary")
        rules = service.rules
        r1, r2 = st.columns(2)
        r1.metric("Speed Limit (km/h)", f"{rules.speed_limit_kmh:.0f}")
        r2.metric("Tolerance (km/h)", f"+{rules.speed_tolerance_kmh:.0f}")
        r3, r4 = st.columns(2)
        r3.metric("Cooldown", f"{rules.cooldown_seconds}s")
        r4.metric("Due Window", f"{rules.due_days} days")

        st.divider()
        vehicles = service.list_vehicles()
        challans = service.list_challans(limit=1000)
        unpaid = sum(1 for c in challans if c.status == "UNPAID")
        st.markdown("### System Ledger")
        s1, s2 = st.columns(2)
        s1.metric("Vehicles", len(vehicles))
        s2.metric("Unpaid Challans", unpaid)

        if smtp_configured():
            st.success("SMTP Email: Live Configured")
        else:
            st.info("SMTP Email: Simulated Mode")

        if st.button("Reload Models / Clear Cache", width="stretch"):
            st.cache_resource.clear()
            st.rerun()

    return device, det_conf, ocr_conf


def render_hero_banner(service: ChallanService, device: str) -> None:
    """Render top header banner with system status pills."""
    rules = service.rules
    smtp_pill = (
        '<span class="status-pill pill-green">SMTP: Live</span>'
        if smtp_configured()
        else '<span class="status-pill pill-amber">SMTP: Simulated</span>'
    )
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">🚔 Automatic Number Plate Recognition &amp; E-Challan System</div>
            <div class="hero-subtitle">
                Real-time YOLOv8 plate localization, EasyOCR recognition, automated traffic rule enforcement,
                and SQLite-backed E-Challan generation.
            </div>
            <div class="pill-row">
                <span class="status-pill pill-accent">Model: YOLOv8 + EasyOCR</span>
                <span class="status-pill">Device: {html.escape(device.upper())}</span>
                <span class="status-pill">Speed Limit: {rules.speed_limit_kmh:.0f} km/h (+{rules.speed_tolerance_kmh:.0f})</span>
                <span class="status-pill">Currency: {html.escape(rules.currency)}</span>
                {smtp_pill}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_anpr_tab(recognizer: NumberPlateRecognizer, service: ChallanService) -> None:
    """Tab 1: Interactive image, sample gallery, camera, and batch ANPR scanner."""
    st.subheader("License Plate Scanner (YOLOv8 + EasyOCR)")
    mode = st.radio(
        "Input Source",
        options=["Sample Gallery", "Upload Image", "Webcam Snapshot", "Batch Scan"],
        horizontal=True,
        key="anpr_input_mode",
    )

    frame: np.ndarray | None = None
    source_label = ""

    if mode == "Sample Gallery":
        samples = get_sample_images()
        if not samples:
            st.info("No sample images found (`car.jpg` or `test_images/`). Switch to Upload Image.")
            return
        selected_path = st.selectbox(
            "Choose a sample vehicle image",
            options=samples,
            format_func=lambda p: p.name if p.parent == BASE_DIR else f"test_images/{p.name}",
            key="anpr_sample_select",
        )
        frame = cv2.imread(str(selected_path))
        source_label = selected_path.name

    elif mode == "Upload Image":
        uploaded = st.file_uploader(
            "Upload a vehicle image",
            type=[ext.lstrip(".") for ext in sorted(IMAGE_EXTENSIONS)],
            key="anpr_single_upload",
        )
        if uploaded is not None:
            frame = decode_uploaded_image(uploaded)
            source_label = uploaded.name

    elif mode == "Webcam Snapshot":
        cam_img = st.camera_input("Capture a vehicle photo from webcam", key="anpr_camera")
        if cam_img is not None:
            frame = decode_uploaded_image(cam_img)
            source_label = "webcam_snapshot.jpg"

    else:
        render_batch_anpr(recognizer)
        return

    if frame is None:
        st.info("Upload or capture an image above to run license plate detection.")
        return

    t0 = time.perf_counter()
    with st.spinner(f"Scanning `{source_label}` for license plates..."):
        detections = recognizer.detect(frame)
        annotated = recognizer.annotate_frame(frame, detections)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    best_ocr = max((d.ocr_confidence for d in detections), default=0.0)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Plates Detected", len(detections))
    m2.metric("Readable Plates", sum(1 for d in detections if d.text))
    m3.metric("Best OCR Confidence", f"{best_ocr:.1%}")
    m4.metric("Inference Time", f"{elapsed_ms:.0f} ms")

    col_orig, col_ann = st.columns(2)
    with col_orig:
        st.image(bgr_to_rgb(frame), caption=f"Original Input ({source_label})", width="stretch")
    with col_ann:
        st.image(bgr_to_rgb(annotated), caption="YOLOv8 + EasyOCR Annotated Output", width="stretch")

    dl1, dl2, _ = st.columns([1, 1, 2])
    stem = Path(source_label).stem
    with dl1:
        st.download_button(
            "Download Annotated Image",
            data=encode_image_bytes(annotated, ".png"),
            file_name=f"{stem}_detected.png",
            mime="image/png",
            width="stretch",
        )
    with dl2:
        report_json = json.dumps({"source": source_label, "plates": [d.to_dict() for d in detections]}, indent=2)
        st.download_button(
            "Download JSON Report",
            data=report_json,
            file_name=f"{stem}_report.json",
            mime="application/json",
            width="stretch",
        )

    st.markdown("#### Detected Plate Breakdown")
    render_detection_cards(detections, service)


def render_batch_anpr(recognizer: NumberPlateRecognizer) -> None:
    """Batch ANPR scanning for multiple uploaded images or the test_images folder."""
    batch_src = st.radio(
        "Batch Source",
        options=["Upload Multiple Images", "Scan Local `test_images/` Folder"],
        horizontal=True,
        key="batch_src_radio",
    )

    items: list[tuple[str, np.ndarray]] = []
    if batch_src == "Upload Multiple Images":
        files = st.file_uploader(
            "Select multiple images",
            type=[ext.lstrip(".") for ext in sorted(IMAGE_EXTENSIONS)],
            accept_multiple_files=True,
            key="batch_multi_upload",
        )
        if files:
            for f in files:
                img = decode_uploaded_image(f)
                if img is not None:
                    items.append((f.name, img))
    else:
        folder_imgs = [p for p in get_sample_images() if p.parent == TEST_IMAGES_DIR]
        st.caption(f"Found **{len(folder_imgs)}** image(s) in `test_images/`.")
        if st.button("Load & Scan `test_images/`", type="primary", key="scan_test_folder_btn"):
            for p in folder_imgs:
                img = cv2.imread(str(p))
                if img is not None:
                    items.append((p.name, img))

    if batch_src == "Upload Multiple Images" and items:
        run_batch = st.button(f"Run Batch Scan ({len(items)} image(s))", type="primary", key="run_upload_batch_btn")
        if not run_batch:
            return
    elif not items:
        return

    progress = st.progress(0, text="Starting batch ANPR...")
    rows: list[dict[str, object]] = []
    gallery: list[tuple[str, np.ndarray]] = []
    json_records: list[dict[str, object]] = []

    for idx, (name, img) in enumerate(items, 1):
        dets = recognizer.detect(img)
        ann = recognizer.annotate_frame(img, dets)
        gallery.append((name, ann))
        json_records.append({"source": name, "plates": [d.to_dict() for d in dets]})
        if dets:
            for d in dets:
                rows.append({
                    "Image": name,
                    "Plate Text": d.text or "<unreadable>",
                    "Detection Conf": f"{d.detection_confidence:.1%}",
                    "OCR Conf": f"{d.ocr_confidence:.1%}",
                    "BBox": str(list(d.bbox)),
                })
        else:
            rows.append({"Image": name, "Plate Text": "None", "Detection Conf": "-", "OCR Conf": "-", "BBox": "-"})
        progress.progress(idx / len(items), text=f"Processed {idx}/{len(items)}: {name}")

    st.success(f"Batch scan complete across {len(items)} image(s).")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.download_button(
        "Download Batch JSON Report",
        data=json.dumps(json_records, indent=2),
        file_name="batch_anpr_report.json",
        mime="application/json",
    )

    cols = st.columns(3)
    for idx, (name, ann) in enumerate(gallery):
        with cols[idx % 3]:
            st.image(bgr_to_rgb(ann), caption=name, width="stretch")


def render_image_violation_studio(recognizer: NumberPlateRecognizer, service: ChallanService) -> None:
    """Image-based rule evaluation and E-Challan issuance."""
    left, right = st.columns([1.05, 1.35], gap="large")

    with left:
        src_type = st.radio("Image Source", ["Sample Gallery", "Upload Image"], horizontal=True, key="viol_img_src")
        frame: np.ndarray | None = None
        src_name = ""

        if src_type == "Sample Gallery":
            samples = get_sample_images()
            if samples:
                chosen = st.selectbox(
                    "Select Vehicle Image",
                    options=samples,
                    format_func=lambda p: p.name if p.parent == BASE_DIR else f"test_images/{p.name}",
                    key="viol_sample_select",
                )
                frame = cv2.imread(str(chosen))
                src_name = chosen.name
        else:
            up = st.file_uploader(
                "Upload Evidence Image",
                type=[ext.lstrip(".") for ext in sorted(IMAGE_EXTENSIONS)],
                key="viol_img_upload",
            )
            if up is not None:
                frame = decode_uploaded_image(up)
                src_name = up.name

        if frame is not None:
            st.image(bgr_to_rgb(frame), caption=f"Input Frame ({src_name})", width="stretch")

        rule_mode = st.radio(
            "Enforcement Trigger",
            ["Speed Radar Simulation", "Explicit Rule Violation"],
            horizontal=True,
            key="viol_rule_mode",
        )

        measured_speed: float | None = None
        forced_violation: str | None = None

        if rule_mode == "Speed Radar Simulation":
            measured_speed = float(st.slider("Measured Speed (km/h)", min_value=20, max_value=180, value=82, step=1))
            preview_code = service.evaluate_speed(measured_speed)
            limit = service.rules.speed_limit_kmh
            tol = service.rules.speed_tolerance_kmh
            if preview_code:
                rule = service.rules.violations[preview_code]
                st.warning(
                    f"Triggers **{rule.title}** (`{preview_code}`) — Fine: **{service.rules.currency} {rule.fine_amount:,.0f}** "
                    f"(Limit {limit:.0f} + {tol:.0f} km/h tolerance)"
                )
            else:
                st.success(f"Within speed limit ({limit:.0f} + {tol:.0f} km/h tolerance). No violation will be issued.")
        else:
            rule_codes = list(service.rules.violations.keys())
            forced_violation = st.selectbox(
                "Select Violation Rule",
                options=rule_codes,
                format_func=lambda c: f"{service.rules.violations[c].title} ({c}) — {service.rules.currency} {service.rules.violations[c].fine_amount:,.0f}",
                key="viol_forced_code",
            )

        send_email = st.checkbox(
            "Send Email Notification",
            value=False,
            help="Sends real email if SMTP_HOST/SMTP_USER/SMTP_PASSWORD are set, otherwise logs SIMULATED.",
            key="viol_img_email",
        )
        run_btn = st.button("🚨 Evaluate & Issue E-Challan", type="primary", width="stretch", disabled=frame is None)

    with right:
        st.markdown("#### Enforcement Result & E-Challan Slip")
        if not run_btn or frame is None:
            st.info("Configure an image and rule trigger on the left, then click **Evaluate & Issue E-Challan**.")
            return

        with st.spinner("Detecting plate, evaluating rules, and generating E-Challan slip..."):
            detections, annotated, issued, status_msg = process_frame_violation(
                recognizer,
                service,
                frame,
                src_name or "uploaded_image.jpg",
                measured_speed_kmh=measured_speed,
                forced_violation=forced_violation,
                send_email=send_email,
            )

        if issued:
            st.success(status_msg)
        elif detections:
            st.warning(status_msg)
        else:
            st.error(status_msg)

        st.image(bgr_to_rgb(annotated), caption="Annotated Evidence Frame", width="stretch")

        for rec in issued:
            render_issued_challan_card(rec)


def render_issued_challan_card(rec: ChallanRecord) -> None:
    """Display an issued E-Challan slip and downloadable files."""
    with st.container(border=True):
        c1, c2 = st.columns([1.4, 1.0])
        with c1:
            st.markdown(
                f"**Challan ID:** `{rec.challan_id}` &nbsp; {render_status_badge(rec.status)}  \n"
                f"**Plate:** `{rec.plate_number}` &nbsp;|&nbsp; **Owner:** {rec.owner_name}  \n"
                f"**Violation:** {rec.violation_title} (`{rec.violation_code}`)  \n"
                f"**Details:** {rec.measured_value}  \n"
                f"**Fine:** **{rec.currency} {rec.fine_amount:,.0f}** &nbsp;|&nbsp; **Due:** `{rec.due_date}`  \n"
                f"**Email Status:** `{rec.email_status}`",
                unsafe_allow_html=True,
            )
        with c2:
            slip_path = resolve_challan_asset(rec.slip_image_path)
            if slip_path.is_file():
                st.download_button(
                    "Download Slip PNG",
                    data=slip_path.read_bytes(),
                    file_name=slip_path.name,
                    mime="image/png",
                    key=f"dl_slip_{rec.challan_id}_{time.time_ns()}",
                    width="stretch",
                )
            ev_path = resolve_challan_asset(rec.evidence_image_path)
            if ev_path.is_file():
                st.download_button(
                    "Download Evidence JPG",
                    data=ev_path.read_bytes(),
                    file_name=ev_path.name,
                    mime="image/jpeg",
                    key=f"dl_ev_{rec.challan_id}_{time.time_ns()}",
                    width="stretch",
                )

        if slip_path.is_file():
            st.image(str(slip_path), caption=f"Generated E-Challan Slip ({rec.challan_id})", width="stretch")


def render_video_violation_studio(recognizer: NumberPlateRecognizer, service: ChallanService) -> None:
    """Video upload & tracking-based traffic violation enforcement."""
    video_file = st.file_uploader(
        "Upload Traffic Video (.mp4, .avi, .mov, .mkv)",
        type=["mp4", "avi", "mov", "mkv", "wmv", "m4v"],
        key="viol_video_upload",
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        line_a = st.slider("Speed Line A (Y ratio)", 0.10, 0.90, 0.45, 0.01)
        line_b = st.slider("Speed / Stop Line B (Y ratio)", 0.10, 0.90, 0.72, 0.01)
    with c2:
        distance_m = st.number_input("Distance Between Lines (meters)", min_value=1.0, max_value=200.0, value=10.0, step=0.5)
        allowed_dir = st.selectbox("Allowed Traffic Direction", options=["none", "down", "up"], index=0)
    with c3:
        red_light = st.checkbox("Treat Signal as RED", value=False)
        save_video = st.checkbox("Save Annotated Video (.mp4)", value=True)
        send_email = st.checkbox("Send Email Alerts", value=False, key="viol_vid_email")

    with st.expander("Advanced Video & ROI Options"):
        vehicle_weights = st.text_input("YOLOv8 Vehicle Weights", value="yolov8n.pt")
        use_light_roi = st.checkbox("Enable Traffic Light HSV ROI", value=False)
        light_roi = None
        if use_light_roi:
            lx1, ly1, lx2, ly2 = st.columns(4)
            light_roi = (
                int(lx1.number_input("Light X1", 0, 4000, 100)),
                int(ly1.number_input("Light Y1", 0, 4000, 50)),
                int(lx2.number_input("Light X2", 0, 4000, 180)),
                int(ly2.number_input("Light Y2", 0, 4000, 180)),
            )
        use_np_roi = st.checkbox("Enable No-Parking Zone ROI", value=False)
        np_roi = None
        if use_np_roi:
            nx1, ny1, nx2, ny2 = st.columns(4)
            np_roi = (
                int(nx1.number_input("Zone X1", 0, 4000, 50)),
                int(ny1.number_input("Zone Y1", 0, 4000, 200)),
                int(nx2.number_input("Zone X2", 0, 4000, 350)),
                int(ny2.number_input("Zone Y2", 0, 4000, 450)),
            )

    if video_file is None:
        st.info("Upload a traffic video file above to analyze vehicle speeds, red-light crossings, wrong-way driving, or no-parking dwell violations.")
        return

    if st.button("🎬 Run Video Violation Analysis", type="primary", width="stretch"):
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        saved_video_path = UPLOADS_DIR / video_file.name
        saved_video_path.write_bytes(video_file.getvalue())

        progress_bar = st.progress(0, text="Initializing vehicle tracker & video stream...")
        status_txt = st.empty()
        preview_slot = st.empty()

        def on_frame(frame_idx: int, total_frames: int, annotated_frame: np.ndarray, issued_so_far: list[ChallanRecord]) -> None:
            if total_frames > 0:
                pct = min(frame_idx / total_frames, 1.0)
                progress_bar.progress(pct, text=f"Frame {frame_idx}/{total_frames} | Challans issued: {len(issued_so_far)}")
            else:
                status_txt.caption(f"Processed frame {frame_idx} | Challans issued: {len(issued_so_far)}")
            if frame_idx == 1 or frame_idx % 12 == 0:
                preview_slot.image(bgr_to_rgb(annotated_frame), caption=f"Live Preview — Frame {frame_idx}", width="stretch")

        issued = process_video_violations(
            plate_recognizer=recognizer,
            challan_service=service,
            source=saved_video_path,
            vehicle_weights=vehicle_weights,
            line_a_ratio=line_a,
            line_b_ratio=line_b,
            distance_meters=float(distance_m),
            allowed_direction=allowed_dir,
            red_light_forced=red_light,
            light_roi=light_roi,
            no_parking_roi=np_roi,
            send_email=send_email,
            save_video=save_video,
            show_window=False,
            output_dir=DEFAULT_OUTPUT_DIR,
            progress_callback=on_frame,
        )
        progress_bar.progress(1.0, text=f"Video analysis complete! Total E-Challans issued: {len(issued)}")

        out_video_path = DEFAULT_OUTPUT_DIR / f"{saved_video_path.stem}_violations.mp4"
        if save_video and out_video_path.is_file():
            st.download_button(
                "Download Annotated Violation Video (.mp4)",
                data=out_video_path.read_bytes(),
                file_name=out_video_path.name,
                mime="video/mp4",
            )

        if issued:
            st.success(f"Issued {len(issued)} E-Challan(s) from video analysis.")
            for rec in issued:
                render_issued_challan_card(rec)
        else:
            st.info("No violations with readable plates were triggered during video playback.")


def render_violation_tab(recognizer: NumberPlateRecognizer, service: ChallanService) -> None:
    """Tab 2: Image & Video Violation Studio."""
    st.subheader("Violation Enforcement & E-Challan Studio")
    sub_mode = st.radio(
        "Studio Mode",
        options=["Image Enforcement", "Video Traffic Enforcement"],
        horizontal=True,
        key="violation_studio_mode",
    )
    if sub_mode == "Image Enforcement":
        render_image_violation_studio(recognizer, service)
    else:
        render_video_violation_studio(recognizer, service)


def render_ledger_tab(service: ChallanService) -> None:
    """Tab 3: E-Challan SQLite Ledger, KPIs, Slip Viewer, and Status Management."""
    st.subheader("E-Challan Ledger & Analytics")
    challans = service.list_challans(limit=1000)
    currency = service.rules.currency

    total_count = len(challans)
    unpaid_items = [c for c in challans if c.status == "UNPAID"]
    paid_items = [c for c in challans if c.status == "PAID"]
    total_fines = sum(c.fine_amount for c in challans)
    outstanding = sum(c.fine_amount for c in unpaid_items)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.markdown(render_kpi_card("Total Challans", str(total_count), "Recorded in SQLite"), unsafe_allow_html=True)
    k2.markdown(render_kpi_card("Unpaid Cases", str(len(unpaid_items)), "Pending settlement", "kpi-danger"), unsafe_allow_html=True)
    k3.markdown(render_kpi_card("Paid Cases", str(len(paid_items)), "Resolved fines", "kpi-success"), unsafe_allow_html=True)
    k4.markdown(render_kpi_card("Total Fines", f"{currency} {total_fines:,.0f}", "All issued notices", "kpi-amber"), unsafe_allow_html=True)
    k5.markdown(render_kpi_card("Outstanding", f"{currency} {outstanding:,.0f}", "Uncollected balance", "kpi-danger"), unsafe_allow_html=True)

    if not challans:
        st.info("No E-Challans have been issued yet. Use the **Violation Studio** tab to evaluate an image or video.")
        return

    f1, f2, f3 = st.columns([1.4, 1.0, 1.0])
    search_term = f1.text_input("Search by Plate or Challan ID", placeholder="e.g. MYPL8S or CH-2026...", key="ledger_search")
    violation_options = ["ALL"] + sorted({c.violation_code for c in challans})
    selected_viol = f2.selectbox("Filter Violation", options=violation_options, key="ledger_viol_filter")
    selected_status = f3.selectbox("Filter Status", options=["ALL", "UNPAID", "PAID", "DISPUTED", "CANCELLED"], key="ledger_status_filter")

    filtered = challans
    if search_term.strip():
        q_raw = search_term.strip().upper()
        q_norm = normalize_plate(search_term)
        filtered = [
            c for c in filtered
            if q_raw in c.challan_id.upper()
            or (q_norm and q_norm in c.plate_number)
            or q_raw in c.owner_name.upper()
        ]
    if selected_viol != "ALL":
        filtered = [c for c in filtered if c.violation_code == selected_viol]
    if selected_status != "ALL":
        filtered = [c for c in filtered if c.status == selected_status]

    df = pd.DataFrame([
        {
            "Challan ID": c.challan_id,
            "Plate": c.plate_number,
            "Violation": c.violation_code,
            "Details": c.measured_value,
            "Fine": f"{c.currency} {c.fine_amount:,.0f}",
            "Owner": c.owner_name,
            "Status": c.status,
            "Issued At": c.issued_at,
            "Due Date": c.due_date,
            "Email": c.email_status,
        }
        for c in filtered
    ])
    st.dataframe(df, width="stretch", hide_index=True)

    if not filtered:
        st.warning("No challans match the current filters.")
        return

    csv_bytes = pd.DataFrame([asdict(c) for c in filtered]).to_csv(index=False).encode("utf-8")
    st.download_button("Export Filtered Ledger (CSV)", data=csv_bytes, file_name="echallan_ledger.csv", mime="text/csv")

    st.divider()
    st.markdown("#### Challan Slip Inspector & Status Management")
    selected_id = st.selectbox(
        "Select a Challan to inspect",
        options=[c.challan_id for c in filtered],
        format_func=lambda cid: next(
            f"{c.challan_id} · {c.plate_number} · {c.violation_code} · {c.status}"
            for c in filtered if c.challan_id == cid
        ),
        key="ledger_inspector_select",
    )
    record = next(c for c in filtered if c.challan_id == selected_id)

    c_left, c_right = st.columns([1.25, 1.0], gap="large")
    with c_left:
        slip_path = resolve_challan_asset(record.slip_image_path)
        if slip_path.is_file():
            st.image(str(slip_path), caption=f"E-Challan Slip — {record.challan_id}", width="stretch")
        else:
            st.warning(f"Slip file not found at `{slip_path}`.")

        ev_path = resolve_challan_asset(record.evidence_image_path)
        if ev_path.is_file():
            with st.expander("View Full Evidence Frame"):
                st.image(str(ev_path), caption="Violation Evidence Photo", width="stretch")

    with c_right:
        with st.container(border=True):
            st.markdown(f"### {record.challan_id}")
            st.markdown(f"**Status:** {render_status_badge(record.status)}", unsafe_allow_html=True)
            st.markdown(
                f"- **Plate Number:** `{record.plate_number}`\n"
                f"- **Owner:** {record.owner_name}\n"
                f"- **Email / Phone:** {record.owner_email or 'N/A'} | {record.owner_phone or 'N/A'}\n"
                f"- **Violation:** {record.violation_title} (`{record.violation_code}`)\n"
                f"- **Measured Details:** {record.measured_value}\n"
                f"- **Fine Amount:** {record.currency} {record.fine_amount:,.0f}\n"
                f"- **Issued At:** `{record.issued_at}`\n"
                f"- **Due Date:** `{record.due_date}`\n"
                f"- **Email Dispatch:** `{record.email_status}`"
            )

            new_status = st.selectbox(
                "Update Payment / Case Status",
                options=["UNPAID", "PAID", "DISPUTED", "CANCELLED"],
                index=["UNPAID", "PAID", "DISPUTED", "CANCELLED"].index(record.status)
                if record.status in {"UNPAID", "PAID", "DISPUTED", "CANCELLED"}
                else 0,
                key=f"status_sel_{record.challan_id}",
            )
            b1, b2 = st.columns(2)
            with b1:
                if st.button("Save Status", type="primary", width="stretch", key=f"save_status_{record.challan_id}"):
                    service.update_challan_status(record.challan_id, new_status)
                    st.success(f"Updated {record.challan_id} to {new_status}.")
                    st.rerun()
            with b2:
                if slip_path.is_file():
                    st.download_button(
                        "Download Slip PNG",
                        data=slip_path.read_bytes(),
                        file_name=slip_path.name,
                        mime="image/png",
                        width="stretch",
                        key=f"insp_dl_{record.challan_id}",
                    )


def render_registry_and_rules_tab(service: ChallanService) -> None:
    """Tab 4: Vehicle Registry management and live rules.json editor."""
    col_reg, col_rules = st.columns([1.15, 1.0], gap="large")

    with col_reg:
        st.subheader("Registered Vehicle Owners (SQLite)")
        query = st.text_input("Search Vehicles", placeholder="Search plate, owner, or model...", key="veh_search")
        vehicles = service.list_vehicles(search_query=query)
        if vehicles:
            v_df = pd.DataFrame([asdict(v) for v in vehicles])
            v_df.columns = ["Plate", "Owner Name", "Email", "Phone", "Vehicle Model"]
            st.dataframe(v_df, width="stretch", hide_index=True)
        else:
            st.info("No matching vehicle records found.")

        with st.form("register_vehicle_form", clear_on_submit=False):
            st.markdown("#### Register or Update Vehicle")
            f1, f2 = st.columns(2)
            plate_in = f1.text_input("Plate Number*", placeholder="e.g. LB66HXX")
            owner_in = f2.text_input("Owner Name*", placeholder="e.g. Jane Doe")
            f3, f4 = st.columns(2)
            email_in = f3.text_input("Email", placeholder="jane@example.com")
            phone_in = f4.text_input("Phone", placeholder="+92-300-1112233")
            model_in = st.text_input("Vehicle Model", placeholder="e.g. Toyota Corolla")
            submitted = st.form_submit_button("Save Vehicle Record", type="primary", width="stretch")
            if submitted:
                if not normalize_plate(plate_in) or not owner_in.strip():
                    st.error("Both **Plate Number** and **Owner Name** are required.")
                else:
                    service.register_vehicle(
                        VehicleRecord(plate_in, owner_in, email_in, phone_in, model_in.strip() or "Unknown Vehicle")
                    )
                    st.success(f"Saved vehicle `{normalize_plate(plate_in)}` for {owner_in.strip()}.")
                    st.rerun()

        if vehicles:
            with st.expander("Remove Vehicle Record"):
                del_plate = st.selectbox("Select Plate to Remove", options=[v.plate_number for v in vehicles], key="del_veh_sel")
                if st.button("Delete Selected Vehicle", type="secondary"):
                    service.delete_vehicle(del_plate)
                    st.success(f"Removed `{del_plate}` from registry.")
                    st.rerun()

    with col_rules:
        st.subheader("Traffic Rules & Fine Schedule (`rules.json`)")
        raw_rules = json.loads(DEFAULT_RULES_PATH.read_text(encoding="utf-8"))

        with st.form("rules_editor_form"):
            r1, r2 = st.columns(2)
            speed_limit = r1.number_input("Speed Limit (km/h)", min_value=10, max_value=200, value=int(raw_rules.get("speed_limit_kmh", 60)))
            tolerance = r2.number_input("Speed Tolerance (km/h)", min_value=0, max_value=30, value=int(raw_rules.get("speed_tolerance_kmh", 5)))
            r3, r4 = st.columns(2)
            cooldown = r3.number_input("Cooldown (seconds)", min_value=0, max_value=3600, value=int(raw_rules.get("cooldown_seconds", 60)))
            due_days = r4.number_input("Due Window (days)", min_value=1, max_value=90, value=int(raw_rules.get("due_days", 7)))
            r5, r6 = st.columns(2)
            wrong_way_px = r5.number_input("Wrong-Way Min Displacement (px)", min_value=5, max_value=500, value=int(raw_rules.get("wrong_way_min_displacement_px", 25)))
            dwell_sec = r6.number_input("No-Parking Dwell (seconds)", min_value=1.0, max_value=300.0, value=float(raw_rules.get("no_parking_dwell_seconds", 10.0)), step=0.5)

            st.markdown("#### Violation Fines")
            updated_fines: dict[str, float] = {}
            currency = str(raw_rules.get("currency", "PKR"))
            for code, v_data in raw_rules.get("violations", {}).items():
                updated_fines[code] = st.number_input(
                    f"{v_data['title']} (`{code}`) — {currency}",
                    min_value=0.0,
                    max_value=1000000.0,
                    value=float(v_data["fine_amount"]),
                    step=100.0,
                    key=f"fine_input_{code}",
                )

            if st.form_submit_button("Save Traffic Rules", type="primary", width="stretch"):
                raw_rules["speed_limit_kmh"] = int(speed_limit)
                raw_rules["speed_tolerance_kmh"] = int(tolerance)
                raw_rules["cooldown_seconds"] = int(cooldown)
                raw_rules["due_days"] = int(due_days)
                raw_rules["wrong_way_min_displacement_px"] = int(wrong_way_px)
                raw_rules["no_parking_dwell_seconds"] = float(dwell_sec)
                for code, fine in updated_fines.items():
                    raw_rules["violations"][code]["fine_amount"] = int(fine) if float(fine).is_integer() else float(fine)
                DEFAULT_RULES_PATH.write_text(json.dumps(raw_rules, indent=2), encoding="utf-8")
                st.success("Updated `rules.json`. New thresholds and fines are now active.")
                st.rerun()


def main() -> None:
    """Render the Streamlit ANPR & E-Challan Command Center."""
    configure_logging()
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    service = get_challan_service()
    device, det_conf, ocr_conf = render_sidebar(service)
    render_hero_banner(service, device)

    recognizer = get_recognizer(device=device, conf=det_conf, ocr_conf=ocr_conf)

    tab_scan, tab_viol, tab_ledger, tab_registry = st.tabs([
        "🔍 Plate Scanner (ANPR)",
        "🚨 Violation & E-Challan Studio",
        "📋 E-Challan Ledger",
        "🚗 Registry & Rules",
    ])

    with tab_scan:
        render_anpr_tab(recognizer, service)
    with tab_viol:
        render_violation_tab(recognizer, service)
    with tab_ledger:
        render_ledger_tab(service)
    with tab_registry:
        render_registry_and_rules_tab(service)


if __name__ == "__main__":
    main()
