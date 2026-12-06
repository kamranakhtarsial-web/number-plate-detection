"""Automated Traffic Violation & E-Challan Detection Pipeline."""

from __future__ import annotations

import argparse
import logging
import sys
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from challan_service import ChallanRecord, ChallanService, DEFAULT_DB_PATH, DEFAULT_RULES_PATH
from number_plate_detection import (
    DEFAULT_DETECTION_CONF,
    DEFAULT_OCR_CONF,
    IMAGE_EXTENSIONS,
    NumberPlateRecognizer,
    PlateDetection,
    VIDEO_EXTENSIONS,
    _safe_imshow,
    collect_images,
    configure_logging,
)

logger = logging.getLogger("violation_detector")
VEHICLE_CLASS_IDS = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


@dataclass(slots=True)
class TrackedVehicle:
    track_id: int
    class_name: str
    bbox: tuple[int, int, int, int]
    last_seen_frame: int
    history: deque[tuple[float, float, float]] = field(default_factory=lambda: deque(maxlen=60))
    line_a_time: float | None = None
    line_b_time: float | None = None
    estimated_speed_kmh: float | None = None
    dwell_start_time: float | None = None
    triggered_violations: set[str] = field(default_factory=set)

    @property
    def center(self) -> tuple[float, float]:
        return (self.bbox[0] + self.bbox[2]) / 2.0, (self.bbox[1] + self.bbox[3]) / 2.0


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = max(0, a[2] - a[0]) * max(0, a[3] - a[1]) + max(0, b[2] - b[0]) * max(0, b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class SimpleVehicleTracker:
    """Lightweight IoU tracker across consecutive video frames."""

    def __init__(self, iou_threshold: float = 0.30, max_missed_frames: int = 15) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed_frames = max_missed_frames
        self._next_id = 1
        self.tracks: dict[int, TrackedVehicle] = {}

    def update(self, detections: list[tuple[tuple[int, int, int, int], str]], frame_idx: int, ts: float) -> list[TrackedVehicle]:
        unmatched, active = set(self.tracks), []
        for bbox, cls_name in detections:
            best_id = max((tid for tid in unmatched if _iou(self.tracks[tid].bbox, bbox) > self.iou_threshold),
                          key=lambda tid: _iou(self.tracks[tid].bbox, bbox), default=None)
            if best_id is not None:
                track = self.tracks[best_id]
                track.bbox, track.class_name, track.last_seen_frame = bbox, cls_name, frame_idx
                unmatched.remove(best_id)
            else:
                track = TrackedVehicle(self._next_id, cls_name, bbox, frame_idx)
                self.tracks[track.track_id] = track
                self._next_id += 1
            track.history.append((ts, *track.center))
            active.append(track)

        for tid in [k for k, t in self.tracks.items() if frame_idx - t.last_seen_frame > self.max_missed_frames]:
            del self.tracks[tid]
        return active


def _is_light_red_hsv(frame: np.ndarray, roi: tuple[int, int, int, int]) -> bool:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = max(0, roi[0]), max(0, roi[1]), min(w, roi[2]), min(h, roi[3])
    if x2 <= x1 or y2 <= y1:
        return False
    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    red = cv2.countNonZero(cv2.inRange(hsv, np.array([0, 120, 120]), np.array([10, 255, 255]))) + \
          cv2.countNonZero(cv2.inRange(hsv, np.array([170, 120, 120]), np.array([180, 255, 255])))
    green = cv2.countNonZero(cv2.inRange(hsv, np.array([40, 80, 80]), np.array([90, 255, 255])))
    return red > max(15, green * 1.2)


def _detect_plate_for_vehicle(
    recognizer: NumberPlateRecognizer, frame: np.ndarray, vehicle_bbox: tuple[int, int, int, int] | None = None
) -> PlateDetection | None:
    h, w = frame.shape[:2]
    if vehicle_bbox is not None:
        vx1, vy1, vx2, vy2 = vehicle_bbox
        px, py = int((vx2 - vx1) * 0.08), int((vy2 - vy1) * 0.08)
        rx1, ry1, rx2, ry2 = max(0, vx1 - px), max(0, vy1 - py), min(w, vx2 + px), min(h, vy2 + py)
        if rx2 > rx1 and ry2 > ry1:
            readable = [d for d in recognizer.detect(frame[ry1:ry2, rx1:rx2]) if d.text]
            if readable:
                best = max(readable, key=lambda d: d.detection_confidence * max(d.ocr_confidence, 0.1))
                bx1, by1, bx2, by2 = best.bbox
                return PlateDetection((rx1 + bx1, ry1 + by1, rx1 + bx2, ry1 + by2), best.detection_confidence, best.text, best.ocr_confidence, best.crop)
    readable = [d for d in recognizer.detect(frame) if d.text]
    return max(readable, key=lambda d: d.detection_confidence * max(d.ocr_confidence, 0.1)) if readable else None


def process_frame_violation(
    plate_recognizer: NumberPlateRecognizer,
    challan_service: ChallanService,
    frame: np.ndarray,
    source_name: str,
    measured_speed_kmh: float | None = None,
    forced_violation: str | None = None,
    send_email: bool = False,
) -> tuple[list[PlateDetection], np.ndarray, list[ChallanRecord], str]:
    """Detect plates in one BGR frame, evaluate rule/speed, and issue E-Challans."""
    detections = plate_recognizer.detect(frame)
    annotated = plate_recognizer.annotate_frame(frame, detections)
    if not detections:
        msg = f"{source_name} | No license plate detected; no challan issued."
        logger.info(msg)
        return detections, annotated, [], msg

    code = forced_violation
    note = f"Measured {measured_speed_kmh:.1f} km/h" if measured_speed_kmh is not None else ""
    if code is None and measured_speed_kmh is not None:
        code = challan_service.evaluate_speed(measured_speed_kmh)
        note = f"Measured {measured_speed_kmh:.1f} km/h (Limit {challan_service.rules.speed_limit_kmh:.0f} km/h)"
        if code is None:
            msg = f"{source_name} | Speed {measured_speed_kmh:.1f} km/h within limit. No challan issued."
            logger.info(msg)
            return detections, annotated, [], msg
    if code is None:
        msg = f"{source_name} | No speed or violation supplied. Skipping."
        logger.info(msg)
        return detections, annotated, [], msg

    cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 40), (0, 0, 180), -1)
    cv2.putText(annotated, f"VIOLATION: {code}" + (f" | {note}" if note else ""), (12, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)

    issued = []
    for det in detections:
        if not det.text:
            logger.warning("%s | Plate at %s unreadable.", source_name, det.bbox)
            continue
        if (rec := challan_service.issue_challan(det.text, code, annotated, det.crop, note, send_email)) is not None:
            issued.append(rec)

    if issued:
        msg = f"Issued {len(issued)} E-Challan(s) for {code}."
    else:
        msg = f"Violation {code} triggered, but no new challan was issued (cooldown active or OCR unreadable)."
    return detections, annotated, issued, msg


def process_image_violation(
    plate_recognizer: NumberPlateRecognizer,
    challan_service: ChallanService,
    image_path: Path,
    measured_speed_kmh: float | None,
    forced_violation: str | None,
    send_email: bool,
    show_window: bool,
) -> list[ChallanRecord]:
    """Detect plates in one image, evaluate rule/speed, and issue E-Challans."""
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise RuntimeError(f"Could not read image: {image_path}")

    _, annotated, issued, _ = process_frame_violation(
        plate_recognizer,
        challan_service,
        frame,
        image_path.name,
        measured_speed_kmh,
        forced_violation,
        send_email,
    )

    if show_window:
        try:
            if _safe_imshow("E-Challan Violation Evidence", annotated):
                if issued and (slip := cv2.imread(issued[0].slip_image_path)) is not None:
                    _safe_imshow("Generated E-Challan Slip", slip)
                cv2.waitKey(0)
        finally:
            cv2.destroyAllWindows()
    return issued


def _crossed(prev_y: float, curr_y: float, line_y: int) -> bool:
    return (prev_y < line_y <= curr_y) or (prev_y > line_y >= curr_y)


def _check_track_violations(
    track: TrackedVehicle, ts: float, line_a_y: int, line_b_y: int, distance_m: float,
    allowed_dir: str, red_active: bool, no_parking_roi: tuple[int, int, int, int] | None, challan_service: ChallanService,
) -> list[tuple[str, str]]:
    violations: list[tuple[str, str]] = []
    cx, cy = track.center

    if len(track.history) >= 2:
        prev_y = track.history[-2][2]
        if track.line_a_time is None and _crossed(prev_y, cy, line_a_y):
            track.line_a_time = ts
        if track.line_a_time is not None and track.line_b_time is None and _crossed(prev_y, cy, line_b_y):
            track.line_b_time = ts
            dt = abs(track.line_b_time - track.line_a_time)
            if dt > 0.05:
                speed = (distance_m / dt) * 3.6
                track.estimated_speed_kmh = speed
                if (code := challan_service.evaluate_speed(speed)) and code not in track.triggered_violations:
                    violations.append((code, f"Estimated {speed:.1f} km/h (Limit {challan_service.rules.speed_limit_kmh:.0f} km/h)"))
        if red_active and "RED_LIGHT" not in track.triggered_violations and _crossed(prev_y, cy, line_b_y):
            violations.append(("RED_LIGHT", "Crossed stop line during RED signal"))

    if allowed_dir != "none" and len(track.history) >= 8 and "WRONG_WAY" not in track.triggered_violations:
        dy, min_disp = cy - track.history[0][2], challan_service.rules.wrong_way_min_displacement_px
        if (allowed_dir == "down" and dy < -min_disp) or (allowed_dir == "up" and dy > min_disp):
            violations.append(("WRONG_WAY", f"Moving opposite to permitted '{allowed_dir}' flow"))

    if no_parking_roi is not None and "NO_PARKING" not in track.triggered_violations:
        nx1, ny1, nx2, ny2 = no_parking_roi
        if nx1 <= cx <= nx2 and ny1 <= cy <= ny2:
            track.dwell_start_time = track.dwell_start_time or ts
            dwell = ts - track.dwell_start_time
            if dwell >= challan_service.rules.no_parking_dwell_seconds:
                violations.append(("NO_PARKING", f"Stopped in no-parking zone for {dwell:.1f}s"))
        else:
            track.dwell_start_time = None
    return violations


def process_video_violations(
    plate_recognizer: NumberPlateRecognizer, challan_service: ChallanService, source: str | Path,
    vehicle_weights: str, line_a_ratio: float, line_b_ratio: float, distance_meters: float,
    allowed_direction: str, red_light_forced: bool, light_roi: tuple[int, int, int, int] | None,
    no_parking_roi: tuple[int, int, int, int] | None, send_email: bool, save_video: bool,
    show_window: bool, output_dir: Path,
    progress_callback: Callable[[int, int, np.ndarray, list[ChallanRecord]], None] | None = None,
) -> list[ChallanRecord]:
    """Track vehicles in video/webcam and issue challans on violations."""
    vehicle_model = YOLO(vehicle_weights)
    tracker = SimpleVehicleTracker()
    cap_src: int | str = int(source) if isinstance(source, str) and source.isdigit() else str(source)
    cap = cv2.VideoCapture(cap_src)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {source}")

    writer, issued, gui = None, [], show_window
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if save_video and w > 0 and h > 0:
            output_dir.mkdir(parents=True, exist_ok=True)
            stem = f"webcam_{cap_src}" if isinstance(cap_src, int) else Path(str(source)).stem
            writer = cv2.VideoWriter(str(output_dir / f"{stem}_violations.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        line_a_y, line_b_y = int(h * line_a_ratio), int(h * line_b_ratio)
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            ts = frame_idx / fps
            annotated = frame.copy()
            red_active = red_light_forced or (light_roi is not None and _is_light_red_hsv(frame, light_roi))

            results = vehicle_model.predict(frame, conf=0.35, classes=list(VEHICLE_CLASS_IDS), device=plate_recognizer.device, verbose=False)
            boxes = [
                ((max(0, int(b.xyxy[0][0])), max(0, int(b.xyxy[0][1])), min(w, int(b.xyxy[0][2])), min(h, int(b.xyxy[0][3]))),
                 VEHICLE_CLASS_IDS.get(int(b.cls[0]), "vehicle"))
                for res in results for b in (res.boxes or ())
                if int(b.xyxy[0][2]) > int(b.xyxy[0][0]) and int(b.xyxy[0][3]) > int(b.xyxy[0][1])
            ]

            cv2.line(annotated, (0, line_a_y), (w, line_a_y), (255, 200, 0), 2)
            cv2.line(annotated, (0, line_b_y), (w, line_b_y), (0, 140, 255), 2)
            if no_parking_roi is not None:
                cv2.rectangle(annotated, no_parking_roi[:2], no_parking_roi[2:], (0, 0, 220), 2)

            for track in tracker.update(boxes, frame_idx, ts):
                pending = _check_track_violations(
                    track, ts, line_a_y, line_b_y, distance_meters, allowed_direction, red_active, no_parking_roi, challan_service
                )
                color = (0, 0, 255) if (track.triggered_violations or pending) else (0, 215, 0)
                cv2.rectangle(annotated, track.bbox[:2], track.bbox[2:], color, 2)
                lbl = f"ID {track.track_id} {track.class_name}" + (f" | {track.estimated_speed_kmh:.0f} km/h" if track.estimated_speed_kmh else "")
                cv2.putText(annotated, lbl, (track.bbox[0], max(20, track.bbox[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

                if pending:
                    plate_det = _detect_plate_for_vehicle(plate_recognizer, frame, track.bbox)
                    for code, detail in pending:
                        track.triggered_violations.add(code)
                        if plate_det is None or not plate_det.text:
                            logger.warning("Frame %d | Track %d (%s) plate unreadable.", frame_idx, track.track_id, code)
                            continue
                        evidence = plate_recognizer.annotate_frame(annotated, [plate_det])
                        if (rec := challan_service.issue_challan(plate_det.text, code, evidence, plate_det.crop, detail, send_email)) is not None:
                            issued.append(rec)

            if writer is not None:
                writer.write(annotated)
            if progress_callback is not None:
                progress_callback(frame_idx, total_frames, annotated, issued)
            if gui:
                gui = _safe_imshow("Traffic Rule Enforcement & E-Challan", annotated)
                if gui and (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show_window:
            cv2.destroyAllWindows()
    return issued


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    base = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Traffic Rule Enforcement & E-Challan System.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("-s", "--source", default=str(base / "car.jpg"), help="Image, folder, video, or webcam index (0).")
    p.add_argument("-o", "--output", type=Path, default=base / "outputs", help="Output directory.")
    p.add_argument("--rules", type=Path, default=DEFAULT_RULES_PATH, help="Path to rules.json.")
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="SQLite database path.")
    p.add_argument("--speed", type=float, default=None, help="Measured speed in km/h for image mode.")
    p.add_argument("--violation", type=str, default=None, help="Explicit violation code (e.g. RED_LIGHT).")
    p.add_argument("--vehicle-weights", default="yolov8n.pt", help="YOLOv8 weights for video vehicle tracking.")
    p.add_argument("--plate-weights", type=Path, default=None, help="Optional local YOLOv8 plate weights.")
    p.add_argument("--line-a", type=float, default=0.45, help="Normalized Y (0-1) for speed Line A.")
    p.add_argument("--line-b", type=float, default=0.72, help="Normalized Y (0-1) for speed/stop Line B.")
    p.add_argument("--distance-meters", type=float, default=10.0, help="Meters between Line A and Line B.")
    p.add_argument("--allowed-direction", choices=("down", "up", "none"), default="none", help="Allowed Y-axis flow.")
    p.add_argument("--red-light", action="store_true", help="Treat traffic signal as RED in video mode.")
    p.add_argument("--light-roi", type=int, nargs=4, metavar=("X1", "Y1", "X2", "Y2"), default=None, help="Traffic light ROI.")
    p.add_argument("--no-parking-roi", type=int, nargs=4, metavar=("X1", "Y1", "X2", "Y2"), default=None, help="No-parking ROI.")
    p.add_argument("--conf", type=float, default=DEFAULT_DETECTION_CONF, help="Plate detector confidence.")
    p.add_argument("--ocr-conf", type=float, default=DEFAULT_OCR_CONF, help="EasyOCR confidence threshold.")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="Inference device.")
    p.add_argument("--send-email", action="store_true", help="Send email notification via SMTP.")
    p.add_argument("--no-save", action="store_true", help="Skip saving output video.")
    p.add_argument("--no-show", action="store_true", help="Disable preview windows.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = parse_args(argv)
    src_str, src_path = str(args.source), Path(str(args.source))
    is_webcam = src_str.isdigit()

    if not is_webcam:
        if not src_path.exists():
            logger.error("Input source not found: %s", src_path)
            return 1
        if not src_path.is_dir() and src_path.suffix.lower() not in (IMAGE_EXTENSIONS | VIDEO_EXTENSIONS):
            logger.error("Unsupported file extension: %s", src_path.suffix)
            return 1

    try:
        challan_service = ChallanService(db_path=args.db, rules_path=args.rules, output_dir=args.output)
        recognizer = NumberPlateRecognizer(model_path=args.plate_weights, conf_threshold=args.conf, ocr_conf_threshold=args.ocr_conf, device=args.device)

        if not is_webcam and (src_path.is_dir() or src_path.suffix.lower() in IMAGE_EXTENSIONS):
            images = collect_images(src_path) if src_path.is_dir() else [src_path]
            if not images:
                logger.error("No supported images found in: %s", src_path)
                return 1
            for img in images:
                process_image_violation(recognizer, challan_service, img, args.speed, args.violation, args.send_email, not args.no_show)
            return 0

        process_video_violations(
            recognizer, challan_service, src_str if is_webcam else src_path, args.vehicle_weights,
            args.line_a, args.line_b, args.distance_meters, args.allowed_direction, args.red_light,
            tuple(args.light_roi) if args.light_roi else None,
            tuple(args.no_parking_roi) if args.no_parking_roi else None,
            args.send_email, not args.no_save, not args.no_show, args.output,
        )
        return 0
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        logger.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
