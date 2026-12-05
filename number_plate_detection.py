"""Automatic Number Plate Recognition (ANPR) using YOLOv8, EasyOCR, and OpenCV."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import easyocr
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

DEFAULT_REPO_ID = "Koushim/yolov8-license-plate-detection"
DEFAULT_MODEL_FILENAME = "best.pt"
DEFAULT_DETECTION_CONF = 0.40
DEFAULT_OCR_CONF = 0.20
PLATE_ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789- "
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v"}

logger = logging.getLogger("anpr")


@dataclass(slots=True)
class PlateDetection:
    bbox: tuple[int, int, int, int]
    detection_confidence: float
    text: str
    ocr_confidence: float
    crop: np.ndarray

    def to_dict(self) -> dict[str, object]:
        return {
            "text": self.text or None,
            "detection_confidence": round(self.detection_confidence, 4),
            "ocr_confidence": round(self.ocr_confidence, 4),
            "bbox": list(self.bbox),
        }


class NumberPlateRecognizer:
    """Detects license plates with YOLOv8 and reads text with EasyOCR."""

    def __init__(
        self,
        repo_id: str = DEFAULT_REPO_ID,
        filename: str = DEFAULT_MODEL_FILENAME,
        model_path: Path | None = None,
        conf_threshold: float = DEFAULT_DETECTION_CONF,
        ocr_conf_threshold: float = DEFAULT_OCR_CONF,
        device: str = "auto",
    ) -> None:
        if not 0.0 < conf_threshold <= 1.0:
            raise ValueError("Detection confidence threshold must be in (0, 1].")
        if not 0.0 <= ocr_conf_threshold <= 1.0:
            raise ValueError("OCR confidence threshold must be in [0, 1].")

        self.conf_threshold = conf_threshold
        self.ocr_conf_threshold = ocr_conf_threshold
        self.device = self._resolve_device(device)
        weights = self._resolve_weights(model_path, repo_id, filename)
        logger.info("Loading YOLOv8 weights: %s", weights)
        self.model = YOLO(str(weights))
        logger.info("Initializing EasyOCR on %s", self.device.upper())
        self.reader = easyocr.Reader(["en"], gpu=(self.device == "cuda"), verbose=False)

    @staticmethod
    def _resolve_device(device: str) -> str:
        choice = device.strip().lower()
        if choice == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if choice == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA unavailable; falling back to CPU.")
            return "cpu"
        if choice in ("cpu", "cuda"):
            return choice
        raise ValueError(f"Unsupported device '{device}'. Choose 'auto', 'cpu', or 'cuda'.")

    @staticmethod
    def _resolve_weights(model_path: Path | None, repo_id: str, filename: str) -> Path:
        if model_path is not None:
            if not model_path.is_file():
                raise FileNotFoundError(f"Custom model weights not found: {model_path}")
            return model_path
        try:
            return Path(hf_hub_download(repo_id=repo_id, filename=filename))
        except Exception as exc:
            logger.warning("HF download failed (%s); using local cache.", exc)
            return Path(hf_hub_download(repo_id=repo_id, filename=filename, local_files_only=True))

    @staticmethod
    def preprocess_plate(plate_crop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return upscaled grayscale and CLAHE-enhanced crops for OCR."""
        h, w = plate_crop.shape[:2]
        if h < 80:
            scale = min(4.0, max(2.0, 80.0 / max(h, 1)))
            plate_crop = cv2.resize(plate_crop, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
        denoised = cv2.bilateralFilter(gray, 9, 75, 75)
        enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(denoised)
        return gray, enhanced

    def _run_ocr(self, image: np.ndarray) -> tuple[str, float]:
        hits = self.reader.readtext(image, allowlist=PLATE_ALLOWLIST, detail=1, paragraph=False)
        hits.sort(key=lambda item: (round(item[0][0][1] / 20), item[0][0][0]))
        tokens, confs = [], []
        for _, raw_text, conf in hits:
            text = re.sub(r"\s+", " ", re.sub(r"[^A-Z0-9 -]", "", str(raw_text).upper())).strip()
            if text and float(conf) >= self.ocr_conf_threshold:
                tokens.append(text)
                confs.append(float(conf))
        return (" ".join(tokens), sum(confs) / len(confs)) if tokens else ("", 0.0)

    def _read_plate_text(self, plate_crop: np.ndarray) -> tuple[str, float]:
        gray, enhanced = self.preprocess_plate(plate_crop)
        text, conf = self._run_ocr(gray)
        if text and conf >= 0.75:
            return text, conf
        enh_text, enh_conf = self._run_ocr(enhanced)
        return (enh_text, enh_conf) if enh_text and enh_conf > conf else (text, conf)

    def detect(self, frame: np.ndarray) -> list[PlateDetection]:
        """Detect license plates and recognize text in a BGR image."""
        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty or invalid.")
        h, w = frame.shape[:2]
        detections: list[PlateDetection] = []
        for res in self.model.predict(frame, conf=self.conf_threshold, device=self.device, verbose=False):
            for box in res.boxes or ():
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
                if x2 > x1 and y2 > y1:
                    crop = frame[y1:y2, x1:x2]
                    text, ocr_conf = self._read_plate_text(crop)
                    detections.append(PlateDetection((x1, y1, x2, y2), float(box.conf[0]), text, ocr_conf, crop.copy()))
        detections.sort(key=lambda d: (d.bbox[0], d.bbox[1]))
        return detections

    @staticmethod
    def annotate_frame(frame: np.ndarray, detections: list[PlateDetection]) -> np.ndarray:
        """Draw boxes and plate labels onto a copy of the frame."""
        annotated = frame.copy()
        h, w = annotated.shape[:2]
        font, green = cv2.FONT_HERSHEY_SIMPLEX, (0, 215, 0)

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), green, 2)
            label = f"{det.text} ({det.detection_confidence:.0%})" if det.text else f"Plate ({det.detection_confidence:.0%}) | OCR N/A"
            (tw, th), base = cv2.getTextSize(label, font, 0.65, 2)
            bh = th + base + 10
            ly1 = y1 - bh if y1 >= bh else min(h - bh, y2)
            lx1 = max(0, min(x1, w - tw - 12))
            cv2.rectangle(annotated, (lx1, ly1), (min(w, lx1 + tw + 12), ly1 + bh), (20, 20, 20), -1)
            cv2.rectangle(annotated, (lx1, ly1), (min(w, lx1 + tw + 12), ly1 + bh), green, 1)
            cv2.putText(annotated, label, (lx1 + 6, ly1 + bh - base - 5), font, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        if not detections:
            cv2.rectangle(annotated, (0, 0), (w, 36), (25, 25, 25), -1)
            cv2.putText(annotated, "No license plate detected", (12, 24), font, 0.65, (0, 180, 255), 2, cv2.LINE_AA)
        return annotated


def _safe_imshow(title: str, image: np.ndarray) -> bool:
    try:
        cv2.imshow(title, image)
        return True
    except cv2.error as exc:
        logger.warning("OpenCV GUI unavailable (%s). Continuing headlessly.", exc)
        return False


def process_image(
    recognizer: NumberPlateRecognizer,
    image_path: Path,
    output_dir: Path | None,
    save_output: bool,
    save_crops: bool,
    show_window: bool,
) -> tuple[list[PlateDetection], bool]:
    frame = cv2.imread(str(image_path))
    if frame is None:
        logger.error("Could not read image: %s", image_path)
        return [], False

    detections = recognizer.detect(frame)
    annotated = recognizer.annotate_frame(frame, detections)
    for i, d in enumerate(detections, 1):
        logger.info("%s | Plate #%d: %-12s | det=%.2f | ocr=%.2f | bbox=%s",
                    image_path.name, i, d.text or "<unreadable>", d.detection_confidence, d.ocr_confidence, d.bbox)
    if not detections:
        logger.info("%s | No license plate detected.", image_path.name)

    if save_output and output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"{image_path.stem}_detected{image_path.suffix}"
        cv2.imwrite(str(out_path), annotated)
        logger.info("Saved annotated image: %s", out_path)
        if save_crops:
            crops_dir = output_dir / "crops"
            crops_dir.mkdir(parents=True, exist_ok=True)
            for i, d in enumerate(detections, 1):
                cv2.imwrite(str(crops_dir / f"{image_path.stem}_plate_{i}.png"), d.crop)

    stop = False
    if show_window and _safe_imshow("ANPR - Number Plate Detection", annotated):
        crops = [cv2.resize(d.crop, (max(1, int(d.crop.shape[1] * 100 / d.crop.shape[0])), 100))
                 for d in detections if d.crop.shape[0] > 0 and d.crop.shape[1] > 0]
        if crops:
            _safe_imshow("Detected Number Plate(s)", np.hstack(crops))
        stop = (cv2.waitKey(0) & 0xFF) in (ord("q"), 27)
    return detections, stop


def process_video(
    recognizer: NumberPlateRecognizer,
    source: str | Path,
    output_dir: Path | None,
    save_output: bool,
    show_window: bool,
) -> list[dict[str, object]]:
    cap_src: int | str = int(source) if isinstance(source, str) and source.isdigit() else str(source)
    cap = cv2.VideoCapture(cap_src)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {source}")

    writer, records, gui = None, [], show_window
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if save_output and output_dir is not None and w > 0 and h > 0:
            output_dir.mkdir(parents=True, exist_ok=True)
            stem = f"webcam_{cap_src}" if isinstance(cap_src, int) else Path(str(source)).stem
            out_video = output_dir / f"{stem}_detected.mp4"
            writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            logger.info("Writing annotated video: %s", out_video)

        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            detections = recognizer.detect(frame)
            annotated = recognizer.annotate_frame(frame, detections)
            if detections:
                records.append({"frame": frame_idx, "plates": [d.to_dict() for d in detections]})
                logger.info("Frame %d | Detected: %s", frame_idx, ", ".join(d.text or "<unreadable>" for d in detections))
            if writer is not None:
                writer.write(annotated)
            if gui:
                gui = _safe_imshow("ANPR - Live Number Plate Detection", annotated)
                if gui and (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show_window:
            cv2.destroyAllWindows()
    return records


def collect_images(directory: Path) -> list[Path]:
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def save_json_report(records: Iterable[dict[str, object]], json_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(list(records), indent=2), encoding="utf-8")
    logger.info("Saved JSON report: %s", json_path)


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
    warnings.filterwarnings("ignore", message=r".*(pin_memory.*no accelerator|torch\.quantize_per_tensor).*")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    base = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="ANPR using YOLOv8 + EasyOCR.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("-s", "--source", default=str(base / "car.jpg"), help="Image, folder, video, or webcam index (0).")
    p.add_argument("-o", "--output", default=str(base / "outputs"), help="Output directory.")
    p.add_argument("--weights", type=Path, default=None, help="Local YOLOv8 .pt weights path.")
    p.add_argument("--conf", type=float, default=DEFAULT_DETECTION_CONF, help="YOLO detection confidence (0-1).")
    p.add_argument("--ocr-conf", type=float, default=DEFAULT_OCR_CONF, help="EasyOCR confidence threshold (0-1).")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="Inference device.")
    p.add_argument("--no-save", action="store_true", help="Skip saving annotated outputs.")
    p.add_argument("--save-crops", action="store_true", help="Save cropped plate images.")
    p.add_argument("--json", action="store_true", help="Export detections to JSON.")
    p.add_argument("--no-show", action="store_true", help="Disable preview windows.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = parse_args(argv)
    out_dir, save_out, show = Path(args.output), not args.no_save, not args.no_show
    src_str, src_path = str(args.source), Path(str(args.source))
    is_webcam = src_str.isdigit()

    try:
        if not is_webcam:
            if not src_path.exists():
                logger.error("Input source not found: %s", src_path)
                return 1
            if not src_path.is_dir() and src_path.suffix.lower() not in (IMAGE_EXTENSIONS | VIDEO_EXTENSIONS):
                logger.error("Unsupported file extension: %s", src_path.suffix)
                return 1

        recognizer = NumberPlateRecognizer(model_path=args.weights, conf_threshold=args.conf, ocr_conf_threshold=args.ocr_conf, device=args.device)

        if is_webcam or (not src_path.is_dir() and src_path.suffix.lower() in VIDEO_EXTENSIONS):
            records = process_video(recognizer, src_str if is_webcam else src_path, out_dir, save_out, show)
            if args.json:
                save_json_report(records, out_dir / ("webcam_report.json" if is_webcam else f"{src_path.stem}_report.json"))
            return 0

        images = collect_images(src_path) if src_path.is_dir() else [src_path]
        if not images:
            logger.error("No supported images found in: %s", src_path)
            return 1

        report = []
        try:
            for img in images:
                dets, stop = process_image(recognizer, img, out_dir, save_out, args.save_crops, show)
                report.append({"source": str(img), "plates": [d.to_dict() for d in dets]})
                if stop:
                    break
        finally:
            if show:
                cv2.destroyAllWindows()

        if args.json:
            save_json_report(report, out_dir / ("detections.json" if src_path.is_dir() else f"{src_path.stem}_report.json"))
        return 0
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        logger.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
