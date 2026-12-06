"""Traffic Rules Engine, Vehicle Registry, and E-Challan Dispatch Service."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import smtplib
import sqlite3
import sys
import uuid
from dataclasses import astuple, dataclass
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger("echallan")
DEFAULT_RULES_PATH = Path(__file__).resolve().parent / "rules.json"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
DEFAULT_DB_PATH = DEFAULT_OUTPUT_DIR / "echallan.db"


def normalize_plate(plate_text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", plate_text.upper())


@dataclass(slots=True)
class ViolationRule:
    code: str
    title: str
    description: str
    fine_amount: float


@dataclass(slots=True)
class TrafficRules:
    currency: str
    due_days: int
    speed_limit_kmh: float
    speed_tolerance_kmh: float
    cooldown_seconds: int
    wrong_way_min_displacement_px: int
    no_parking_dwell_seconds: float
    violations: dict[str, ViolationRule]


@dataclass(slots=True)
class VehicleRecord:
    plate_number: str
    owner_name: str
    email: str
    phone: str
    vehicle_model: str


@dataclass(slots=True)
class ChallanRecord:
    challan_id: str
    plate_number: str
    violation_code: str
    violation_title: str
    measured_value: str
    fine_amount: float
    currency: str
    owner_name: str
    owner_email: str
    owner_phone: str
    evidence_image_path: str
    slip_image_path: str
    issued_at: str
    due_date: str
    email_status: str
    status: str


def load_rules(rules_path: Path = DEFAULT_RULES_PATH) -> TrafficRules:
    """Load traffic rules and fine amounts from rules.json."""
    if not rules_path.is_file():
        raise FileNotFoundError(f"Traffic rules file not found: {rules_path}")
    raw = json.loads(rules_path.read_text(encoding="utf-8"))
    violations = {
        code: ViolationRule(code, str(v["title"]), str(v["description"]), float(v["fine_amount"]))
        for code, v in raw.get("violations", {}).items()
    }
    if not violations:
        raise ValueError(f"No violation rules defined in {rules_path}")
    return TrafficRules(
        currency=str(raw.get("currency", "PKR")),
        due_days=int(raw.get("due_days", 7)),
        speed_limit_kmh=float(raw.get("speed_limit_kmh", 60)),
        speed_tolerance_kmh=float(raw.get("speed_tolerance_kmh", 5)),
        cooldown_seconds=int(raw.get("cooldown_seconds", 60)),
        wrong_way_min_displacement_px=int(raw.get("wrong_way_min_displacement_px", 25)),
        no_parking_dwell_seconds=float(raw.get("no_parking_dwell_seconds", 10.0)),
        violations=violations,
    )


class ChallanService:
    """Evaluates rules, stores vehicles/challans in SQLite, and generates slips."""

    def __init__(
        self,
        db_path: Path = DEFAULT_DB_PATH,
        rules_path: Path = DEFAULT_RULES_PATH,
        output_dir: Path = DEFAULT_OUTPUT_DIR,
        seed_demo_data: bool = True,
    ) -> None:
        self.db_path = db_path
        self.output_dir = output_dir
        self.rules = load_rules(rules_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()
        if seed_demo_data:
            self.seed_sample_vehicles()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS vehicles (
                    plate_number TEXT PRIMARY KEY, owner_name TEXT NOT NULL,
                    email TEXT NOT NULL, phone TEXT NOT NULL, vehicle_model TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS challans (
                    challan_id TEXT PRIMARY KEY, plate_number TEXT NOT NULL,
                    violation_code TEXT NOT NULL, violation_title TEXT NOT NULL,
                    measured_value TEXT NOT NULL, fine_amount REAL NOT NULL,
                    currency TEXT NOT NULL, owner_name TEXT NOT NULL,
                    owner_email TEXT NOT NULL, owner_phone TEXT NOT NULL,
                    evidence_image_path TEXT NOT NULL, slip_image_path TEXT NOT NULL,
                    issued_at TEXT NOT NULL, due_date TEXT NOT NULL,
                    email_status TEXT NOT NULL, status TEXT NOT NULL
                );
                """
            )

    def seed_sample_vehicles(self) -> None:
        samples = [
            ("MYPL8S", "Kamran Sial", "owner.mypl8s@example.com", "+92-300-0000001", "Volkswagen Tiguan"),
            ("LEA1234", "Ali Raza", "ali.raza@example.com", "+92-300-0000002", "Honda Civic"),
            ("ISB909", "Sara Khan", "sara.khan@example.com", "+92-300-0000003", "Toyota Corolla"),
            ("KHI4521", "Usman Tariq", "usman.tariq@example.com", "+92-300-0000004", "Suzuki Alto"),
        ]
        with self._connect() as conn:
            conn.executemany("INSERT OR IGNORE INTO vehicles VALUES (?, ?, ?, ?, ?)", samples)

    def register_vehicle(self, vehicle: VehicleRecord) -> None:
        plate = normalize_plate(vehicle.plate_number)
        if not plate:
            raise ValueError("Plate number cannot be empty.")
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO vehicles VALUES (?, ?, ?, ?, ?)",
                (plate, vehicle.owner_name.strip(), vehicle.email.strip(), vehicle.phone.strip(), vehicle.vehicle_model.strip()),
            )

    def list_vehicles(self, search_query: str = "") -> list[VehicleRecord]:
        """List registered vehicles, optionally filtered by plate or owner."""
        query = search_query.strip()
        with self._connect() as conn:
            if query:
                like = f"%{query}%"
                rows = conn.execute(
                    "SELECT * FROM vehicles WHERE plate_number LIKE ? OR owner_name LIKE ? OR vehicle_model LIKE ? ORDER BY plate_number ASC",
                    (f"%{normalize_plate(query) or query}%", like, like),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM vehicles ORDER BY plate_number ASC").fetchall()
        return [VehicleRecord(**dict(row)) for row in rows]

    def delete_vehicle(self, plate_number: str) -> bool:
        """Delete a vehicle record by plate number."""
        plate = normalize_plate(plate_number)
        if not plate:
            return False
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM vehicles WHERE plate_number = ?", (plate,))
            return cur.rowcount > 0

    def lookup_vehicle(self, plate_number: str) -> VehicleRecord | None:
        plate = normalize_plate(plate_number)
        if not plate:
            return None
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM vehicles WHERE plate_number = ?", (plate,)).fetchone()
        return VehicleRecord(**dict(row)) if row else None

    def evaluate_speed(self, measured_speed_kmh: float) -> str | None:
        if measured_speed_kmh <= self.rules.speed_limit_kmh + self.rules.speed_tolerance_kmh:
            return None
        if measured_speed_kmh - self.rules.speed_limit_kmh > 20.0 and "OVERSPEED_MAJOR" in self.rules.violations:
            return "OVERSPEED_MAJOR"
        return "OVERSPEED_MINOR" if "OVERSPEED_MINOR" in self.rules.violations else None

    def _is_in_cooldown(self, plate: str, violation_code: str, now_utc: datetime) -> bool:
        if self.rules.cooldown_seconds <= 0:
            return False
        with self._connect() as conn:
            row = conn.execute(
                "SELECT issued_at FROM challans WHERE plate_number = ? AND violation_code = ? ORDER BY issued_at DESC LIMIT 1",
                (plate, violation_code),
            ).fetchone()
        try:
            return bool(row) and (now_utc - datetime.fromisoformat(row["issued_at"])).total_seconds() < self.rules.cooldown_seconds
        except ValueError:
            return False

    @staticmethod
    def _render_challan_slip(
        slip_path: Path, challan_id: str, plate: str, rule: ViolationRule, details: str,
        currency: str, vehicle: VehicleRecord | None, issued_at: str, due_date: str,
        evidence_frame: np.ndarray, plate_crop: np.ndarray | None,
    ) -> None:
        w, h, font = 920, 560, cv2.FONT_HERSHEY_SIMPLEX
        canvas = np.full((h, w, 3), 245, dtype=np.uint8)
        cv2.rectangle(canvas, (0, 0), (w, 72), (24, 34, 56), -1)
        cv2.putText(canvas, "AUTOMATED TRAFFIC E-CHALLAN NOTICE", (24, 46), font, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"ID: {challan_id}", (w - 250, 44), font, 0.6, (180, 220, 255), 2, cv2.LINE_AA)

        fields = [
            ("Plate Number:", plate),
            ("Owner:", vehicle.owner_name if vehicle else "Unregistered Owner"),
            ("Vehicle:", vehicle.vehicle_model if vehicle else "Unknown Vehicle"),
            ("Contact:", f"{vehicle.phone} | {vehicle.email}" if vehicle else "N/A"),
            ("Violation:", f"{rule.title} ({rule.code})"),
            ("Details:", details),
            ("Fine Amount:", f"{currency} {rule.fine_amount:,.0f}"),
            ("Issued At:", issued_at),
            ("Due Date:", due_date),
            ("Status:", "UNPAID"),
        ]
        for idx, (k, v) in enumerate(fields):
            y = 115 + idx * 38
            cv2.putText(canvas, k, (28, y), font, 0.56, (70, 70, 70), 1, cv2.LINE_AA)
            cv2.putText(canvas, v[:42], (170, y), font, 0.56, (0, 0, 200) if k == "Fine Amount:" else (20, 20, 20),
                        2 if k in ("Plate Number:", "Fine Amount:") else 1, cv2.LINE_AA)

        ev_w, ev_h, ev_x, ev_y = 370, 260, w - 394, 100
        canvas[ev_y : ev_y + ev_h, ev_x : ev_x + ev_w] = cv2.resize(evidence_frame, (ev_w, ev_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(canvas, (ev_x, ev_y), (ev_x + ev_w, ev_y + ev_h), (40, 40, 40), 2)
        cv2.putText(canvas, "Violation Evidence Frame", (ev_x, ev_y - 8), font, 0.5, (60, 60, 60), 1, cv2.LINE_AA)

        if plate_crop is not None and plate_crop.size > 0:
            ch = 90
            cw = min(ev_w, max(80, int(plate_crop.shape[1] * (ch / max(plate_crop.shape[0], 1)))))
            cx, cy = ev_x + (ev_w - cw) // 2, ev_y + ev_h + 36
            canvas[cy : cy + ch, cx : cx + cw] = cv2.resize(plate_crop, (cw, ch), interpolation=cv2.INTER_CUBIC)
            cv2.rectangle(canvas, (cx, cy), (cx + cw, cy + ch), (0, 180, 0), 2)
            cv2.putText(canvas, "Captured License Plate", (ev_x, cy - 10), font, 0.5, (60, 60, 60), 1, cv2.LINE_AA)

        cv2.imwrite(str(slip_path), canvas)

    @staticmethod
    def _send_email_notification(challan: ChallanRecord, evidence_path: Path, slip_path: Path) -> str:
        host, user, password = os.getenv("SMTP_HOST", "").strip(), os.getenv("SMTP_USER", "").strip(), os.getenv("SMTP_PASSWORD", "").strip()
        port = int(os.getenv("SMTP_PORT", "587"))
        if not (host and user and password):
            return "SIMULATED (set SMTP_HOST, SMTP_USER, SMTP_PASSWORD to send real emails)"
        if not challan.owner_email:
            return "SKIPPED (no owner email on file)"

        msg = EmailMessage()
        msg["Subject"] = f"Traffic E-Challan Notice {challan.challan_id} - {challan.plate_number}"
        msg["From"] = os.getenv("SMTP_FROM", user).strip()
        msg["To"] = challan.owner_email
        msg.set_content(
            f"Dear {challan.owner_name},\n\nAn automated E-Challan was issued for {challan.plate_number}.\n\n"
            f"Challan ID : {challan.challan_id}\nViolation  : {challan.violation_title} ({challan.violation_code})\n"
            f"Details    : {challan.measured_value}\nFine Amount: {challan.currency} {challan.fine_amount:,.0f}\n"
            f"Issued At  : {challan.issued_at}\nDue Date   : {challan.due_date}\n"
        )
        for path in (slip_path, evidence_path):
            if path.is_file():
                msg.add_attachment(path.read_bytes(), maintype="image", subtype=path.suffix.lstrip(".") or "png", filename=path.name)
        try:
            with smtplib.SMTP(host, port, timeout=15) as server:
                server.starttls()
                server.login(user, password)
                server.send_message(msg)
            return "SENT"
        except Exception as exc:
            logger.warning("Failed to send email: %s", exc)
            return f"FAILED ({exc})"

    def issue_challan(
        self, plate_number: str, violation_code: str, evidence_frame: np.ndarray,
        plate_crop: np.ndarray | None = None, measured_value: str = "", send_email: bool = False,
    ) -> ChallanRecord | None:
        plate = normalize_plate(plate_number)
        if not plate:
            logger.warning("Cannot issue challan: OCR plate text is empty.")
            return None
        if violation_code not in self.rules.violations:
            raise ValueError(f"Unknown violation code '{violation_code}'.")

        now_utc = datetime.now(timezone.utc)
        if self._is_in_cooldown(plate, violation_code, now_utc):
            logger.info("Cooldown active for %s (%s); skipping.", plate, violation_code)
            return None

        rule = self.rules.violations[violation_code]
        vehicle = self.lookup_vehicle(plate)
        challan_id = f"CH-{now_utc.strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
        issued_iso = now_utc.replace(microsecond=0).isoformat()
        due_iso = (now_utc + timedelta(days=self.rules.due_days)).date().isoformat()

        challans_dir = self.output_dir / "challans"
        challans_dir.mkdir(parents=True, exist_ok=True)
        evidence_path = challans_dir / f"{challan_id}_{plate}_evidence.jpg"
        slip_path = challans_dir / f"{challan_id}_{plate}_slip.png"
        details = measured_value or rule.description

        cv2.imwrite(str(evidence_path), evidence_frame)
        self._render_challan_slip(
            slip_path, challan_id, plate, rule, details, self.rules.currency, vehicle, issued_iso, due_iso, evidence_frame, plate_crop
        )

        record = ChallanRecord(
            challan_id, plate, rule.code, rule.title, details, rule.fine_amount, self.rules.currency,
            vehicle.owner_name if vehicle else "Unregistered Owner",
            vehicle.email if vehicle else "", vehicle.phone if vehicle else "",
            str(evidence_path), str(slip_path), issued_iso, due_iso, "NOT_REQUESTED", "UNPAID",
        )
        if send_email:
            record.email_status = self._send_email_notification(record, evidence_path, slip_path)

        with self._connect() as conn:
            conn.execute("INSERT INTO challans VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", astuple(record))

        logger.info("CHALLAN ISSUED | %s | Plate=%s | Owner=%s | Violation=%s | Fine=%s %.0f | Email=%s",
                    record.challan_id, record.plate_number, record.owner_name,
                    record.violation_code, record.currency, record.fine_amount, record.email_status)
        return record

    def list_challans(self, plate_number: str | None = None, limit: int = 50) -> list[ChallanRecord]:
        with self._connect() as conn:
            if plate_number:
                rows = conn.execute(
                    "SELECT * FROM challans WHERE plate_number = ? ORDER BY issued_at DESC LIMIT ?",
                    (normalize_plate(plate_number), limit),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM challans ORDER BY issued_at DESC LIMIT ?", (limit,)).fetchall()
        return [ChallanRecord(**dict(row)) for row in rows]

    def update_challan_status(self, challan_id: str, status: str) -> bool:
        """Update payment/resolution status for an issued challan."""
        normalized = status.strip().upper()
        if normalized not in {"UNPAID", "PAID", "DISPUTED", "CANCELLED"}:
            raise ValueError(f"Unsupported challan status: {status}")
        with self._connect() as conn:
            cur = conn.execute("UPDATE challans SET status = ? WHERE challan_id = ?", (normalized, challan_id))
            return cur.rowcount > 0


def _cli() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description="Manage the E-Challan vehicle registry and challan ledger.")
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="SQLite database path.")
    p.add_argument("--rules", type=Path, default=DEFAULT_RULES_PATH, help="Path to rules.json.")
    p.add_argument("--list", action="store_true", help="List recent issued challans.")
    p.add_argument("--plate", type=str, default=None, help="Filter challans or register plate.")
    p.add_argument("--register", action="store_true", help="Register or update a vehicle owner.")
    p.add_argument("--owner", type=str, default="", help="Owner name (with --register).")
    p.add_argument("--email", type=str, default="", help="Owner email (with --register).")
    p.add_argument("--phone", type=str, default="", help="Owner phone (with --register).")
    p.add_argument("--model", type=str, default="", help="Vehicle model (with --register).")
    args = p.parse_args()

    service = ChallanService(db_path=args.db, rules_path=args.rules)
    if args.register:
        if not (args.plate and args.owner):
            logger.error("--register requires --plate and --owner.")
            return 1
        service.register_vehicle(VehicleRecord(args.plate, args.owner, args.email, args.phone, args.model or "Unknown Vehicle"))
        logger.info("Registered vehicle %s for owner %s.", normalize_plate(args.plate), args.owner)
        return 0

    challans = service.list_challans(plate_number=args.plate)
    if not challans:
        logger.info("No challans found.")
    for item in challans:
        print(f"{item.challan_id} | {item.plate_number} | {item.violation_code} | {item.currency} {item.fine_amount:.0f} | "
              f"{item.owner_name} | {item.status} | Slip: {item.slip_image_path}")
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
