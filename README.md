# Automatic Number Plate Recognition (ANPR) & E-Challan System

An end-to-end **ANPR and Automated Traffic E-Challan System** built with **YOLOv8**, **EasyOCR**, **OpenCV**, **SQLite**, and **Hugging Face Hub**.

It detects vehicle license plates in images, folders, videos, and live webcams, evaluates configurable driving rules (`rules.json`), looks up registered owners in SQLite, generates printable **E-Challan PNG slips** with evidence photos, and optionally sends SMTP email alerts.

---

## Visual Showcase

### 1. License Plate Detection (`number_plate_detection.py`)

| Sample Input (`car.jpg`) | Annotated Output (`MYPL8S` · 95% confidence) |
| :---: | :---: |
| <img src="car.jpg" width="380" alt="Original sample car" /> | <img src="docs/car_detected.jpg" width="380" alt="Detected plate MYPL8S" /> |

### 2. Automated E-Challan Notices (`violation_detector.py` + `challan_service.py`)

Each triggered violation saves an evidence frame, embeds the cropped plate, looks up vehicle ownership in SQLite, and generates a printable slip:

| Registered Vehicle (`MYPL8S` · Major Overspeeding) | Highway Traffic (`MH20DV2363` · Major Overspeeding) |
| :---: | :---: |
| <img src="docs/challan_mypl8s_slip.png" width="430" alt="E-Challan Slip MYPL8S" /> | <img src="docs/challan_mh20dv2363_slip.png" width="430" alt="E-Challan Slip MH20DV2363" /> |

| UK Plate (`LB66HXX` · Major Overspeeding) | Night / Snow Scene (`CALI4YA` · Red Light Violation) |
| :---: | :---: |
| <img src="docs/challan_lb66hxx_slip.png" width="430" alt="E-Challan Slip LB66HXX" /> | <img src="docs/challan_cali4ya_slip.png" width="430" alt="E-Challan Slip CALI4YA" /> |

---

## How It Works

```mermaid
flowchart LR
    A["Input (Image / Folder / Video / Webcam)"] --> B["YOLOv8 Vehicle & Plate Detection"]
    B --> C["Upscale + CLAHE + EasyOCR"]
    C --> D["Rule Engine (rules.json)"]
    D -->|No Violation| E["Save Annotated Media / JSON Report"]
    D -->|Violation Triggered| F["SQLite Owner Lookup & Cooldown Check"]
    F --> G["Generate Evidence Photo + E-Challan Slip PNG"]
    G --> H["Optional SMTP Email Alert"]
```

---

## Traffic Rules & Fine Schedule (`rules.json`)

Default configuration: **Speed Limit = `60 km/h`**, **Tolerance = `+5 km/h`**, **Cooldown = `60s`**, **Due Window = `7 days`**.

| Violation Code | Title | Rule / Condition | Fine (`PKR`) |
| :--- | :--- | :--- | :---: |
| `OVERSPEED_MINOR` | Minor Overspeeding | Exceeding speed limit by 6–20 km/h | 1,500 |
| `OVERSPEED_MAJOR` | Major Overspeeding | Exceeding speed limit by > 20 km/h | 3,000 |
| `RED_LIGHT` | Red Light Violation | Crossing stop line during red signal | 2,000 |
| `WRONG_WAY` | Wrong-Way Driving | Moving against permitted lane direction | 2,500 |
| `NO_HELMET` | No Safety Helmet | Motorcycle rider without helmet | 1,000 |
| `NO_PARKING` | No-Parking Violation | Dwelling in no-parking zone ≥ 10s | 1,000 |

---

## Sample Issued E-Challans (Verified Test Run)

Tested across `car.jpg` and 9 downloaded vehicle images in `test_images/`:

| Challan ID | Plate | Violation | Owner | Fine | Status |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `CH-20261205-F37B38` | `MYPL8S` | `OVERSPEED_MAJOR` (82 km/h) | Kamran Sial *(Volkswagen Tiguan)* | PKR 3,000 | `UNPAID` |
| `CH-20261205-E467B1` | `LB66HXX` | `OVERSPEED_MAJOR` (94 km/h) | Unregistered Owner | PKR 3,000 | `UNPAID` |
| `CH-20261205-F33FBB` | `MH20DV2363` | `OVERSPEED_MAJOR` (105 km/h) | Unregistered Owner | PKR 3,000 | `UNPAID` |
| `CH-20261205-3D2463` | `TM57AMR` | `RED_LIGHT` | Unregistered Owner | PKR 2,000 | `UNPAID` |
| `CH-20261205-1B1B4D` | `CALI4YA` | `RED_LIGHT` | Unregistered Owner | PKR 2,000 | `UNPAID` |
| `CH-20261205-35A9AA` | `61469172` | `WRONG_WAY` | Unregistered Owner | PKR 2,500 | `UNPAID` |
| `CH-20261205-751731` | `JULCIZCOOL4U` | `OVERSPEED_MINOR` (76 km/h) | Unregistered Owner | PKR 1,500 | `UNPAID` |
| `CH-20261205-EE2745` | `35981` | `OVERSPEED_MINOR` (72 km/h) | Unregistered Owner | PKR 1,500 | `UNPAID` |
| `CH-20261205-409CB5` | `61E16159` | `NO_PARKING` | Unregistered Owner | PKR 1,000 | `UNPAID` |

---

## Project Structure

```text
number-plate-detection/
├── number_plate_detection.py   # YOLOv8 plate detector + EasyOCR reader CLI
├── violation_detector.py       # Traffic rule enforcement & video tracking CLI
├── challan_service.py          # SQLite registry, slip PNG generator & SMTP alerts
├── rules.json                  # Configurable speed limits, cooldowns & fines
├── car.jpg                     # Default sample image
├── test_images/                # Downloaded multi-scene test images
├── docs/                       # Showcase screenshots & sample E-Challan slips
├── outputs/                    # Generated crops, JSON reports, slips & echallan.db
├── requirements.txt            # Python dependencies
└── README.md
```

---

## Quick Start

### 1. Setup Environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run Number Plate Detection (ANPR)

```bash
# Single image (save plate crops & JSON report)
python number_plate_detection.py --source car.jpg --save-crops --json --no-show

# Batch process a folder of images
python number_plate_detection.py --source test_images --output outputs/test_run --save-crops --json --no-show

# Video file or live webcam
python number_plate_detection.py --source traffic.mp4 --conf 0.45
python number_plate_detection.py --source 0
```

### 3. Issue E-Challans & Manage Vehicle Registry

```bash
# Overspeed check on an image or folder (e.g., 82 km/h in a 60 km/h zone)
python violation_detector.py --source car.jpg --speed 82 --no-show

# Trigger a specific violation rule
python violation_detector.py --source car.jpg --violation RED_LIGHT --no-show

# Video enforcement (speed + wrong-way + red-light)
python violation_detector.py --source traffic.mp4 --distance-meters 12 --allowed-direction down --red-light

# List issued challans or register a vehicle owner in SQLite
python challan_service.py --list
python challan_service.py --register --plate "LB66HXX" --owner "Jane Doe" --email "jane@example.com" --phone "+92-300-1112233" --model "Tesla Model X"
```

### Optional: Live Email Alerts (SMTP)

Set these environment variables and pass `--send-email` (otherwise email dispatch runs safely in simulated mode):

```powershell
$env:SMTP_HOST = "smtp.gmail.com"
$env:SMTP_PORT = "587"
$env:SMTP_USER = "your-email@gmail.com"
$env:SMTP_PASSWORD = "your-app-password"
python violation_detector.py --source car.jpg --speed 85 --send-email --no-show
```

---

## Tech Stack

- **Detection & Tracking:** [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (`Koushim/yolov8-license-plate-detection` + `yolov8n.pt`)
- **OCR:** [EasyOCR](https://github.com/JaidedAI/EasyOCR) with upscaling + bilateral denoising + CLAHE
- **Image & Slip Rendering:** [OpenCV](https://opencv.org/) & NumPy
- **Storage & Alerts:** SQLite (`sqlite3`) & SMTP (`smtplib`)
