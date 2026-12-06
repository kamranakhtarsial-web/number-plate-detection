# Automatic Number Plate Recognition (ANPR) & E-Challan System

An end-to-end **ANPR and Automated Traffic E-Challan System** built with **YOLOv8**, **EasyOCR**, **OpenCV**, **SQLite**, **Streamlit**, and **Hugging Face Hub**.

It detects vehicle license plates in images, folders, videos, and live webcams, evaluates configurable driving rules (`rules.json`), looks up registered owners in SQLite, generates printable **E-Challan PNG slips** with evidence photos, optionally sends SMTP email alerts, and provides an interactive **Streamlit Command Center UI**.

---

## Visual Showcase

### 1. Streamlit Command Center UI (`app.py`)

Run `streamlit run app.py` to open the interactive web dashboard at `http://localhost:8501`:

| Plate Scanner (`car.jpg` · `MYPL8S` at 94.6% OCR) | E-Challan Ledger & KPI Analytics |
| :---: | :---: |
| <img src="docs/streamlit_plate_scanner.png" width="440" alt="Streamlit Plate Scanner UI" /> | <img src="docs/streamlit_challan_ledger.png" width="440" alt="Streamlit E-Challan Ledger UI" /> |

### 2. License Plate Detection (`number_plate_detection.py`)

| Sample Input (`car.jpg`) | Annotated Output (`MYPL8S` · 95% confidence) |
| :---: | :---: |
| <img src="car.jpg" width="380" alt="Original sample car" /> | <img src="docs/car_detected.jpg" width="380" alt="Detected plate MYPL8S" /> |

### 3. Automated E-Challan Notices (`violation_detector.py` + `challan_service.py`)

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
├── app.py                      # Streamlit Command Center Web UI/UX
├── .streamlit/config.toml        # Dark slate theme & upload settings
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

## Quick Start & Complete Command Guide

### 1. Clone & Setup Environment

```bash
git clone https://github.com/kamranakhtarsial-web/number-plate-detection.git
cd number-plate-detection
```

**Windows (PowerShell):**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS (Bash):**

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch the Streamlit Web UI (Recommended)

```bash
streamlit run app.py
```

Open **`http://localhost:8501`** in your browser. To specify a custom port:

```bash
streamlit run app.py --server.port 8501
```

The interactive **ANPR & E-Challan Command Center** provides four dedicated workspaces:

- **Plate Scanner (ANPR):** Scan sample gallery images, uploaded photos, webcam snapshots, or batch folders with side-by-side raw vs. CLAHE OCR crops, confidence bars, SQLite owner matching, and JSON/PNG exports.
- **Violation & E-Challan Studio:** Simulate speed radar or trigger traffic violations on images and uploaded videos with live tracking previews, slip generation, and one-click PNG/MP4 downloads.
- **E-Challan Ledger:** Monitor KPI metrics (total, unpaid, paid, outstanding fines), search/filter challans, inspect generated slips and evidence photos, export CSV, and toggle `UNPAID` / `PAID` / `DISPUTED` / `CANCELLED` statuses.
- **Registry & Rules:** Add, search, update, or remove registered vehicle owners in SQLite and edit traffic thresholds & fine amounts directly in `rules.json`.

### 3. Run Number Plate Detection (CLI)

```bash
# Single image (save plate crops & JSON report)
python number_plate_detection.py --source car.jpg --save-crops --json --no-show

# Batch process all images in a folder
python number_plate_detection.py --source test_images --output outputs/test_run --save-crops --json --no-show

# Video file or live webcam feed
python number_plate_detection.py --source traffic.mp4 --conf 0.45
python number_plate_detection.py --source 0

# Custom detection/OCR thresholds & compute device
python number_plate_detection.py --source car.jpg --conf 0.40 --ocr-conf 0.20 --device cpu --no-show
```

### 4. Run Violation Enforcement & E-Challan Pipeline (CLI)

```bash
# Overspeed check on an image (e.g., 82 km/h in a 60 km/h zone)
python violation_detector.py --source car.jpg --speed 82 --no-show

# Trigger a specific violation rule (RED_LIGHT, WRONG_WAY, NO_HELMET, NO_PARKING)
python violation_detector.py --source car.jpg --violation RED_LIGHT --no-show

# Batch violation check on a folder of images
python violation_detector.py --source test_images --speed 90 --no-show

# Video enforcement (speed lines + wrong-way + red-light detection)
python violation_detector.py --source traffic.mp4 --line-a 0.45 --line-b 0.72 --distance-meters 12 --allowed-direction down --red-light
```

### 5. Manage Vehicle Registry & E-Challan Ledger (CLI)

```bash
# List recent issued E-Challans from SQLite
python challan_service.py --list

# Filter E-Challans by license plate
python challan_service.py --list --plate "MYPL8S"

# Register or update a vehicle owner in SQLite
python challan_service.py --register --plate "LB66HXX" --owner "Jane Doe" --email "jane@example.com" --phone "+92-300-1112233" --model "Tesla Model X"
```

### 6. Optional: Live Email Alerts (SMTP)

Set these environment variables before launching Streamlit or running `violation_detector.py --send-email` (otherwise email dispatch runs safely in simulated mode):

**Windows (PowerShell):**

```powershell
$env:SMTP_HOST = "smtp.gmail.com"
$env:SMTP_PORT = "587"
$env:SMTP_USER = "your-email@gmail.com"
$env:SMTP_PASSWORD = "your-app-password"
python violation_detector.py --source car.jpg --speed 85 --send-email --no-show
```

**Linux / macOS (Bash):**

```bash
export SMTP_HOST="smtp.gmail.com"
export SMTP_PORT="587"
export SMTP_USER="your-email@gmail.com"
export SMTP_PASSWORD="your-app-password"
python violation_detector.py --source car.jpg --speed 85 --send-email --no-show
```

---

## Tech Stack

- **Web UI & Dashboard:** [Streamlit](https://streamlit.io/) & [Pandas](https://pandas.pydata.org/)
- **Detection & Tracking:** [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (`Koushim/yolov8-license-plate-detection` + `yolov8n.pt`)
- **OCR:** [EasyOCR](https://github.com/JaidedAI/EasyOCR) with upscaling + bilateral denoising + CLAHE
- **Image & Slip Rendering:** [OpenCV](https://opencv.org/) & NumPy
- **Storage & Alerts:** SQLite (`sqlite3`) & SMTP (`smtplib`)
