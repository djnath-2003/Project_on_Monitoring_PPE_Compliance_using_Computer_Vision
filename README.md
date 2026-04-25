# 🦺 PPE Compliance Monitoring System

> **Monitoring Personal Protective Equipment (PPE) Compliance using Computer Vision**

A real-time, AI-powered safety monitoring platform that detects PPE compliance violations on worksites using YOLOv8 object detection, integrated with face recognition and automated attendance tracking — all served through a modern Streamlit web interface.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Running the Application](#-running-the-application)
- [Application Modules](#-application-modules)
- [Detection Classes](#-detection-classes)
- [Face Recognition & Attendance](#-face-recognition--attendance)
- [Database Schema](#-database-schema)
- [Testing](#-testing)
- [Configuration](#-configuration)
- [Screenshots & UI Overview](#-ui-overview)
- [Known Limitations](#-known-limitations)
- [Contributing](#-contributing)

---

## 🔍 Overview

This system provides automated, real-time monitoring of Personal Protective Equipment (PPE) compliance in industrial and construction environments. It combines:

- **YOLOv8-based object detection** to identify PPE items and violations in images, videos, and live webcam feeds
- **LBPH Face Recognition** to identify workers and link compliance data to individuals
- **Automated Attendance Tracking** backed by an SQLite database
- **Streamlit Web UI** for an intuitive, zero-friction operator experience

The goal is to reduce workplace accidents by flagging non-compliant workers in real time, logging violations, and providing exportable compliance reports.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🎥 **Live Webcam Detection** | Real-time PPE monitoring via browser-based webcam stream |
| 📹 **Video Processing** | Batch process video files with cancellation support |
| 📷 **Instant Image Analysis** | Upload images for immediate compliance analysis |
| 👤 **Face Recognition** | LBPH-based face recognition to identify individual workers |
| 📋 **Attendance Management** | Automated check-in/check-out with confidence scoring |
| 📊 **Compliance Dashboard** | Live statistics: compliance rate, violation count, people detected |
| 📁 **Export Reports** | Export attendance and detection data as CSV, Excel, or JSON |
| 🎨 **Theming** | Switchable light/dark UI themes |
| ⚡ **Ultra-Fast Mode** | Optimized inference pipeline with progress feedback and cancellation |
| 📜 **Results History** | Session-level detection history with up to 10 stored results |

---

## 🏗 System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Streamlit Web UI                         │
│   (app_ultra_fast.py — 7 Tabs, Sidebar Controls)           │
└────────────────────┬────────────────────────────────────────┘
                     │
        ┌────────────┼────────────────┐
        ▼            ▼                ▼
┌──────────────┐ ┌────────────┐ ┌──────────────────┐
│ PPE Detection│ │    Face    │ │   Attendance     │
│   Engine     │ │Recognition │ │    Manager       │
│ (YOLOv8)     │ │  Engine    │ │  (SQLite DB)     │
│              │ │  (LBPH)    │ │                  │
└──────┬───────┘ └─────┬──────┘ └────────┬─────────┘
       │               │                  │
       ▼               ▼                  ▼
  best.pt         face_model.pkl     attendance.db
  (84 MB)         face_dataset/      (SQLite)
  (YOLOv8 wts)    face_encodings/
```

**Data Flow:**
1. Input (webcam/video/image) → `PPEDetectionEngine` → bounding boxes + compliance flags
2. Detected person regions → `FaceRecognitionEngine` → identified worker name
3. Identified worker + compliance status → `AttendanceManager` → logged to SQLite
4. Results → `ResultsViewer` → rendered charts, metrics, and export options

---

## 🛠 Tech Stack

| Layer | Technology |
|---|---|
| **Object Detection** | [YOLOv8](https://github.com/ultralytics/ultralytics) (`ultralytics >= 8.0.0`) + custom `best.pt` weights |
| **Face Recognition** | OpenCV LBPH (`cv2.face.LBPHFaceRecognizer`) + Haar Cascade |
| **Web Framework** | [Streamlit](https://streamlit.io/) `>= 1.28.0` |
| **Webcam Streaming** | `streamlit-webrtc >= 0.47.0` + `av >= 10.0.0` |
| **Deep Learning** | PyTorch `>= 2.0.0` + TorchVision `>= 0.15.0` |
| **Image Processing** | OpenCV `>= 4.12.0`, Pillow `>= 9.5.0`, NumPy `>= 1.24.0` |
| **Data & Reports** | Pandas `>= 2.0.0`, Plotly `>= 5.15.0` |
| **Database** | SQLite3 (built-in Python) |
| **Language** | Python 3.13 |

---

## 📁 Project Structure

```
PPE Detection Project/
│
├── app_ultra_fast.py            # 🚀 Main Streamlit application (entry point)
├── run_ultra_fast.py            # Launcher script with model/file checks
│
├── ppe_detection_engine.py      # YOLOv8 detection engine + compliance logic
├── face_recognition_engine.py   # LBPH face recognition + dataset management
├── attendance_manager.py        # SQLite-backed attendance tracking system
├── webcam_component.py          # Browser webcam streaming interface
├── results_viewer.py            # Plotly-based dashboard and results rendering
├── theme_manager.py             # UI theming (light/dark mode)
├── utils.py                     # Shared utilities (image/video validation, etc.)
│
├── Dataset.py                   # Face dataset collection script (webcam capture)
├── Training.py                  # Face model training script (LBPH)
├── Detection.py                 # Standalone face detection/recognition script
│
├── best.pt                      # 🤖 YOLOv8 trained weights (~84 MB)
├── face_model.pkl               # Serialised face recognition model
├── face_model.xml               # OpenCV-format face model
├── trained_face_model.xml       # Trained LBPH face recogniser weights
├── haarcascade_frontalface_default.xml  # Haar face detector cascade
│
├── face_dataset/                # Face image samples per person
├── face_encodings/              # Serialised face encoding files
├── captures/                    # Captured frames from live detection
│
├── attendance.db                # Production SQLite attendance database
├── test_attendance.db           # Test database
├── test_attendance_integration.db
├── test_attendance_recording.db
│
├── requirements.txt             # Python dependencies
│
└── Test Files/                  # Unit & integration test scripts
    ├── test_attendance_integration.py
    ├── test_attendance_updates.py
    ├── test_detection_accuracy.py
    ├── test_duration_fix.py
    ├── test_face_recognition_fix.py
    ├── test_face_recognition_integration.py
    ├── test_fixes.py
    ├── test_instant_analysis.py
    ├── test_popup.py
    └── test_use_container_width_fix.py
```

---

## ⚙️ Installation

### Prerequisites

- Python **3.10+** (project uses Python 3.13)
- pip
- A working **webcam** (optional, for live detection)
- **GPU recommended** for real-time video inference (CUDA-compatible)

### Steps

```bash
# 1. Clone or extract the project
cd "PPE Detecrtion project"

# 2. Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Verify the model file is present
ls best.pt   # Should show ~84 MB file
```

> ⚠️ **Note:** PyTorch installation may vary by platform and CUDA version. If the above fails for `torch`, visit [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/) to get the right install command for your system.

---

## 🚀 Running the Application

### Recommended: Use the launcher script

```bash
python run_ultra_fast.py
```

This performs pre-flight checks (model file, app file) and then starts the Streamlit server.

### Direct Streamlit launch

```bash
streamlit run app_ultra_fast.py --server.port=8501
```

Then open your browser at: **http://localhost:8501**

---

## 🗂 Application Modules

The UI is organised into **7 tabs**:

| Tab | Icon | Description |
|---|---|---|
| **Live Detection** | 📹 | Real-time PPE monitoring via webcam stream |
| **Ultra-Fast Video** | 🎥 | Upload and process video files with cancellation support |
| **Instant Analysis** | 📷 | Upload images for immediate single-frame detection |
| **Results History** | 📋 | Review the last 10 detection sessions |
| **Export Session Data** | 📊 | Download compliance reports (CSV / JSON / TXT) |
| **Face Recognition** | 👤 | Register, train, and manage worker face profiles |
| **Live Attendance** | 📊 | Real-time attendance dashboard with date filtering |

### Sidebar Controls

- **Confidence Threshold** — Detection sensitivity (0.1 – 1.0)
- **IoU Threshold** — Non-maximum suppression overlap threshold
- **Max Frames** — Cap for video processing speed
- **Advanced Settings** — Frame skip, batch size, display options
- **Face Recognition Toggle** — Enable/disable facial identification
- **Theme Toggle** — Light / Dark mode
- **Model Status Indicator** — Live green/red status badge

---

## 🏷 Detection Classes

The YOLOv8 model (`best.pt`) is trained to detect **10 classes**:

| Class ID | Label | Compliance |
|---|---|---|
| 0 | `Hardhat` | ✅ Compliant |
| 1 | `Mask` | ✅ Compliant |
| 2 | `NO-Hardhat` | ❌ Violation |
| 3 | `NO-Mask` | ❌ Violation |
| 4 | `NO-Safety Vest` | ❌ Violation |
| 5 | `Person` | ℹ️ Neutral |
| 6 | `Safety Cone` | ℹ️ Neutral |
| 7 | `Safety Vest` | ✅ Compliant |
| 8 | `machinery` | ℹ️ Neutral |
| 9 | `vehicle` | ℹ️ Neutral |

**Compliance Rate** is calculated as:
```
Compliance Rate (%) = (Compliant People / Total People Detected) × 100
```

---

## 👤 Face Recognition & Attendance

### Registering a New Worker

The system supports two registration flows:

**Option A — Using the Streamlit UI (Recommended)**
1. Navigate to the **Face Recognition** tab
2. Enter the worker's name and employee ID
3. Click **Capture Face Samples** — the webcam will collect 100 sample frames
4. Click **Train Model** to update the recognition model

**Option B — Using standalone scripts**
```bash
# Step 1: Collect face samples for a person
python Dataset.py         # Captures 100 grayscale face images to /dataset

# Step 2: Train the LBPH model on the collected samples
python Training.py        # Saves trained model

# Step 3: Test recognition
python Detection.py       # Live webcam recognition test
```

### Recognition Parameters

| Parameter | Default | Description |
|---|---|---|
| `confidence_threshold` | 82 | Minimum confidence (0–100) to accept a recognition |
| `num_samples` | 100 | Number of frames captured per person during registration |
| `face_size` | 200×200 | Normalised face crop resolution |

---

## 🗄 Database Schema

The system uses **SQLite** (`attendance.db`) with two main tables:

### `employees`
| Column | Type | Description |
|---|---|---|
| `id` | INTEGER PK | Auto-increment ID |
| `employee_id` | TEXT UNIQUE | Unique identifier (e.g., EMP001) |
| `name` | TEXT | Full name |
| `department` | TEXT | Department (optional) |
| `face_trained` | BOOLEAN | Whether face model has been trained |
| `created_date` | TIMESTAMP | Registration timestamp |

### `attendance_records`
| Column | Type | Description |
|---|---|---|
| `id` | INTEGER PK | Auto-increment ID |
| `employee_id` | TEXT FK | References `employees.employee_id` |
| `date` | DATE | Attendance date |
| `time_in` | TIMESTAMP | Check-in time |
| `time_out` | TIMESTAMP | Check-out time |
| `status` | TEXT | Present / Absent / Late |
| `camera_location` | TEXT | Camera identifier (default: "Main Camera") |
| `confidence_score` | REAL | Face recognition confidence at check-in |
| `notes` | TEXT | Optional notes |

### Export Formats
Attendance data can be exported via the UI or programmatically:
```python
manager.export_attendance_to_csv(start_date, end_date)    # → CSV string
manager.export_attendance_to_excel(start_date, end_date)  # → bytes (xlsx)
```

---

## 🧪 Testing

Test scripts are located in the **`Test Files/`** directory:

```bash
# Run individual tests
python "Test Files/test_detection_accuracy.py"
python "Test Files/test_attendance_integration.py"
python "Test Files/test_face_recognition_integration.py"
python "Test Files/test_instant_analysis.py"
```

| Test File | What It Covers |
|---|---|
| `test_detection_accuracy.py` | YOLOv8 detection output validation |
| `test_attendance_integration.py` | Full attendance workflow (register → detect → record) |
| `test_face_recognition_integration.py` | Face recognition pipeline end-to-end |
| `test_instant_analysis.py` | Image upload → detection → result flow |
| `test_attendance_updates.py` | DB update operations |
| `test_duration_fix.py` | Session duration calculation correctness |
| `test_popup.py` | Streamlit popup/dialog UI tests |
| `test_fixes.py` | Regression tests for known bug fixes |

---

## ⚙️ Configuration

Key constants that can be tuned in the source files:

**`ppe_detection_engine.py`**
```python
DEFAULT_CONFIDENCE_THRESHOLD = 0.5    # Detection confidence cutoff
DEFAULT_IOU_THRESHOLD        = 0.45   # NMS IoU cutoff
DEFAULT_DETECTION_PERSISTENCE = 3     # Frames to persist a detection box
```

**`face_recognition_engine.py`**
```python
confidence_threshold = 82    # Face match confidence (0–100)
num_samples          = 100   # Frames captured per registration
```

**`app_ultra_fast.py`**
```python
RESULTS_HISTORY_LIMIT = 10   # Max results kept in session history
MODEL_FILE_PATH       = "best.pt"
```

---

## 🖼 Screenshots & UI Overview

---
### 🏠 Homepage
![Homepage](screenshots/Homepage.png)

---
### 📹 Attendance Dashboard
![Attendance Dashboard](screenshots/Attendance_Dashboard.png)

---
### 🎥 Face Recognition and Registration
![Face Recognition and Registration](screenshots/Face_Rec_and_Reg.png)

---
### 📷 Model Training
![Model Training](screenshots/Model_Training.png)

---
### 👤 Violation Analysis
![Violation Analysis](screenshots/Violation_Analysis.png)

---
### 📊 Compliace Rate Analysis
![Compliace Rate Analysis](screenshots/Compliance_Rate_Analysis.png)

---
The interface is split between a **sidebar** for controls and a **tabbed main panel**:

```
┌──────────────────────────────────────────────────────────────┐
│  🦺 PPE Monitor Pro                               🌙 Theme  │
├────────────┬─────────────────────────────────────────────────┤
│  Sidebar   │  📹 Live │ 🎥 Video │ 📷 Image │ 📋 History... │
│            ├─────────────────────────────────────────────────┤
│ Confidence │                                                  │
│  Threshold │        [ Detection output area ]                │
│            │                                                  │
│ IoU Thresh │   Compliance Rate: 87%   Violations: 2          │
│            │   People Detected: 8     Compliant: 6           │
│ Face Recog │                                                  │
│  Toggle    │        [ Annotated Image/Video Frame ]          │
│            │                                                  │
│ 🟢 Model   │                                                  │
│   Ready    │                                                  │
└────────────┴─────────────────────────────────────────────────┘
```

---

## ⚠️ Known Limitations

- **Absolute paths in legacy scripts** — `Dataset.py`, `Training.py`, and `Detection.py` contain hardcoded Windows paths (`C:/Users/paula/...`). Update these to relative paths before use on a different machine.
- **Single-person face dataset** — The standalone scripts are set up for single-user recognition. The full multi-person pipeline is handled inside the Streamlit UI.
- **GPU strongly recommended** — Real-time video inference may be slow on CPU-only machines, especially at higher resolutions.
- **Webcam availability** — `streamlit-webrtc` requires browser permission for camera access; some browsers or corporate networks may block this.
- **LBPH limitations** — The face recogniser is sensitive to lighting changes and face angles. Collect samples under varied lighting for better accuracy.

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m "Add your feature"`
4. Push to the branch: `git push origin feature/your-feature`
5. Open a Pull Request

Please ensure new features are accompanied by tests in the `Test Files/` directory.

---

## 📄 License

This project is intended for academic and research use. Please review the license terms before deploying in production environments.

---

<div align="center">
  <strong>Built with ❤️ using YOLOv8 · OpenCV · Streamlit · PyTorch</strong>
</div>
