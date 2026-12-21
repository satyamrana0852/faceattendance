# 🎯 FaceAttend: Advanced Face Recognition Attendance System

A powerful, full-stack Face Recognition Attendance System built with Python, Flask, OpenCV, and scikit-learn. This project captures face samples, trains multiple machine learning classifiers in real-time, and uses deep learning face detection (OpenCV YuNet) to mark student attendance accurately.

## ✨ Key Advantages & Features
- **Local Data Handling:** Face processing and storage run on the local Flask server. The web API has no authentication, so keep the server bound to localhost and do not expose it to a network. The browser UI loads Google Fonts and Plotly from third-party CDNs; those providers may receive routine browser request metadata.
- **Hybrid Voting Mechanism:** Avoids the brittleness of single-model systems by simultaneously processing faces through 5 different machine learning classifiers (LBPH, KNN, SVC, Random Forest, Logistic Regression) and voting on the most confident result.
- **Edge-Optimized Deep Learning:** Uses OpenCV's YuNet ONNX model, allowing the system to perform state-of-the-art CNN face detection at incredibly high framerates using only a standard CPU—no expensive GPUs required.
- **Real-Time 3D Analytics:** Features an interactive 3D Scatter Chart (via Plotly.js) that visually renders the confidence scores of the underlying ML models live during recognition.
- **Comprehensive Data Management:** Includes a fully-fledged sample manager gallery to easily bulk-delete miscaptured training images or manage student profiles without ever touching the raw filesystem.

## 🛠️ Technology Stack
- **Backend**: Python 3.13+, Flask (Web API), SQLite3 (Database).
- **Computer Vision**: OpenCV (Haar Cascades & YuNet ONNX Deep Learning Detector).
- **Machine Learning**: `scikit-learn` (KNN, SVC, Random Forest, Logistic Regression) & OpenCV LBPH (Local Binary Patterns Histograms).
- **Frontend**: Vanilla HTML5, CSS3, JavaScript, Plotly.js (for 3D Chart visualization).

---

## 📚 Literature Survey

The development of automated face recognition attendance systems bridges several domains of computer vision and machine learning. This project leverages methodologies that have evolved significantly over the past decades:

### 1. Face Detection Algorithms
Historically, face detection relied heavily on the **Viola-Jones algorithm (2001)**, which utilizes **Haar Cascades** to identify facial features through edge and line detection. While computationally inexpensive and still included as a fallback in this system, Haar Cascades struggle with varying lighting conditions and non-frontal faces. 
Modern approaches have shifted toward Convolutional Neural Networks (CNNs). Algorithms like **YOLO (You Only Look Once)** revolutionized real-time object detection by framing it as a single regression problem. This system integrates **OpenCV's YuNet (2023)**, an extremely lightweight and fast CNN-based face detector optimized for edge devices, which vastly outperforms traditional methods in precision and recall under complex environments.

### 2. Feature Extraction and Texture Analysis
Before deep learning embeddings became ubiquitous, texture-based methods were the industry standard. **Local Binary Patterns Histograms (LBPH)** is a highly regarded algorithm that robustly handles illumination variations by thresholding the neighborhood of each pixel and treating the result as a binary number. This project retains LBPH as a dedicated classifier due to its proven efficacy in local, constrained datasets without requiring GPU acceleration.

### 3. Machine Learning Classification
To identify an individual from extracted facial features (flattened pixel matrices or texture histograms), supervised machine learning algorithms are employed:
- **K-Nearest Neighbors (KNN)**: A non-parametric method used for classification based on the closest training examples in the feature space.
- **Support Vector Machines (SVC/SVM)**: Highly effective in high-dimensional spaces, SVMs construct hyperplanes to separate different identities.
- **Random Forests (RF)**: An ensemble learning method that constructs multiple decision trees, mitigating the overfitting often seen in isolated classifiers.
- **Logistic Regression**: A statistical model used for multi-class probability estimations.
By utilizing the `scikit-learn` library, this system can dynamically train these classifiers on captured face matrices in real-time.

### 4. Hybrid and Ensemble Approaches
Recent literature suggests that relying on a single classifier often yields brittle predictions. Ensemble methods—combining the strengths of multiple models—are increasingly favored. This project implements a **Hybrid Voting Mechanism**, which aggregates the confidence scores of all underlying models (KNN, SVC, RF, Logistic Regression, and LBPH) to output a highly stable and confident recognition result, minimizing false positives in critical applications like attendance tracking.

---

## 🏗️ How It Works (Architecture Overview)

### System Flowchart

```mermaid
graph TD
    A([User Webcam]) --> B[Frontend Web Interface]
    
    subgraph Backend APIs
        B -->|Capture Sample| C[POST /api/register]
        B -->|Scan Face| D[POST /api/recognize]
    end
    
    subgraph Computer Vision Core
        C --> E[Face Detection <br/> YuNet / Haar Cascade]
        D --> E
        E --> F[Feature Extraction <br/> Grayscale & Matrix Flattening]
    end
    
    subgraph Registration Storage
        F -- Registration --> G[(SQLite Database <br/> /data/attendance.db)]
        F -- Registration --> H[Local File System <br/> /samples/]
    end
    
    subgraph Machine Learning Pipeline
        F -- Recognition --> I{Hybrid Classifiers}
        I --> J[Scikit-Learn Models <br/> KNN, SVC, RF, Logistic]
        I --> K[OpenCV LBPH]
        J --> L[Confidence Score Aggregation]
        K --> L
    end
    
    L -- Identity Verified --> M[Mark Attendance]
    M --> G
    L -- Return JSON Scores --> B
```

### 1. The Backend (`app.py` & `face_attendance.py`)
The backend is split into two primary layers:
- **`app.py`**: The Flask web server. It handles HTTP routing, renders the HTML templates, and exposes RESTful JSON APIs (`/api/register`, `/api/recognize`, `/api/samples`, etc.) for the frontend to interact with.
- **`face_attendance.py`**: The core logic engine. It handles all computer vision processing, machine learning model training, and SQLite database interactions.

**Database Schema (`data/attendance.db`)**
- `people`: Stores the registered users, their `name`, `reg_no`, `session`, unique `identity_key`, and the `face_folder` where their image samples are stored.
- `attendance`: A relational table linking the `person_id` to a `timestamp` of when they were recognized.

### 2. The Frontend (`templates/`)
The user interface is built with responsive, modern CSS (glassmorphism, CSS grids, animations) and vanilla JavaScript.
- **`menu.html`**: The main navigation dashboard.
- **`register.html`**: Uses the browser's `navigator.mediaDevices.getUserMedia` to access the webcam. It features a visual face-positioning guide and captures base64-encoded JPEGs, sending them to the backend API to register a user.
- **`recognize.html`**: Continuously captures webcam frames and sends them to the backend. It features an interactive **3D Plotly Scatter Chart** that graphs the real-time confidence scores of all four machine learning models.
- **`samples.html`**: A comprehensive sample manager gallery. Allows users to view, manage, and bulk-delete individual training images or entire registered student profiles.

---

## 🧠 The Machine Learning Pipeline

### Step 1: Face Detection
Before a face can be recognized, it must be located within the image frame. The system supports two detection modes:
1. **YOLO / YuNet (Deep Learning)**: The system automatically downloads OpenCV's state-of-the-art **YuNet ONNX** model. This is an extremely fast and accurate CNN-based face detector that performs significantly better than older YOLOv3 or Haar Cascades.
2. **Haar Cascade**: A lightweight, traditional computer vision fallback method included natively in OpenCV.

### Step 2: Feature Extraction
Once the bounding box of the face is found, the image is cropped, converted to grayscale, and resized to a standard `100x100` pixel matrix. The image is then flattened into a 1D array to serve as numerical feature inputs for the machine learning classifiers.

### Step 3: Classification / Recognition
The system trains multiple models dynamically whenever a recognition request is made (if the cache is invalidated by new samples).
It uses a **Hybrid Voting Mechanism**:
- **Scikit-learn Classifiers**: `KNeighborsClassifier` (KNN), `SVC` (Support Vector Classifier), `RandomForestClassifier`, and `LogisticRegression` all analyze the face simultaneously.
- **LBPH (Local Binary Patterns Histograms)**: A traditional texture-based OpenCV face recognizer.
- **Hybrid Mode**: The system averages the distance/confidence scores across all available models to make a robust, final prediction. If the score does not meet the specified confidence `Tolerance`, the face is flagged as "Unknown".

---

## 📊 3D Model Confidence Chart
On the **Recognize** page, Plotly.js renders an interactive 3D scatter plot. 
- When a face is scanned, the backend API evaluates the face against all 4 Scikit-learn models.
- The frontend plots these 4 models as floating spheres in a 3D coordinate space, where the Z-axis represents the **Percentage Confidence** (0-100%).
- This allows you to visually debug and understand which models are performing best in your current lighting conditions.

---

## 🚀 Setup & Installation

1. **Install Python 3.13+**
2. **Clone the repository** and open a terminal in the project folder.
3. **Create and activate the virtual environment**:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: The `data/` and `samples/` directories will be created automatically upon first run).*

---

## 🖥️ Running the Application

### 1. Web Application (Recommended)
The Flask web UI is available only on the computer running the server:
```bash
python app.py
```
Open `http://127.0.0.1:5000` in your browser. The API has no authentication and can read or modify biometric samples and attendance records; do not change the server binding to expose it on a LAN or the public internet.

### 2. Command-Line Interface (CLI)
You can also run the system entirely from the terminal using `face_attendance.py`.

**Register a person:**
```bash
python face_attendance.py register --name "Alice" --samples 20 --detection-mode yolo
```

**Recognize attendance live via webcam popup:**
```bash
python face_attendance.py recognize --tolerance 50.0 --recognition-mode hybrid --detection-mode yolo
```

**View attendance records:**
```bash
python face_attendance.py view --start-date 2026-05-01 --end-date 2026-05-31 --name "Alice"
```

**Export attendance to CSV:**
```bash
python face_attendance.py export --output attendance.csv
```

---

## 🚧 Limitations & Future Work

While the system is robust for local and medium-scale environments, there are several areas identified for future enhancement:

### Current Limitations
1. **Spoofing Vulnerability (2D Processing):** The current computer vision pipeline relies strictly on 2D image analysis. It is potentially susceptible to presentation attacks (spoofing), where a bad actor presents a high-resolution printed photograph or a digital screen to the camera.
2. **Pose and Lighting Sensitivity:** Although the Hybrid Voting Mechanism and YuNet detection mitigate many issues, the core feature extraction (flattening a 100x100 grayscale matrix) is not entirely invariant to extreme head poses (e.g., profiles) or drastic, asymmetric lighting changes.
3. **Training at scale:** Training classifiers from a large sample set can add latency, particularly when the model cache is rebuilt.

### Proposed Future Work
1. **Liveness Detection:** Integrating blink detection, head-pose estimation (via dlib), or utilizing depth sensors to verify that the face presented is a live, 3D human being to completely eliminate spoofing attacks.
2. **Deep Learning Embeddings (FaceNet / ArcFace):** Upgrading the feature extraction step from raw pixel arrays to deep convolutional embeddings. Models like FaceNet or ArcFace encode faces into a 128D/512D hyperspace, making the recognition virtually immune to lighting and pose variations.
3. **Vector Database Migration:** Transitioning from SQLite to a vector database (such as Milvus or pgvector) could support similarity searches on face embeddings for larger-scale deployments.
