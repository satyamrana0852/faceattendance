import argparse
import hashlib
import logging
import os
import re
import sqlite3
import urllib.request
import zipfile
from datetime import date, datetime

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

KNOWN_FACES_DIR = "samples"
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)
MODELS_DIR = os.path.join(DATA_DIR, "models")
DB_PATH = os.path.join(DATA_DIR, "attendance.db")
DEFAULT_CSV = os.path.join(DATA_DIR, "attendance.csv")
LOG_PATH = os.path.join(DATA_DIR, "face_attendance.log")
YOLO_WEIGHTS_PATH = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
YOLO_INPUT_SIZE = (320, 320)
YOLO_CONFIDENCE = 0.6
YOLO_NMS_THRESHOLD = 0.3
FEATURE_SIZE = (100, 100)
RECOGNITION_MODES = ("lbph", "ml", "hybrid")
DETECTION_MODES = ("auto", "yolo", "haar")
ML_MODEL_OPTIONS = ("auto", "knn", "svc", "rf", "logistic")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_PATH, encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

_yolo_net = None
_trained_models_cache: dict[str, tuple] = {}
_all_classifiers_cache: tuple[dict, dict] | None = None


def invalidate_model_cache():
    global _trained_models_cache, _all_classifiers_cache
    _trained_models_cache = {}
    _all_classifiers_cache = None
    logger.info("Cleared trained model cache.")


def get_cached_models(ml_model: str = "auto"):
    ml_model = ml_model if ml_model in ML_MODEL_OPTIONS else "auto"
    cache_key = ml_model
    cached = _trained_models_cache.get(cache_key)
    if cached is not None:
        return cached

    models = train_models(ml_model=ml_model)
    _trained_models_cache[cache_key] = models
    return models


def load_face_training_data():
    face_samples = []
    face_labels = []
    label_map = {}
    current_label = 0

    if not os.path.isdir(KNOWN_FACES_DIR):
        return face_samples, face_labels, label_map

    for person_name in sorted(os.listdir(KNOWN_FACES_DIR)):
        person_dir = os.path.join(KNOWN_FACES_DIR, person_name)
        if not os.path.isdir(person_dir):
            continue

        if person_name not in label_map:
            label_map[person_name] = current_label
            current_label += 1

        for filename in sorted(os.listdir(person_dir)):
            filepath = os.path.join(person_dir, filename)
            image = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
            if image is not None and image.size > 0:
                face_samples.append(image)
                face_labels.append(label_map[person_name])

    return face_samples, face_labels, label_map


def get_cached_all_classifiers():
    global _all_classifiers_cache
    if _all_classifiers_cache is not None:
        return _all_classifiers_cache

    face_samples, face_labels, label_map = load_face_training_data()
    if not face_samples:
        return {}, {}

    inverse_label_map = {v: k for k, v in label_map.items()}
    _all_classifiers_cache = (train_all_classifiers(face_samples, face_labels), inverse_label_map)
    return _all_classifiers_cache


def ensure_directories():
    os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    download_yolo_face_model()
    ensure_database()
    logger.info("Directories and database ensured.")


def ensure_database():
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='people'"
        )
        if not cursor.fetchone():
            cursor.execute(
                """
                CREATE TABLE people (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    reg_no TEXT DEFAULT '',
                    session TEXT DEFAULT '',
                    identity_key TEXT NOT NULL UNIQUE,
                    face_folder TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL
                )
                """
            )
        else:
            existing = {row[1] for row in cursor.execute("PRAGMA table_info(people)")}
            if "reg_no" not in existing:
                cursor.execute("ALTER TABLE people ADD COLUMN reg_no TEXT DEFAULT ''")
            if "session" not in existing:
                cursor.execute("ALTER TABLE people ADD COLUMN session TEXT DEFAULT ''")
            if "identity_key" not in existing or "face_folder" not in existing:
                _migrate_people_add_identity(conn)

        # Check if attendance table exists
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='attendance'")
        attendance_exists = cursor.fetchone() is not None

        if attendance_exists:
            # Check schema of attendance table
            columns = {row[1] for row in cursor.execute("PRAGMA table_info(attendance)")}
            if "entry_time" not in columns:
                logger.info("Migrating attendance table to support entry and exit times...")
                cursor.execute("ALTER TABLE attendance RENAME TO attendance_old")
                cursor.execute(
                    """
                    CREATE TABLE attendance (
                        id INTEGER PRIMARY KEY,
                        person_id INTEGER NOT NULL,
                        date TEXT NOT NULL,
                        entry_time TEXT NOT NULL,
                        exit_time TEXT,
                        FOREIGN KEY(person_id) REFERENCES people(id),
                        UNIQUE(person_id, date)
                    )
                    """
                )
                cursor.execute(
                    """
                    INSERT OR IGNORE INTO attendance (person_id, date, entry_time, exit_time)
                    SELECT
                        person_id,
                        substr(timestamp, 1, 10) as date,
                        min(timestamp) as entry_time,
                        max(timestamp) as exit_time
                    FROM attendance_old
                    GROUP BY person_id, substr(timestamp, 1, 10)
                    """
                )
                cursor.execute("DROP TABLE attendance_old")
                logger.info("Attendance table migration complete.")
        else:
            cursor.execute(
                """
                CREATE TABLE attendance (
                    id INTEGER PRIMARY KEY,
                    person_id INTEGER NOT NULL,
                    date TEXT NOT NULL,
                    entry_time TEXT NOT NULL,
                    exit_time TEXT,
                    FOREIGN KEY(person_id) REFERENCES people(id),
                    UNIQUE(person_id, date)
                )
                """
            )
        conn.commit()


def download_yolo_face_model():
    if os.path.exists(YOLO_WEIGHTS_PATH):
        return True

    url = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
    try:
        if not os.path.exists(YOLO_WEIGHTS_PATH):
            logger.info("Downloading YuNet ONNX to %s", YOLO_WEIGHTS_PATH)
            urllib.request.urlretrieve(url, YOLO_WEIGHTS_PATH)
        return os.path.exists(YOLO_WEIGHTS_PATH)
    except Exception:
        logger.exception("Failed to download YOLO (YuNet) face model")
        return False


def is_yolo_model_available():
    return os.path.exists(YOLO_WEIGHTS_PATH)


def load_yolo_face_detector():
    global _yolo_net
    if _yolo_net is not None:
        return _yolo_net

    if not os.path.exists(YOLO_WEIGHTS_PATH):
        return None

    try:
        detector = cv2.FaceDetectorYN.create(YOLO_WEIGHTS_PATH, "", YOLO_INPUT_SIZE, score_threshold=YOLO_CONFIDENCE, nms_threshold=YOLO_NMS_THRESHOLD)
        _yolo_net = detector
        return _yolo_net
    except Exception as exc:
        logger.error("Failed to load YuNet ONNX: %s", exc)
        return None


def get_yolo_face_locations(image):
    net = load_yolo_face_detector()
    if net is None:
        if download_yolo_face_model():
            net = load_yolo_face_detector()
    if net is None:
        if not is_yolo_model_available():
            logger.warning("YOLO/YuNet model not available, falling back to Haar cascade.")
        else:
            logger.warning("YOLO/YuNet detector unavailable, falling back to Haar cascade.")
        return []

    height, width = image.shape[:2]
    net.setInputSize((width, height))
    
    # YuNet expects 3-channel BGR image
    if image.ndim == 2 or image.shape[2] == 1:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    try:
        status, faces = net.detect(image)
        if faces is None:
            return []
        
        boxes = []
        for face in faces:
            x, y, w, h = face[:4].astype(int)
            x = max(0, x)
            y = max(0, y)
            boxes.append([x, y, w, h])
        return boxes
    except Exception as exc:
        logger.exception("YuNet detection failed")
        return []


def extract_face_features(face_image):
    scaled = cv2.resize(face_image, FEATURE_SIZE)
    flattened = scaled.flatten().astype(np.float32) / 255.0
    return flattened


def train_ml_classifier(face_samples, face_labels, ml_model: str = "auto"):
    if not face_samples:
        return None

    features = [extract_face_features(face) for face in face_samples]
    label_array = np.array(face_labels)
    unique_labels = len(np.unique(label_array))
    sample_count = len(features)

    if ml_model not in ML_MODEL_OPTIONS:
        ml_model = "auto"

    if ml_model == "knn" or (ml_model == "auto" and sample_count < 15):
        classifier = KNeighborsClassifier(n_neighbors=min(3, sample_count))
    elif ml_model == "svc" or (ml_model == "auto" and 15 <= sample_count < 40):
        classifier = SVC(kernel="linear", probability=True, random_state=42)
    elif ml_model == "logistic" or (ml_model == "auto" and 40 <= sample_count < 80):
        classifier = LogisticRegression(max_iter=500, random_state=42)
    else:
        classifier = RandomForestClassifier(n_estimators=100, random_state=42)

    classifier.fit(features, label_array)
    logger.info("Trained ML classifier: %s on %d samples", classifier.__class__.__name__, sample_count)
    return classifier


def train_all_classifiers(face_samples, face_labels):
    """Train all 4 ML classifiers and return them as a dict."""
    if not face_samples:
        return {}
    features = [extract_face_features(face) for face in face_samples]
    label_array = np.array(face_labels)
    sample_count = len(features)
    classifiers = {}
    models_to_train = {
        "knn": KNeighborsClassifier(n_neighbors=min(3, sample_count)),
        "svc": SVC(kernel="linear", probability=True, random_state=42),
        "rf": RandomForestClassifier(n_estimators=100, random_state=42),
        "logistic": LogisticRegression(max_iter=500, random_state=42),
    }
    for name, clf in models_to_train.items():
        try:
            clf.fit(features, label_array)
            classifiers[name] = clf
        except Exception as exc:
            logger.warning("Could not train %s: %s", name, exc)
    return classifiers


def get_all_model_scores(face_image, all_classifiers, inverse_label_map):
    """Return per-model confidence scores for a face image as a dict."""
    features = extract_face_features(face_image)
    scores = {}
    model_labels = {"knn": "KNN", "svc": "SVC", "rf": "Random Forest", "logistic": "Logistic"}

    for key, clf in all_classifiers.items():
        label = model_labels.get(key, key)
        try:
            pred = clf.predict([features])[0]
            name = inverse_label_map.get(pred, "Unknown")
            if hasattr(clf, "predict_proba"):
                conf = float(clf.predict_proba([features])[0].max()) * 100
            elif hasattr(clf, "decision_function"):
                raw = clf.decision_function([features])
                raw_max = float(np.max(raw))
                # Normalize decision score to 0-100 range
                conf = min(max(raw_max * 10 + 50, 0), 100)
            else:
                conf = 0.0
            scores[key] = {"label": label, "name": name, "confidence": round(conf, 1)}
        except Exception:
            scores[key] = {"label": label, "name": "Error", "confidence": 0.0}
    return scores


def sanitize_name(name: str) -> str:
    cleaned = re.sub(r"[^\w\s-]+", "", name).strip()
    sanitized = re.sub(r"[\s-]+", "_", cleaned)
    return sanitized.strip("_")


def make_identity_key(name: str, reg_no: str = "", session: str = "") -> str:
    """Stable logical identity: name + registration number + session (each person is unique by triple)."""
    return f"{name.strip()}|{reg_no.strip()}|{session.strip()}"


def person_folder_slug(name: str, reg_no: str = "", session: str = "") -> str:
    """
    Filesystem directory name under KNOWN_FACES_DIR.
    With reg/session (web registration), folders are distinct even if display names match.
    CLI / legacy (empty reg and session): folder is sanitize_name(name) so old layouts keep working.
    Supports large cohorts (e.g. 150+ people); path length is capped for Windows.
    """
    nm = sanitize_name(name.strip()) or "unknown"
    reg = sanitize_name(reg_no.strip()) if reg_no and reg_no.strip() else ""
    ses = sanitize_name(session.strip()) if session and session.strip() else ""
    if reg or ses:
        parts = [p for p in (reg, ses, nm) if p]
        base = "__".join(parts)
    else:
        base = nm
    max_len = 160
    if len(base) > max_len:
        digest = hashlib.sha1(base.encode("utf-8")).hexdigest()[:16]
        base = base[: max_len - 17] + "_" + digest
    return base


def lookup_person_by_face_folder(face_folder: str) -> dict | None:
    """Return person row dict or None."""
    if not face_folder or face_folder == "Unknown":
        return None
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, name, reg_no, session, face_folder FROM people WHERE face_folder = ?",
            (face_folder,),
        )
        row = cursor.fetchone()
        return dict(row) if row else None


def get_face_folder_for_person_id(person_id: int) -> str:
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT face_folder FROM people WHERE id = ?", (person_id,))
        row = cursor.fetchone()
        if row:
            return row[0]
    return ""


def format_person_display(name: str, reg_no: str = "", session: str = "") -> str:
    parts = [name.strip()]
    reg_clean = reg_no.strip()
    if reg_clean:
        last_four = reg_clean[-4:] if len(reg_clean) >= 4 else reg_clean
        parts.append(f"({last_four})")
    if session and session.strip():
        parts.append(f"— {session.strip()}")
    return " ".join(parts)


def _migrate_people_add_identity(conn: sqlite3.Connection) -> None:
    """Upgrade legacy people table (name UNIQUE) to identity_key + face_folder."""
    cursor = conn.cursor()
    cursor.execute("PRAGMA foreign_keys=OFF")
    cursor.execute(
        """
        CREATE TABLE people_new (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            reg_no TEXT DEFAULT '',
            session TEXT DEFAULT '',
            identity_key TEXT NOT NULL UNIQUE,
            face_folder TEXT NOT NULL UNIQUE,
            created_at TEXT NOT NULL
        )
        """
    )
    cursor.execute("SELECT id, name, reg_no, session, created_at FROM people")
    rows = cursor.fetchall()
    used_ff: set[str] = set()
    for pid, name, reg, ses, created in rows:
        nm = (name or "").strip()
        reg = (reg or "").strip()
        ses = (ses or "").strip()
        ik = make_identity_key(nm, reg, ses)
        slug_ff = person_folder_slug(nm, reg, ses)
        legacy_ff = sanitize_name(nm)
        ff = slug_ff
        if os.path.isdir(os.path.join(KNOWN_FACES_DIR, legacy_ff)) and legacy_ff not in used_ff:
            ff = legacy_ff
        suffix = 0
        orig_ff = ff
        while ff in used_ff:
            suffix += 1
            ff = f"{orig_ff}_{suffix}"
        used_ff.add(ff)
        cursor.execute(
            """
            INSERT INTO people_new (id, name, reg_no, session, identity_key, face_folder, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (pid, nm, reg, ses, ik, ff, created),
        )
    cursor.execute("DROP TABLE people")
    cursor.execute("ALTER TABLE people_new RENAME TO people")
    cursor.execute("PRAGMA foreign_keys=ON")
    conn.commit()
    logger.info("Migrated people table to identity_key + face_folder (%d rows).", len(rows))


def get_person_id(name: str, reg_no: str = "", session: str = "") -> int:
    name = name.strip()
    if not name:
        raise ValueError("Name cannot be empty.")

    ik = make_identity_key(name, reg_no, session)
    ff = person_folder_slug(name, reg_no, session)

    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT id, face_folder FROM people WHERE identity_key = ?", (ik,))
        row = cursor.fetchone()
        if row:
            pid, stored_ff = row[0], row[1]
            cursor.execute(
                "UPDATE people SET name = ?, reg_no = ?, session = ? WHERE id = ?",
                (name, reg_no.strip(), session.strip(), pid),
            )
            conn.commit()
            return pid

        cursor.execute("SELECT id FROM people WHERE face_folder = ?", (ff,))
        if cursor.fetchone():
            ff = f"{ff}_{int(datetime.now().timestamp())}"

        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cursor.execute(
            """
            INSERT INTO people (name, reg_no, session, identity_key, face_folder, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (name, reg_no.strip(), session.strip(), ik, ff, created_at),
        )
        conn.commit()
        return cursor.lastrowid


def list_registered_people():
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT name, reg_no, session, created_at FROM people ORDER BY name")
        return cursor.fetchall()


def list_people_face_folder_meta() -> dict[str, dict]:
    """Map face_folder -> {name, reg_no, session} for UI / API."""
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT face_folder, name, reg_no, session FROM people")
        return {
            row[0]: {"name": row[1], "reg_no": row[2] or "", "session": row[3] or ""}
            for row in cursor.fetchall()
        }


def build_face_path(name: str, index: int, reg_no: str = "", session: str = "") -> str:
    folder = person_folder_slug(name, reg_no, session)
    safe_name = sanitize_name(name) or "face"
    return os.path.join(KNOWN_FACES_DIR, folder, f"{safe_name}_{index + 1}.jpg")


def get_haar_face_locations(image):
    if image.ndim != 2:
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray_image = image

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    if not os.path.exists(cascade_path):
        logger.error("Haar cascade file not found: %s", cascade_path)
        return []

    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        logger.error("Failed to load Haar cascade from %s", cascade_path)
        return []

    try:
        faces = detector.detectMultiScale(gray_image, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    except cv2.error as exc:
        logger.exception("Haar cascade detection failed")
        return []

    if len(faces) == 0:
        return []

    # OpenCV returns a NumPy array; normalize to a plain list of (x, y, w, h).
    return [tuple(map(int, face)) for face in faces]


def get_face_locations(image, mode: str = "auto"):
    if mode == "yolo":
        return get_yolo_face_locations(image)
    if mode == "haar":
        return get_haar_face_locations(image)

    yolo_faces = get_yolo_face_locations(image)
    return yolo_faces if yolo_faces else get_haar_face_locations(image)


def capture_and_save_faces(name: str, samples: int = 2, detection_mode: str = "auto"):
    person_id = get_person_id(name)
    face_folder = get_face_folder_for_person_id(person_id)
    if not face_folder:
        face_folder = person_folder_slug(name, "", "")
    person_dir = os.path.join(KNOWN_FACES_DIR, face_folder)
    os.makedirs(person_dir, exist_ok=True)
    detection_mode = detection_mode if detection_mode in DETECTION_MODES else "auto"
    logger.info("Registering %s with %d samples using detection mode %s", name, samples, detection_mode)

    video = cv2.VideoCapture(0)
    if not video.isOpened():
        raise RuntimeError("Could not open webcam. Check your camera and try again.")

    print(f"Registering '{name}' with {samples} samples. Press 'q' to stop early.")
    count = 0

    while count < samples:
        ret, frame = video.read()
        if not ret:
            break

        display_frame = frame.copy()
        face_locations = get_face_locations(frame, mode=detection_mode)

        if face_locations:
            x, y, w, h = face_locations[0]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face_image = gray[y:y+h, x:x+w]
            if face_image.size > 0:
                filename = build_face_path(name, count, "", "")
                cv2.imwrite(filename, face_image)
                count += 1
                print(f"Saved {filename}")

            cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                display_frame,
                f"Captured {count}/{samples}",
                (max(x, 10), max(y - 10, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )
        else:
            cv2.putText(
                display_frame,
                "No face detected. Hold still and face the camera.",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )

        cv2.imshow("Register Face", display_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    video.release()
    cv2.destroyAllWindows()
    if count > 0:
        invalidate_model_cache()
    print(f"Finished registration for '{name}'. {count} images saved. (Person ID: {person_id})")


def train_models(ml_model: str = "auto"):
    face_samples, face_labels, label_map = load_face_training_data()
    if not face_samples:
        return None, None, None, None

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(face_samples, np.array(face_labels))
    classifier = None
    try:
        classifier = train_ml_classifier(face_samples, face_labels, ml_model=ml_model)
    except Exception as exc:
        logger.warning("Could not train ML classifier: %s", exc)
        classifier = None

    inverse_label_map = {v: k for k, v in label_map.items()}
    logger.info("Trained models for %d people", len(label_map))
    return recognizer, classifier, label_map, inverse_label_map


def predict_face(face_image, recognizer, classifier, inverse_label_map, tolerance: float, mode: str = "hybrid"):
    mode = mode if mode in RECOGNITION_MODES else "hybrid"
    lbph_name = "Unknown"
    lbph_confidence = 1000.0
    classifier_name = "Unknown"
    classifier_confidence = 0.0

    if recognizer is not None and mode in ("lbph", "hybrid"):
        label, lbph_confidence = recognizer.predict(face_image)
        lbph_name = inverse_label_map.get(label, "Unknown")

    def _normalize_classifier_score(score):
        if np.ndim(score) == 0:
            return 1.0 / (1.0 + np.exp(-float(score)))
        score = np.asarray(score, dtype=np.float64)
        if score.ndim == 1:
            if score.size == 1:
                return 1.0 / (1.0 + np.exp(-score[0]))
            probabilities = np.exp(score - np.max(score))
            return float(np.max(probabilities) / np.sum(probabilities))
        score = score[0]
        if score.ndim == 1:
            probabilities = np.exp(score - np.max(score))
            return float(np.max(probabilities) / np.sum(probabilities))
        return 0.0

    if classifier is not None and mode in ("ml", "hybrid"):
        features = extract_face_features(face_image)
        predicted = classifier.predict([features])[0]
        classifier_name = inverse_label_map.get(predicted, "Unknown")
        if hasattr(classifier, "predict_proba"):
            classifier_confidence = classifier.predict_proba([features])[0].max()
        elif hasattr(classifier, "decision_function"):
            score = classifier.decision_function([features])
            classifier_confidence = _normalize_classifier_score(score)

    if mode == "lbph":
        return (lbph_name, lbph_confidence) if lbph_name != "Unknown" and lbph_confidence <= tolerance else ("Unknown", lbph_confidence)

    if mode == "ml":
        if classifier_name != "Unknown" and classifier_confidence >= 0.70:
            return classifier_name, classifier_confidence
        return "Unknown", classifier_confidence

    if lbph_name != "Unknown" and lbph_confidence <= tolerance:
        if classifier_name == lbph_name and classifier_confidence >= 0.70:
            return lbph_name, lbph_confidence
        if classifier_name == "Unknown" or classifier_confidence < 0.30:
            return lbph_name, lbph_confidence

    if classifier_name != "Unknown" and classifier_confidence >= 0.80:
        return classifier_name, classifier_confidence

    return "Unknown", max(lbph_confidence, classifier_confidence)


def already_marked_today(person_id: int) -> bool:
    today = date.today().isoformat()
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT 1 FROM attendance WHERE person_id = ? AND date = ? LIMIT 1",
            (person_id, today),
        )
        return cursor.fetchone() is not None


def mark_attendance(person_id: int, name: str):
    today = date.today().isoformat()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, entry_time FROM attendance WHERE person_id = ? AND date = ?",
            (person_id, today),
        )
        row = cursor.fetchone()
        if row is None:
            cursor.execute(
                "INSERT INTO attendance (person_id, date, entry_time, exit_time) VALUES (?, ?, ?, ?)",
                (person_id, today, now, now),
            )
            conn.commit()
            logger.info("Marked entry attendance for %s at %s", name, now)
            return True
        else:
            cursor.execute(
                "UPDATE attendance SET exit_time = ? WHERE person_id = ? AND date = ?",
                (now, person_id, today),
            )
            conn.commit()
            logger.info("Updated exit attendance for %s at %s", name, now)
            return True


def recognize_faces(
    tolerance: float = 80.0,
    recognition_mode: str = "hybrid",
    detection_mode: str = "auto",
    ml_model: str = "auto",
):
    recognition_mode = recognition_mode if recognition_mode in RECOGNITION_MODES else "hybrid"
    detection_mode = detection_mode if detection_mode in DETECTION_MODES else "auto"
    ml_model = ml_model if ml_model in ML_MODEL_OPTIONS else "auto"
    logger.info(
        "Starting recognition with mode=%s detection=%s ml_model=%s tolerance=%.1f",
        recognition_mode,
        detection_mode,
        ml_model,
        tolerance,
    )
    recognizer, classifier, label_map, inverse_label_map = train_models(ml_model=ml_model)
    if recognizer is None:
        raise RuntimeError("No known faces found. Register at least one person first.")

    video = cv2.VideoCapture(0)
    if not video.isOpened():
        raise RuntimeError("Could not open webcam. Check your camera and try again.")

    import time
    last_marked_time = {}
    print("Starting recognition. Press 'q' to stop.")

    while True:
        ret, frame = video.read()
        if not ret:
            break

        face_locations = get_face_locations(frame, mode=detection_mode)

        for (x, y, w, h) in face_locations:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face = gray[y:y+h, x:x+w]
            face_folder, confidence = predict_face(
                face,
                recognizer,
                classifier,
                inverse_label_map,
                tolerance,
                mode=recognition_mode,
            )

            label = "Unknown"
            if face_folder != "Unknown":
                person = lookup_person_by_face_folder(face_folder)
                if person:
                    person_id = person["id"]
                    label = format_person_display(
                        person["name"], person.get("reg_no") or "", person.get("session") or ""
                    )
                    if len(label) > 48:
                        label = label[:45] + "..."
                    
                    now_epoch = time.time()
                    if person_id not in last_marked_time or (now_epoch - last_marked_time[person_id] >= 20.0):
                        mark_attendance(person_id, person["name"])
                        last_marked_time[person_id] = now_epoch
                else:
                    label = face_folder[:48]

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_DUPLEX, 0.55, (0, 255, 0), 1)

        cv2.imshow("Attendance", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    video.release()
    cv2.destroyAllWindows()
    print("Attendance capture finished.")


def calculate_duration(entry_time_str: str, exit_time_str: str) -> str:
    if not entry_time_str or not exit_time_str:
        return "—"
    if entry_time_str == exit_time_str:
        return "Checked In"
    try:
        fmt = "%Y-%m-%d %H:%M:%S"
        t1 = datetime.strptime(entry_time_str, fmt)
        t2 = datetime.strptime(exit_time_str, fmt)
        diff = t2 - t1
        seconds = int(diff.total_seconds())
        if seconds < 60:
            return f"{seconds}s"
        minutes = seconds // 60
        if minutes < 60:
            return f"{minutes}m"
        hours = minutes // 60
        mins = minutes % 60
        return f"{hours}h {mins}m"
    except Exception:
        return "—"


def fetch_attendance(start_date: str = None, end_date: str = None, person_name: str = None):
    query = """
        SELECT
            people.name,
            people.reg_no,
            people.session,
            attendance.date,
            attendance.entry_time,
            attendance.exit_time
        FROM attendance
        JOIN people ON attendance.person_id = people.id
    """
    params = []
    filters = []

    if person_name:
        filters.append("people.name = ?")
        params.append(person_name.strip())
    if start_date:
        filters.append("attendance.date >= ?")
        params.append(start_date)
    if end_date:
        filters.append("attendance.date <= ?")
        params.append(end_date)

    if filters:
        query += " WHERE " + " AND ".join(filters)

    query += " ORDER BY attendance.date DESC, attendance.entry_time DESC"

    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute(query, params)
        raw_rows = cursor.fetchall()

    results = []
    for name, reg_no, session, date_val, entry_time, exit_time in raw_rows:
        duration = calculate_duration(entry_time, exit_time)
        results.append((name, reg_no, session, date_val, entry_time, exit_time, duration))
    return results


def view_attendance(start_date: str = None, end_date: str = None, person_name: str = None, limit: int = 50):
    rows = fetch_attendance(start_date, end_date, person_name)
    if not rows:
        print("No attendance records found.")
        return

    df = pd.DataFrame(rows, columns=["name", "reg_no", "session", "date", "entry_time", "exit_time", "duration"])
    if limit:
        df = df.head(limit)

    print(df.to_string(index=False))


def export_attendance(output_file: str, start_date: str = None, end_date: str = None, person_name: str = None):
    rows = fetch_attendance(start_date, end_date, person_name)
    if not rows:
        print("No attendance records to export.")
        return

    df = pd.DataFrame(rows, columns=["name", "reg_no", "session", "date", "entry_time", "exit_time", "duration"])
    df.to_csv(output_file, index=False)
    print(f"Exported {len(df)} records to {output_file}")


def show_menu():
    while True:
        print("\nFace Attendance System")
        print("1. Register user")
        print("2. Recognize attendance")
        print("3. View attendance report")
        print("4. Export attendance CSV")
        print("5. List registered people")
        print("6. Quit")

        choice = input("Choose an option [1-6]: ").strip()
        if choice == "1":
            name = input("Enter person name: ").strip()
            if not name:
                print("Name is required.")
                continue
            try:
                samples = int(input("Samples to capture [2]: ") or "2")
            except ValueError:
                samples = 2
            detection_mode = input("Detection mode [auto/haar/yolo]: ").strip().lower() or "auto"
            capture_and_save_faces(name, samples, detection_mode=detection_mode)
        elif choice == "2":
            tolerance_input = input("Recognition tolerance [80.0]: ").strip() or "80.0"
            try:
                tolerance = float(tolerance_input)
            except ValueError:
                tolerance = 80.0
            recognition_mode = input("Recognition mode [lbph/ml/hybrid]: ").strip().lower() or "hybrid"
            detection_mode = input("Detection mode [auto/haar/yolo]: ").strip().lower() or "auto"
            ml_model = input("ML model [auto/knn/svc/rf/logistic]: ").strip().lower() or "auto"
            recognize_faces(
                tolerance,
                recognition_mode=recognition_mode,
                detection_mode=detection_mode,
                ml_model=ml_model,
            )
        elif choice == "3":
            start_date = input("Start date (YYYY-MM-DD) or leave blank: ").strip() or None
            end_date = input("End date (YYYY-MM-DD) or leave blank: ").strip() or None
            person_name = input("Person name or leave blank: ").strip() or None
            limit = input("Max rows [50]: ").strip() or "50"
            try:
                limit = int(limit)
            except ValueError:
                limit = 50
            view_attendance(start_date, end_date, person_name, limit)
        elif choice == "4":
            filename = input(f"Output CSV file [{DEFAULT_CSV}]: ").strip() or DEFAULT_CSV
            start_date = input("Start date (YYYY-MM-DD) or leave blank: ").strip() or None
            end_date = input("End date (YYYY-MM-DD) or leave blank: ").strip() or None
            person_name = input("Person name or leave blank: ").strip() or None
            export_attendance(filename, start_date, end_date, person_name)
        elif choice == "5":
            people = list_registered_people()
            if not people:
                print("No registered people found.")
            else:
                for name, reg_no, session, created_at in people:
                    extra = f", {reg_no}, {session}" if (reg_no or session) else ""
                    print(f"- {name}{extra} (registered {created_at})")
        elif choice == "6":
            print("Goodbye.")
            break
        else:
            print("Invalid selection. Choose 1-6.")


def build_parser():
    parser = argparse.ArgumentParser(description="Face recognition attendance system")
    subparsers = parser.add_subparsers(dest="command")

    register_parser = subparsers.add_parser("register", help="Register a new person")
    register_parser.add_argument("--name", type=str, required=False, help="Person name for registration")
    register_parser.add_argument("--samples", type=int, default=2, help="Number of face samples to capture")
    register_parser.add_argument(
        "--detection-mode",
        type=str,
        choices=DETECTION_MODES,
        default="auto",
        help="Face detection mode for registration",
    )

    recognize_parser = subparsers.add_parser("recognize", help="Run live attendance recognition")
    recognize_parser.add_argument("--tolerance", type=float, default=80.0, help="Face matching tolerance")
    recognize_parser.add_argument(
        "--recognition-mode",
        type=str,
        choices=RECOGNITION_MODES,
        default="hybrid",
        help="Recognition mode to use",
    )
    recognize_parser.add_argument(
        "--detection-mode",
        type=str,
        choices=DETECTION_MODES,
        default="auto",
        help="Face detection mode",
    )
    recognize_parser.add_argument(
        "--ml-model",
        type=str,
        choices=ML_MODEL_OPTIONS,
        default="auto",
        help="ML classifier model selection",
    )

    view_parser = subparsers.add_parser("view", help="View attendance records")
    view_parser.add_argument("--start-date", type=str, help="Start date YYYY-MM-DD")
    view_parser.add_argument("--end-date", type=str, help="End date YYYY-MM-DD")
    view_parser.add_argument("--name", type=str, help="Filter by person name")
    view_parser.add_argument("--limit", type=int, default=50, help="Maximum rows to show")

    export_parser = subparsers.add_parser("export", help="Export attendance to CSV")
    export_parser.add_argument("--output", type=str, default=DEFAULT_CSV, help="CSV output file")
    export_parser.add_argument("--start-date", type=str, help="Start date YYYY-MM-DD")
    export_parser.add_argument("--end-date", type=str, help="End date YYYY-MM-DD")
    export_parser.add_argument("--name", type=str, help="Filter by person name")

    list_parser = subparsers.add_parser("list", help="List all registered people")

    menu_parser = subparsers.add_parser("menu", help="Show the interactive menu")

    return parser


def main():
    ensure_directories()
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        show_menu()
        return

    if args.command == "register":
        name = args.name or input("Enter person name: ").strip()
        if not name:
            raise ValueError("--name is required for register mode")
        capture_and_save_faces(name, args.samples, detection_mode=args.detection_mode)
    elif args.command == "recognize":
        recognize_faces(
            args.tolerance,
            recognition_mode=args.recognition_mode,
            detection_mode=args.detection_mode,
            ml_model=args.ml_model,
        )
    elif args.command == "view":
        view_attendance(args.start_date, args.end_date, args.name, args.limit)
    elif args.command == "export":
        export_attendance(args.output, args.start_date, args.end_date, args.name)
    elif args.command == "list":
        people = list_registered_people()
        if not people:
            print("No registered people found.")
        else:
            for name, reg_no, session, created_at in people:
                extra = f", {reg_no}, {session}" if (reg_no or session) else ""
                print(f"- {name}{extra} (registered {created_at})")
    elif args.command == "menu":
        show_menu()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
