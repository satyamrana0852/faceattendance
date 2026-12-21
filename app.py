import base64
import json
import os
import re
import hashlib
from base64 import b64decode
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify, redirect, url_for, send_file

import face_attendance

app = Flask(__name__, template_folder="templates")
SAFE_NAME_RE = re.compile(r"[^\w\s-]")
NEW_FACE_SIMILARITY_THRESHOLD = 0.10
# NOTE: Used only for optional duplicate-blocking during registration.
# With the current simple feature representation, lower thresholds can falsely
# block different people. Keep this high to only stop near-identical duplicates.
DUPLICATE_SIMILARITY_THRESHOLD = 0.95


def sanitize_name(name: str) -> str:
    return SAFE_NAME_RE.sub("_", name).strip()


def decode_base64_image(data: str):
    if "," in data:
        _, data = data.split(",", 1)
    try:
        decoded = b64decode(data)
        array = np.frombuffer(decoded, np.uint8)
        image = cv2.imdecode(array, cv2.IMREAD_COLOR)
        return image
    except Exception:
        return None


def parse_json_payload():
    if not request.data:
        return {}
    try:
        return json.loads(request.data.decode('utf-8'))
    except Exception:
        return None


def _sha1_hex(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _best_match_from_saved_samples(features: np.ndarray):
    """
    Find the best match by comparing against all saved samples using cosine similarity
    of the same feature representation used by the ML classifiers.
    Returns: (best_name, best_similarity, sample_count_compared)
    """
    known_dir = face_attendance.KNOWN_FACES_DIR
    if not os.path.isdir(known_dir):
        return "Unknown", 0.0, 0

    best_name = "Unknown"
    best_sim = -1.0
    compared = 0

    for person_name in os.listdir(known_dir):
        person_dir = os.path.join(known_dir, person_name)
        if not os.path.isdir(person_dir):
            continue
        for fname in os.listdir(person_dir):
            if not fname.lower().endswith(".jpg"):
                continue
            fpath = os.path.join(person_dir, fname)
            img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
            if img is None or img.size == 0:
                continue
            try:
                other = face_attendance.extract_face_features(img)
            except Exception:
                continue
            compared += 1
            sim = _cosine_similarity(features, other)
            if sim > best_sim:
                best_sim = sim
                best_name = person_name

    if best_sim < 0.0:
        return "Unknown", 0.0, compared
    return best_name, best_sim, compared


def _get_similarity_score(classifier, face):
    try:
        if hasattr(classifier, "predict_proba"):
            proba = classifier.predict_proba([face])[0]
            return float(np.max(proba))
        if hasattr(classifier, "decision_function"):
            raw = classifier.decision_function([face])
            raw_max = float(np.max(raw))
            return min(max(raw_max * 0.1 + 0.5, 0.0), 1.0)
    except Exception:
        pass
    return 0.0


def save_face_sample(name: str, image_bgr, detection_mode: str = "auto", check_duplicate: bool = False,
                     reg_no: str = "", session: str = ""):
    person_id = face_attendance.get_person_id(name, reg_no=reg_no, session=session)
    face_folder = face_attendance.get_face_folder_for_person_id(person_id)
    if not face_folder:
        face_folder = face_attendance.person_folder_slug(name, reg_no, session)
    person_dir = os.path.join(face_attendance.KNOWN_FACES_DIR, face_folder)
    os.makedirs(person_dir, exist_ok=True)
    existing = [f for f in os.listdir(person_dir) if f.lower().endswith(".jpg")]
    index = len(existing)
    filename = face_attendance.build_face_path(name, index, reg_no, session)

    if detection_mode == "yolo" and not face_attendance.is_yolo_model_available():
        return None, None, index, "YOLO model files are not available. Use Haar or auto detection."

    if check_duplicate:
        try:
            face_locations = face_attendance.get_face_locations(image_bgr, mode=detection_mode)
            app.logger.info(
                "register duplicate-check: folder=%s detection=%s faces=%d",
                face_folder,
                detection_mode,
                len(face_locations),
            )
            if len(face_locations) > 0:
                x, y, w, h = face_locations[0]
                gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
                face = gray[y:y + h, x:x + w]
                features = face_attendance.extract_face_features(face)
                best_name, best_sim, compared = _best_match_from_saved_samples(features)
                app.logger.info(
                    "register duplicate-check best=%s sim=%.4f compared=%d",
                    best_name,
                    best_sim,
                    compared,
                )

                if (
                    best_sim >= DUPLICATE_SIMILARITY_THRESHOLD
                    and best_name != "Unknown"
                    and best_name.lower() != face_folder.lower()
                ):
                    pct = round(best_sim * 100, 1)
                    threshold_pct = int(round(DUPLICATE_SIMILARITY_THRESHOLD * 100))
                    other = face_attendance.lookup_person_by_face_folder(best_name)
                    other_label = (
                        face_attendance.format_person_display(
                            other["name"], other.get("reg_no") or "", other.get("session") or ""
                        )
                        if other
                        else best_name
                    )
                    return None, None, index, (
                        f"This face is {pct}% similar to '{other_label}' who is already registered. "
                        f"Registration blocked (threshold: {threshold_pct}%)."
                    )
        except Exception:
            app.logger.exception("Duplicate-check failed; continuing with registration.")

    try:
        face_locations = face_attendance.get_face_locations(image_bgr, mode=detection_mode)
    except Exception:
        app.logger.exception("Face detection failed during sample registration")
        return None, None, index, "Face detection failed. Please try again."

    if len(face_locations) == 0:
        return None, None, index, "No face detected in the image."

    x, y, w, h = face_locations[0]
    face_crop = image_bgr[y:y + h, x:x + w]
    image_gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
    cv2.imwrite(filename, image_gray)
    face_attendance.invalidate_model_cache()
    return filename, person_id, index + 1, None


def recognize_face_image(
    image_bgr,
    tolerance: float = 60.0,
    recognition_mode: str = "hybrid",
    detection_mode: str = "auto",
    ml_model: str = "auto",
):
    recognizer, classifier, label_map, inverse_label_map = face_attendance.get_cached_models(ml_model=ml_model)
    if recognizer is None:
        return None, "No known faces found. Register at least one person first."

    face_locations = face_attendance.get_face_locations(image_bgr, mode=detection_mode)
    if len(face_locations) == 0:
        return None, "No face detected in the image."

    x, y, w, h = face_locations[0]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    face = gray[y:y+h, x:x+w]
    face_folder_label, _ = face_attendance.predict_face(
        face,
        recognizer,
        classifier,
        inverse_label_map,
        tolerance,
        mode=recognition_mode,
    )

    if face_folder_label != "Unknown":
        person = face_attendance.lookup_person_by_face_folder(face_folder_label)
        if person:
            person_id = person["id"]
            display = face_attendance.format_person_display(
                person["name"], person.get("reg_no") or "", person.get("session") or ""
            )
            face_attendance.mark_attendance(person_id, person["name"])
            return {
                "name": person["name"],
                "reg_no": person.get("reg_no") or "",
                "session": person.get("session") or "",
                "display": display,
                "face_folder": face_folder_label,
            }, None
        return {
            "name": face_folder_label,
            "reg_no": "",
            "session": "",
            "display": face_folder_label,
            "face_folder": face_folder_label,
        }, None

    return {
        "name": "Unknown",
        "reg_no": "",
        "session": "",
        "display": "Unknown",
        "face_folder": "",
    }, None


def model_scores_for_image(image_bgr, detection_mode: str = "auto"):
    all_classifiers, inverse_label_map = face_attendance.get_cached_all_classifiers()
    if not all_classifiers:
        return None, "No registered faces found."

    try:
        face_locations = face_attendance.get_face_locations(image_bgr, mode=detection_mode)
    except Exception:
        app.logger.exception("Face detection failed while scoring models")
        return None, "Face detection failed."

    if not face_locations:
        return None, "No face detected in the image."

    x, y, w, h = face_locations[0]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    face = gray[y:y+h, x:x+w]

    scores = face_attendance.get_all_model_scores(face, all_classifiers, inverse_label_map)
    for score in scores.values():
        face_folder = score.get("name", "")
        person = face_attendance.lookup_person_by_face_folder(face_folder)
        if person:
            score["display"] = face_attendance.format_person_display(
                person["name"], person.get("reg_no") or "", person.get("session") or ""
            )
        else:
            score["display"] = face_folder
    return scores, None


def best_model_match(scores: dict):
    best_key = None
    best_score = None
    for key, score in (scores or {}).items():
        name = score.get("name", "")
        if not name or name in ("Unknown", "Error"):
            continue
        if best_score is None or score.get("confidence", 0) > best_score.get("confidence", 0):
            best_key = key
            best_score = score
    if not best_score:
        return None
    return best_key, best_score


@app.route("/")
def index():
    return redirect(url_for("menu"))


@app.route("/menu")
def menu():
    return render_template("menu.html")


@app.route("/register")
def register_page():
    return render_template("register.html")


@app.route("/recognize")
def recognize_page():
    return render_template("recognize.html")


@app.route("/attendance")
def attendance_page():
    records = face_attendance.fetch_attendance()
    return render_template("attendance.html", records=records)


@app.route("/samples")
def samples_page():
    return render_template("samples.html")


@app.route("/api/samples")
def api_samples():
    """Return a JSON list of all registered people and their sample image metadata."""
    known_dir = face_attendance.KNOWN_FACES_DIR
    result = []
    if not os.path.isdir(known_dir):
        return jsonify(people=[])

    meta_by_folder = face_attendance.list_people_face_folder_meta()
    for face_folder in sorted(os.listdir(known_dir)):
        person_dir = os.path.join(known_dir, face_folder)
        if not os.path.isdir(person_dir):
            continue
        samples = []
        for fname in sorted(os.listdir(person_dir)):
            if not fname.lower().endswith(".jpg"):
                continue
            fpath = os.path.join(person_dir, fname)
            stat = os.stat(fpath)
            samples.append({
                "filename": fname,
                "path": f"{face_folder}/{fname}",
                "size_kb": round(stat.st_size / 1024, 1),
                "captured_at": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            })
        m = meta_by_folder.get(face_folder)
        display_name = m["name"] if m else face_folder
        result.append({
            "face_folder": face_folder,
            "name": display_name,
            "reg_no": (m or {}).get("reg_no", ""),
            "session": (m or {}).get("session", ""),
            "sample_count": len(samples),
            "samples": samples,
        })
    return jsonify(people=result)


@app.route("/api/sample_image/<person>/<filename>")
def api_sample_image(person, filename):
    """Serve a face sample image as a base64 JPEG data URL."""
    safe_person = re.sub(r"[^\w\-]", "", person)
    safe_file   = re.sub(r"[^\w\-.]", "", filename)
    fpath = os.path.join(face_attendance.KNOWN_FACES_DIR, safe_person, safe_file)
    if not os.path.isfile(fpath):
        return jsonify(error="Not found"), 404
    with open(fpath, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    return jsonify(image="data:image/jpeg;base64," + data)


@app.route("/api/sample_delete", methods=["POST"])
def api_sample_delete():
    """Delete a specific sample image file."""
    payload = parse_json_payload() or {}
    person   = re.sub(r"[^\w\-]", "", payload.get("person", ""))
    filename = re.sub(r"[^\w\-.]", "", payload.get("filename", ""))
    if not person or not filename:
        return jsonify(error="person and filename required"), 400
    fpath = os.path.join(face_attendance.KNOWN_FACES_DIR, person, filename)
    if not os.path.isfile(fpath):
        return jsonify(error="File not found"), 404
    os.remove(fpath)
    face_attendance.invalidate_model_cache()
    return jsonify(ok=True)


@app.route("/api/person_delete", methods=["POST"])
def api_person_delete():
    """Delete ALL samples for a person and remove from DB."""
    payload = parse_json_payload() or {}
    person = re.sub(r"[^\w\-]", "", payload.get("person", ""))
    if not person:
        return jsonify(error="person is required"), 400
    person_dir = os.path.join(face_attendance.KNOWN_FACES_DIR, person)
    deleted = 0
    if os.path.isdir(person_dir):
        for fname in os.listdir(person_dir):
            fpath = os.path.join(person_dir, fname)
            if os.path.isfile(fpath):
                os.remove(fpath)
                deleted += 1
        try:
            os.rmdir(person_dir)
        except OSError:
            pass
    face_attendance.invalidate_model_cache()
    return jsonify(ok=True, deleted=deleted)


@app.route("/api/register", methods=["POST"])
def api_register():
    payload = parse_json_payload()
    if payload is None:
        return jsonify(error="Invalid JSON payload."), 400
    payload = payload or {}

    name = payload.get("name", "").strip()
    image_data = payload.get("image")
    detection_mode = payload.get("detection_mode", "auto").strip().lower()
    check_duplicate = payload.get("check_duplicate", False)
    reg_no   = payload.get("reg_no", "").strip()
    session  = payload.get("session", "").strip()

    if not name:
        return jsonify(error="Name is required."), 400
    if not image_data:
        return jsonify(error="Image data is required."), 400

    # Debug: checksum the incoming payload bytes to ensure the server is actually
    # receiving a different image when a different face is captured.
    try:
        raw_b64 = image_data.split(",", 1)[1] if "," in image_data else image_data
        decoded_bytes = b64decode(raw_b64)
        app.logger.info(
            "register upload: name=%s bytes=%d sha1=%s",
            sanitize_name(name),
            len(decoded_bytes),
            _sha1_hex(decoded_bytes)[:12],
        )
    except Exception:
        app.logger.info("register upload: name=%s (could not decode bytes for checksum)", sanitize_name(name))

    image = decode_base64_image(image_data)
    if image is None:
        return jsonify(error="Invalid image data."), 400

    filename, person_id, sample_count, error = save_face_sample(
        name, image, detection_mode=detection_mode,
        check_duplicate=check_duplicate, reg_no=reg_no, session=session
    )
    if error:
        return jsonify(error=error), 400
    return jsonify(message="Saved sample", sample_count=sample_count)


@app.route("/api/recognize", methods=["POST"])
def api_recognize():
    payload = parse_json_payload()
    if payload is None:
        return jsonify(error="Invalid JSON payload."), 400
    payload = payload or {}

    image_data = payload.get("image")
    tolerance = float(payload.get("tolerance", 80.0))
    recognition_mode = payload.get("recognition_mode", "hybrid").strip().lower()
    detection_mode = payload.get("detection_mode", "auto").strip().lower()
    ml_model = payload.get("ml_model", "auto").strip().lower()

    if not image_data:
        return jsonify(error="Image data is required."), 400

    image = decode_base64_image(image_data)
    if image is None:
        return jsonify(error="Invalid image data."), 400

    result, error = recognize_face_image(
        image,
        tolerance=tolerance,
        recognition_mode=recognition_mode,
        detection_mode=detection_mode,
        ml_model=ml_model,
    )
    if error or result is None:
        return jsonify(error=error or "Recognition failed.")
    if result.get("name") == "Unknown":
        scores, score_error = model_scores_for_image(image, detection_mode=detection_mode)
        best = best_model_match(scores) if not score_error else None
        if best:
            best_key, best_score = best
            face_folder = best_score.get("name", "")
            person = face_attendance.lookup_person_by_face_folder(face_folder)
            if person:
                display = face_attendance.format_person_display(
                    person["name"], person.get("reg_no") or "", person.get("session") or ""
                )
                attendance_marked = face_attendance.mark_attendance(person["id"], person["name"])
                return jsonify(
                    name=person["name"],
                    reg_no=person.get("reg_no", ""),
                    session=person.get("session", ""),
                    display=display,
                    face_folder=face_folder,
                    match_source="ml_best",
                    ml_model=best_key,
                    confidence=best_score.get("confidence", 0),
                    attendance_marked=attendance_marked,
                    error=None,
                )
    return jsonify(
        name=result.get("name"),
        reg_no=result.get("reg_no", ""),
        session=result.get("session", ""),
        display=result.get("display", result.get("name")),
        face_folder=result.get("face_folder", ""),
        match_source="recognizer",
        attendance_marked=result.get("name") != "Unknown",
        error=None,
    )


@app.route("/api/model_scores", methods=["POST"])
def api_model_scores():
    """Return confidence scores from all 4 ML models for a given face image."""
    payload = parse_json_payload()
    if payload is None:
        return jsonify(error="Invalid JSON payload."), 400
    payload = payload or {}

    image_data = payload.get("image")
    detection_mode = payload.get("detection_mode", "auto").strip().lower()

    if not image_data:
        return jsonify(error="Image data is required."), 400

    image = decode_base64_image(image_data)
    if image is None:
        return jsonify(error="Invalid image data."), 400

    scores, error = model_scores_for_image(image, detection_mode=detection_mode)
    if error:
        status = 500 if error == "Face detection failed." else 400
        return jsonify(error=error), status
    return jsonify(scores=scores)


@app.errorhandler(400)
def handle_bad_request(error):
    if request.path.startswith("/api/"):
        description = getattr(error, "description", str(error))
        return jsonify(error=str(description)), 400
    return error


@app.errorhandler(500)
def handle_internal_error(error):
    if request.path.startswith("/api/"):
        return jsonify(error="Internal server error."), 500
    return error


@app.route("/export_csv")
def export_csv():
    output_file = os.path.join(face_attendance.DATA_DIR, "attendance_export.csv")
    face_attendance.export_attendance(output_file)
    if not os.path.exists(output_file):
        return "No attendance records found.", 404
    return send_file(output_file, as_attachment=True)


def run_web():
    face_attendance.ensure_directories()
    app.run(host="127.0.0.1", port=5000)


if __name__ == "__main__":
    run_web()
