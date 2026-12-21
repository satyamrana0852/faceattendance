import requests
import os

MODELS_DIR = "mobile_app/www/models"
BASE_URL = "https://raw.githubusercontent.com/justadudewhohacks/face-api.js/master/weights"

FILES = [
    "face_recognition_model-shard1",
    "face_recognition_model-shard2",
    "ssd_mobilenetv1_model-shard1",
    "ssd_mobilenetv1_model-shard2",
    "face_landmark_68_model-shard1"
]

def check_size(filename):
    url = f"{BASE_URL}/{filename}"
    local_path = os.path.join(MODELS_DIR, filename)
    
    response = requests.head(url)
    remote_size = int(response.headers.get('Content-Length', 0))
    local_size = os.path.getsize(local_path) if os.path.exists(local_path) else 0
    
    print(f"{filename}: Remote={remote_size}, Local={local_size}")
    if remote_size != local_size:
        print(f"  SIZE MISMATCH! Redownloading...")
        r = requests.get(url)
        with open(local_path, "wb") as f:
            f.write(r.content)
        print(f"  New local size: {os.path.getsize(local_path)}")

if __name__ == "__main__":
    for f in FILES:
        check_size(f)
