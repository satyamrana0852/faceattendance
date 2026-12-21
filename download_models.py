import os
import requests
import json
import shutil

MODELS_DIR = "mobile_app/www/models"
BASE_URLS = [
    "https://cdn.jsdelivr.net/gh/justadudewhohacks/face-api.js@master/weights",
    "https://raw.githubusercontent.com/justadudewhohacks/face-api.js/master/weights"
]

MODELS = [
    "ssd_mobilenetv1_model-weights_manifest.json",
    "face_landmark_68_model-weights_manifest.json",
    "face_recognition_model-weights_manifest.json"
]

def download_file(filename, target_name=None):
    if target_name is None:
        target_name = filename
    path = os.path.join(MODELS_DIR, target_name)
    
    for base_url in BASE_URLS:
        url = f"{base_url}/{filename}"
        print(f"Trying to download {filename} from {base_url}...")
        try:
            with requests.get(url, stream=True, timeout=30) as r:
                r.raise_for_status()
                with open(path, 'wb') as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
            print(f"Successfully downloaded {filename} as {target_name}")
            return True
        except Exception as e:
            print(f"Failed to download {filename} from {base_url}: {e}")
            continue
    return False

def main():
    if not os.path.exists(MODELS_DIR):
        os.makedirs(MODELS_DIR)

    for manifest_name in MODELS:
        # We download the manifest to memory first
        success = False
        data = None
        for base_url in BASE_URLS:
            url = f"{base_url}/{manifest_name}"
            try:
                r = requests.get(url, timeout=30)
                r.raise_for_status()
                data = r.json()
                success = True
                break
            except:
                continue
        
        if success and data:
            print(f"Processing manifest {manifest_name}...")
            # Update shards in manifest and download them
            for entry in (data if isinstance(data, list) else [data]):
                shards = entry.get("paths", [])
                new_shards = []
                for shard in shards:
                    new_shard_name = shard + ".bin"
                    if download_file(shard, new_shard_name):
                        new_shards.append(new_shard_name)
                    else:
                        new_shards.append(shard) # fallback
                entry["paths"] = new_shards
            
            # Save the modified manifest
            with open(os.path.join(MODELS_DIR, manifest_name), 'w', encoding='utf-8') as f:
                json.dump(data, f)
            print(f"Saved modified manifest {manifest_name}")

if __name__ == "__main__":
    main()
