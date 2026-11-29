import json
import time
from pathlib import Path

from google.colab import auth
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = PROJECT_ROOT / "artifacts" / "artifact_manifest.json"

MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"
TOKENIZER_DIR = PROJECT_ROOT / "phase_1" / "preprocessing"
DATASET_DIR = PROJECT_ROOT / "data" / "cleaned"

for directory in [MODEL_DIR, TOKENIZER_DIR, DATASET_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


def authenticate_drive():
    print("Authenticating with Google Drive...")
    auth.authenticate_user()
    return build("drive", "v3")


def download_file(service, filename, file_id, expected_size, destination):
    destination = Path(destination)
    partial_path = destination.with_suffix(destination.suffix + ".part")

    if destination.exists() and destination.stat().st_size == expected_size:
        print(f"Already downloaded and verified: {filename}")
        return

    for attempt in range(1, 4):
        try:
            if partial_path.exists():
                partial_path.unlink()

            request = service.files().get_media(fileId=file_id)

            with open(partial_path, "wb") as file_handle:
                downloader = MediaIoBaseDownload(
                    file_handle,
                    request,
                    chunksize=5 * 1024 * 1024
                )

                done = False

                while not done:
                    status, done = downloader.next_chunk(num_retries=5)

                    if status:
                        print(
                            f"{filename}: "
                            f"{int(status.progress() * 100)}%"
                        )

            actual_size = partial_path.stat().st_size

            if actual_size != expected_size:
                raise ValueError(
                    f"Size mismatch: expected {expected_size}, "
                    f"received {actual_size}"
                )

            partial_path.replace(destination)
            print(f"Successfully downloaded and verified: {filename}")
            return

        except Exception as error:
            print(f"Attempt {attempt} failed for {filename}: {error}")

            if partial_path.exists():
                partial_path.unlink()

            if attempt == 3:
                raise

            time.sleep(5)


def download_category(service, category, destination_dir):
    if category not in manifest:
        raise KeyError(f"Missing '{category}' section in artifact manifest.")

    for filename, details in manifest[category].items():
        download_file(
            service,
            filename,
            details["file_id"],
            details["size_bytes"],
            destination_dir / filename
        )


def main():
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Artifact manifest not found: {MANIFEST_PATH}"
        )

    with open(MANIFEST_PATH, "r") as file:
        global manifest
        manifest = json.load(file)

    service = authenticate_drive()

    download_category(service, "models", MODEL_DIR)
    download_category(service, "preprocessing", TOKENIZER_DIR)
    download_category(service, "datasets", DATASET_DIR)

    print("\nAll models, preprocessing assets, and datasets downloaded and verified!")


if __name__ == "__main__":
    main()
