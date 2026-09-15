"""
Official Biomedical Dataset Automated Downloader.

Downloads the complete, authentic research datasets directly from source:
1. Heart: CirCor DigiScope Phonocardiogram Dataset (CinC 2022) from PhysioNet (~471 MB)
   URL: https://physionet.org/static/published-projects/circor-heart-sound/the-circor-digiscope-phonocardiogram-dataset-1.0.3.zip

2. Lung: ICBHI 2017 Respiratory Sound Database from Aristotle Univ / ICBHI Challenge (~1.88 GB)
   URL: https://bhichallenge.med.auth.gr/sites/default/files/ICBHI_final_database/ICBHI_final_database.zip
"""

import os
import sys
import ssl
import zipfile
import shutil
import urllib.request
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CIRCOR_HEART_URL = "https://physionet.org/static/published-projects/circor-heart-sound/the-circor-digiscope-phonocardiogram-dataset-1.0.3.zip"
ICBHI_LUNG_URL = "https://bhichallenge.med.auth.gr/sites/default/files/ICBHI_final_database/ICBHI_final_database.zip"


def download_file_with_progress(url: str, dest_path: str, is_unverified_ssl: bool = False, max_retries: int = 5):
    """Downloads a large file over HTTP/HTTPS with resume support and progress updates."""
    ctx = ssl._create_unverified_context() if is_unverified_ssl else None
    
    # Check if target already exists and get its size
    existing_bytes = os.path.getsize(dest_path) if os.path.exists(dest_path) else 0

    # First do a HEAD or initial request to get total length
    head_req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    with urllib.request.urlopen(head_req, context=ctx, timeout=30) as probe:
        total_size = int(probe.headers.get("content-length", 0))

    if existing_bytes >= total_size and total_size > 0:
        logger.info(f"File already fully downloaded: {dest_path} ({existing_bytes / (1024 * 1024):.1f} MB)")
        return

    logger.info(f"Connecting to: {url}")
    logger.info(f"Total file size: {total_size / (1024 * 1024):.1f} MB | Already downloaded: {existing_bytes / (1024 * 1024):.1f} MB")

    retries = 0
    chunk_size = 1024 * 1024  # 1MB chunks

    while retries < max_retries:
        try:
            curr_size = os.path.getsize(dest_path) if os.path.exists(dest_path) else 0
            if curr_size >= total_size and total_size > 0:
                logger.info("Download completed successfully.")
                break

            headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
            if curr_size > 0:
                headers["Range"] = f"bytes={curr_size}-"
                logger.info(f"Resuming download from byte offset {curr_size} ({curr_size / (1024 * 1024):.1f} MB)...")

            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, context=ctx, timeout=45) as response:
                mode = "ab" if curr_size > 0 else "wb"
                downloaded = curr_size
                last_logged_mb = downloaded / (1024 * 1024)

                with open(dest_path, mode) as f_out:
                    while True:
                        chunk = response.read(chunk_size)
                        if not chunk:
                            break
                        f_out.write(chunk)
                        downloaded += len(chunk)
                        current_mb = downloaded / (1024 * 1024)
                        if current_mb - last_logged_mb >= 20:
                            pct = (downloaded / total_size * 100) if total_size else 0
                            logger.info(f"Progress: {current_mb:.1f} MB / {total_size / (1024 * 1024):.1f} MB ({pct:.1f}%)")
                            last_logged_mb = current_mb

            # Verify final size
            final_size = os.path.getsize(dest_path) if os.path.exists(dest_path) else 0
            if total_size > 0 and final_size < total_size:
                raise ConnectionResetError(f"Premature EOF: only {final_size} of {total_size} bytes downloaded.")
            
            logger.info(f"Download complete & verified: {dest_path}")
            break

        except Exception as exc:
            retries += 1
            logger.warning(f"Download stream error: {exc}. Retrying ({retries}/{max_retries}) in 5s...")
            import time
            time.sleep(5)
            if retries >= max_retries:
                raise RuntimeError(f"Failed to complete download of {url} after {max_retries} attempts.") from exc



def extract_zip(zip_path: str, extract_to: str):
    """Extracts zip archive and flattens directory if nested."""
    logger.info(f"Extracting {zip_path} into {extract_to} ...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(extract_to)
    logger.info("Extraction complete.")

    # Flatten nested root folder if zip extracted everything into a single subfolder
    subdirs = [os.path.join(extract_to, d) for d in os.listdir(extract_to) if os.path.isdir(os.path.join(extract_to, d))]
    for sdir in subdirs:
        # If the subfolder contains audio or csv files, move them to extract_to
        for root, _, files in os.walk(sdir):
            for file in files:
                if file.endswith((".wav", ".txt", ".csv", ".tsv", ".hea", ".tsv")):
                    src_f = os.path.join(root, file)
                    dst_f = os.path.join(extract_to, file)
                    if not os.path.exists(dst_f):
                        shutil.move(src_f, dst_f)


def download_heart_dataset(target_dir="data/raw/heart"):
    """Downloads and extracts the full CirCor DigiScope (CinC 2022) Heart Dataset."""
    os.makedirs(target_dir, exist_ok=True)
    zip_path = os.path.join(target_dir, "circor_heart.zip")

    logger.info("==================================================")
    logger.info("DOWNLOADING OFFICIAL HEART DATASET (CirCor DigiScope 2022)")
    logger.info("==================================================")

    download_file_with_progress(CIRCOR_HEART_URL, zip_path, is_unverified_ssl=False)
    extract_zip(zip_path, target_dir)

    # Clean up zip
    if os.path.exists(zip_path):
        os.remove(zip_path)
        logger.info(f"Removed temporary zip: {zip_path}")

    logger.info("Heart dataset ready in data/raw/heart/")


def download_lung_dataset(target_dir="data/raw/lung"):
    """Downloads and extracts the official ICBHI 2017 Challenge Final Database."""
    os.makedirs(target_dir, exist_ok=True)
    zip_path = os.path.join(target_dir, "icbhi_lung.zip")

    logger.info("==================================================")
    logger.info("DOWNLOADING OFFICIAL LUNG DATASET (ICBHI 2017 Challenge)")
    logger.info("==================================================")

    download_file_with_progress(ICBHI_LUNG_URL, zip_path, is_unverified_ssl=True)
    extract_zip(zip_path, target_dir)

    # Clean up zip
    if os.path.exists(zip_path):
        os.remove(zip_path)
        logger.info(f"Removed temporary zip: {zip_path}")

    logger.info("Lung dataset ready in data/raw/lung/")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--heart-only", action="store_true", help="Download only the CirCor Heart dataset (~471MB)")
    parser.add_argument("--lung-only", action="store_true", help="Download only the ICBHI Lung dataset (~1.88GB)")
    args = parser.parse_args()

    if args.heart_only:
        download_heart_dataset()
    elif args.lung_only:
        download_lung_dataset()
    else:
        download_heart_dataset()
        download_lung_dataset()
