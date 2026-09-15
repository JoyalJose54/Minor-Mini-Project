"""
Creates an ultra-lightweight resampled ICBHI lung dataset zip for high-speed upload to Colab.
Standardizes audio to 4000 Hz 16-bit mono. Shrinks 1.88 GB down to ~75 MB.
"""

import os
import glob
import zipfile
import soundfile as sf
import librosa
import numpy as np

RAW_LUNG_DIR = "data/raw/lung"
OUT_ZIP = "lung_dataset_light.zip"
TARGET_SR = 4000

def create_lightweight_lung_zip():
    wav_files = glob.glob(os.path.join(RAW_LUNG_DIR, "*.wav"))
    txt_files = glob.glob(os.path.join(RAW_LUNG_DIR, "*.txt"))

    print(f"Found {len(wav_files)} wav files and {len(txt_files)} txt annotation files.")
    if not wav_files:
        print("No wav files found in data/raw/lung.")
        return

    print(f"Packaging into {OUT_ZIP} ...")
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as z_out:
        # Add txt files directly
        for txt in txt_files:
            z_out.write(txt, arcname=os.path.basename(txt))

        # Add resampled wav files
        for i, wav_path in enumerate(wav_files):
            try:
                audio, orig_sr = sf.read(wav_path, dtype="float32")
                if audio.ndim > 1:
                    audio = np.mean(audio, axis=1)
                if orig_sr != TARGET_SR:
                    audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=TARGET_SR)
                
                # Convert to int16 PCM in memory
                pcm16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
                
                # Write to temp in memory
                import io
                buf = io.BytesIO()
                sf.write(buf, pcm16, TARGET_SR, format="WAV", subtype="PCM_16")
                buf.seek(0)
                z_out.writestr(os.path.basename(wav_path), buf.read())
            except Exception as e:
                print(f"Error processing {wav_path}: {e}")

            if (i + 1) % 150 == 0 or (i + 1) == len(wav_files):
                print(f"Processed {i + 1}/{len(wav_files)} files...")

    size_mb = os.path.getsize(OUT_ZIP) / (1024 * 1024)
    print(f"SUCCESS! Lightweight zip created: {OUT_ZIP} ({size_mb:.1f} MB)")

if __name__ == "__main__":
    create_lightweight_lung_zip()
