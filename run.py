"""One command: download data if needed, train if needed, start the dashboard.

    python run.py            # http://localhost:8000
    python run.py --retrain  # force retraining
"""
import io
import os
import sys
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "data", "raw")
URL = "https://archive.ics.uci.edu/static/public/481/emg+data+for+gestures.zip"


def main():
    if not os.path.isdir(os.path.join(RAW, "EMG_data_for_gestures-master")):
        print("Downloading UCI 'EMG data for gestures' (~18 MB)...")
        os.makedirs(RAW, exist_ok=True)
        with urllib.request.urlopen(URL) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall(RAW)
    if "--retrain" in sys.argv or not os.path.exists(os.path.join(ROOT, "models", "norms.json")) \
            or not os.path.exists(os.path.join(ROOT, "models", "rf_loso.joblib")):
        import train
        train.main()
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    print(f"\nMyoTrace running at http://localhost:{port}")
    uvicorn.run("app.server:app", host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
