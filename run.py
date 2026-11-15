"""One command: download data if needed, train if needed, start the dashboard.

    python run.py            # http://localhost:8000
    python run.py --retrain  # force retraining
    python run.py --prepare  # download + train only, then exit (used as the Render build step)
"""
import io
import os
import sys
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "data", "raw")
URL = "https://archive.ics.uci.edu/static/public/481/emg+data+for+gestures.zip"


def prepare(force=False):
    if not os.path.isdir(os.path.join(RAW, "EMG_data_for_gestures-master")):
        print("Downloading UCI 'EMG data for gestures' (~18 MB)...")
        os.makedirs(RAW, exist_ok=True)
        with urllib.request.urlopen(URL) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall(RAW)
    models = os.path.join(ROOT, "models")
    if force or not all(os.path.exists(os.path.join(models, f)) for f in ("norms.json", "metrics.json", "rf_loso.joblib")):
        import train
        train.main()


def main():
    prepare(force="--retrain" in sys.argv)
    if "--prepare" in sys.argv:
        return
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    # on a host like Render, PORT is set and we must listen on all interfaces
    host = os.environ.get("HOST", "0.0.0.0" if "PORT" in os.environ else "127.0.0.1")
    print(f"\nMyoTrace running at http://localhost:{port}")
    uvicorn.run("app.server:app", host=host, port=port)


if __name__ == "__main__":
    main()
