import os
import csv
import time
import datetime
import numpy as np

from scanner import scan_rf
from classifier import identify
from fingerprint import extract_features

# ===================== CONFIG =====================
LOG_DIR = "logs"
LOG_FILE = os.path.join(LOG_DIR, "rf_log.csv")

CONFIDENCE_THRESHOLD = 70
SLEEP_TIME = 2   # seconds between scans

# ===================== INIT =====================
os.makedirs(LOG_DIR, exist_ok=True)

def init_log():
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp",
                "frequency",
                "rssi",
                "classification",
                "confidence",
                "status"
            ])

# ===================== SAFE FEATURE EXTRACTION =====================
def safe_extract(signal):
    try:
        return extract_features(signal.samples)
    except Exception as e:
        return None

# ===================== PROCESS SIGNAL =====================
def process_signal(signal):
    features = safe_extract(signal)

    if features is None:
        return {
            "label": "Invalid",
            "confidence": 0.0,
            "status": "ERROR"
        }

    try:
        label, confidence = identify(signal.samples)

        if confidence < CONFIDENCE_THRESHOLD:
            status = "UNKNOWN"
        else:
            status = "KNOWN"

        return {
            "label": label,
            "confidence": confidence,
            "status": status
        }

    except Exception:
        return {
            "label": "Error",
            "confidence": 0.0,
            "status": "ERROR"
        }

# ===================== LOGGING =====================
def log_result(signal, result):
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([
            datetime.datetime.now().isoformat(),
            getattr(signal, "freq", "NA"),
            getattr(signal, "rssi", "NA"),
            result["label"],
            round(result["confidence"], 2),
            result["status"]
        ])

# ===================== MAIN LOOP =====================
def run():
    print("🚀 RF Monitoring System Started...")
    print("Press Ctrl+C to stop\n")

    init_log()

    while True:
        try:
            signals = scan_rf()

            if not signals:
                print("No signals detected...")
                time.sleep(SLEEP_TIME)
                continue

            for signal in signals:
                result = process_signal(signal)

                print(f"[{result['status']}] "
                      f"{signal.freq/1e6:.2f} MHz | "
                      f"{signal.rssi:.1f} dBm | "
                      f"{result['label']} "
                      f"({result['confidence']:.1f}%)")

                log_result(signal, result)

            time.sleep(SLEEP_TIME)

        except KeyboardInterrupt:
            print("\n🛑 Stopped by user")
            break

        except Exception as e:
            print("⚠️ System error:", str(e))
            time.sleep(2)

# ===================== ENTRY =====================
if __name__ == "__main__":
    run()