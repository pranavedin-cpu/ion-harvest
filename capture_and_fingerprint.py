import csv
import datetime
import os
import traceback
from scanner import scan_rf
from classifier import classify_signal
from fingerprint import extract_fingerprint
LOG_FILE = "rf_log.csv"
def init_log():
"""Create CSV with header if not exists"""
if not os.path.exists(LOG_FILE):
with open(LOG_FILE, "w", newline="") as f:
writer = csv.writer(f)
writer.writerow([
"timestamp",
"frequency",
"rssi",
"label",
"confidence",
"fingerprint"
])

def log_signal(data):
"""Write one signal entry"""
with open(LOG_FILE, "a", newline="") as f:
writer = csv.writer(f)
writer.writerow(data)

def process_signal(signal):
"""Process one RF signal safely"""
try:
label, confidence = classify_signal(signal)

```
    fingerprint = extract_fingerprint(signal)

    timestamp = datetime.datetime.now().isoformat()

    log_signal([
        timestamp,
        signal.freq,
        round(signal.rssi, 2),
        label,
        round(confidence, 2),
        fingerprint.tolist() if hasattr(fingerprint, "tolist") else fingerprint
    ])

    print(f"[+] {timestamp} | {signal.freq/1e6:.2f} MHz | {label} ({confidence:.1f}%)")

except Exception as e:
    print("[ERROR] Signal processing failed:", e)
    traceback.print_exc()
```

def run_capture():
"""Main loop"""
print("📡 RF Capture Started... Press Ctrl+C to stop")

```
init_log()

try:
    while True:
        signals = scan_rf()

        if not signals:
            continue

        for signal in signals:
            process_signal(signal)

except KeyboardInterrupt:
    print("\n🛑 Stopped by user")

except Exception as e:
    print("[FATAL ERROR]:", e)
    traceback.print_exc()
```

if **name** == "**main**":
run_capture()
