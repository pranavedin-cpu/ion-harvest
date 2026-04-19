from rtlsdr import RtlSdr
import numpy as np
import time
import hashlib
import json
import os
from scipy.signal import spectrogram
from PyQt5 import QtWidgets
import pyqtgraph as pg
import threading

# ================= SDR SETUP =================
sdr = RtlSdr()
sdr.sample_rate = 2.4e6
sdr.gain = 'auto'

# ================= RF DATABASE =================
RF_DATABASE = {
    "RED FM 93.5": 93500000,
    "AIR 100.1": 100100000,
    "AIR TRAFFIC": 122300000,
    "HAM 2m": 144000000,
    "WEATHER SAT": 137000000,
    "433 ISM": 433920000,
    "915 ISM": 915000000,
    "4G 900": 900000000,
    "4G 1800": 1800000000,
    "GPS L1": 1575000000,
}

# ================= LOAD DATABASE =================
DB_FILE = "fingerprints.json"

if os.path.exists(DB_FILE):
    with open(DB_FILE, "r") as f:
        fingerprint_db = json.load(f)
else:
    fingerprint_db = {}

# ================= FEATURE EXTRACTION =================
def extract_features(samples):
    fft = np.fft.fftshift(np.fft.fft(samples))
    power = 10 * np.log10(np.abs(fft)**2 + 1e-12)

    noise = np.median(power)
    peak = np.max(power)
    snr = peak - noise

    threshold = noise + 6
    bw_bins = np.sum(power > threshold)
    bandwidth = bw_bins * (sdr.sample_rate / len(samples))

    return peak, snr, bandwidth, power

# ================= IMPROVED FINGERPRINT =================
def generate_fingerprint(samples, snr, bw):
    # Normalize samples
    data = np.abs(samples[:4096])
    data = data / (np.max(data) + 1e-12)

    # Combine features + signal
    combined = str(round(snr,2)) + str(int(bw)) + str(np.mean(data))

    fp = hashlib.sha256((combined).encode() + data.tobytes()).hexdigest()
    return fp

# ================= CLASSIFIER =================
def classify(snr, bw):
    if snr < 5:
        return "NO SIGNAL"
    elif bw > 1e6:
        return "WIDEBAND (LTE/WIFI)"
    elif bw > 2e5:
        return "MEDIUM (DATA)"
    elif bw > 5e4:
        return "CONTROL (DRONE/FSK)"
    else:
        return "NARROW SIGNAL"

# ================= SAVE DATABASE =================
def save_db():
    with open(DB_FILE, "w") as f:
        json.dump(fingerprint_db, f, indent=2)

# ================= GUI =================
app = QtWidgets.QApplication([])
win = pg.GraphicsLayoutWidget(show=True, title="ION HARVEST RF INTEL")

plot = win.addPlot(title="Spectrum")
curve = plot.plot()

img = pg.ImageItem()
win.addItem(img)

waterfall = np.zeros((100, 2048))

# ================= SCANNER =================
def scan():
    global waterfall

    while True:
        for name, freq in RF_DATABASE.items():

            try:
                sdr.center_freq = freq
                time.sleep(0.05)

                samples = sdr.read_samples(128*1024)

                peak, snr, bw, power = extract_features(samples)

                signal_type = classify(snr, bw)

                fp = generate_fingerprint(samples, snr, bw)

                # ================= DATABASE MATCH =================
                if fp in fingerprint_db:
                    label = fingerprint_db[fp]["label"]
                    status = "KNOWN"
                else:
                    label = "UNKNOWN"
                    status = "NEW"

                    # Store new signal
                    fingerprint_db[fp] = {
                        "label": name,
                        "snr": round(snr,2),
                        "bandwidth": int(bw),
                        "last_seen": time.time()
                    }
                    save_db()

                # ================= ALERT =================
                if snr > 30:
                    print(f"⚠️ ALERT: {name} ({signal_type})")

                print(f"{name:18} | {snr:6.1f} dB | {signal_type:20} | {status}")

                # ================= VISUAL =================
                curve.setData(power)

                waterfall = np.roll(waterfall, -1, axis=0)
                waterfall[-1] = power[:2048]

                img.setImage(waterfall, autoLevels=True)

            except Exception as e:
                print("Error:", e)

        time.sleep(1)

# ================= RUN =================
t = threading.Thread(target=scan)
t.daemon = True
t.start()

app.exec_()

sdr.close()