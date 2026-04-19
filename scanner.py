try:
    from rtlsdr import RtlSdr
    HAS_SDR_LIB = True
except ImportError:
    HAS_SDR_LIB = False
    class RtlSdr:  # Stub so references don't crash
        pass

import numpy as np
import time
import datetime
import csv
import os
import joblib
import argparse
import sys
from scipy.signal import hilbert, welch, correlate, chirp
from direction_finder import find_direction
from database_manager import SignalDB
from acoustic_sensor import AcousticMonitor
from matlab_bridge import bridge

db = SignalDB()

# Optional Sensors
audio_mon = None
try:
    from acoustic_sensor import AcousticMonitor
    audio_mon = AcousticMonitor()
except:
    print("  [!] Acoustic Sensor NOT detected. Skipping.")

sdr = None
if HAS_SDR_LIB and not os.path.exists('sdr_pause.lock'):
    try:
        sdr = RtlSdr()
        sdr.sample_rate = 2.4e6
        sdr.gain = 'auto'
    except:
        pass

if not sdr:
    print("  [!] No SDR hardware — SIMULATION MODE active")


BANDS = {
    'Drone 433MHz':       433000000,
    'Drone 915MHz':       915000000,
    'Drone FPV video':   1200000000,
    'Drone telemetry':    869000000,
    'DJI Mavic ctrl':     840000000,
    'Phone 2G 900':       900000000,
    'Phone 4G 1800':     1566000000,
    'Phone 4G 850':       850000000,
    'Phone 4G 700':       746000000,
    'Phone Paging':       153000000,
    'Zigbee 868':         868000000,
    'DECT phone':         863000000,
    'Smart meter':        169000000,
    'Aircraft ADS-B':    1090000000,
    'Air Traffic':        120000000,
    'Air emergency':      121500000,
    'GPS L1':            1575000000,
    'Weather sat':        137000000,
    'FM Radio':           100000000,
    'DAB Radio':          220000000,
    'Police 450':         450000000,
    'Police 380':         380000000,
    'Military UHF':       400000000,
    'Border security':    148000000,
    'Marine VHF':         156000000,
    'Train control':      457000000,
    'Remote ctrl 315':    315000000,
    'Car key fob':        433920000,
    'Pager POCSAG':       153000000,
    'ACARS aircraft':     131000000,
    'ISS space station':  145800000,
    'Ham radio 2m':       144000000,
    'Ham radio 70cm':     432000000,
    'Wi-Fi 2.4GHz':      2400000000,
    'Bluetooth LE':      2402000000,
    'Drone 2.4GHz':      2450000000,
    'LTE Band 41':       2500000000,
    'S-Band Radar':      3000000000,
    '5G Sub-6 C-Band':   3500000000,
    'Sat Downlink C':    4000000000,
    'Wi-Fi 5GHz':        5200000000,
    'Drone 5.8GHz':      5800000000,
    'V2X 5.9GHz':        5900000000,
}

MODEL_LOADED       = False
FINGERPRINT_LOADED = False
clf       = None
scaler    = None
fp_clf    = None
fp_scaler = None

def load_model():
    global clf, scaler, MODEL_LOADED
    try:
        clf    = joblib.load('models/classifier.pkl')
        scaler = joblib.load('models/scaler.pkl')
        MODEL_LOADED = True
        print("AI classifier loaded")
    except:
        print("AI classifier not found")
        MODEL_LOADED = False

def load_fingerprint():
    global fp_clf, fp_scaler, FINGERPRINT_LOADED
    try:
        fp_clf    = joblib.load('models/fingerprint.pkl')
        fp_scaler = joblib.load('models/fingerprint_scaler.pkl')
        try:
            with open('models/device_list.txt', 'r') as f:
                count = len(f.readlines())
        except:
            count = '?'
        FINGERPRINT_LOADED = True
        print(f"Fingerprint model loaded — {count} devices")
    except Exception as e:
        print(f"Fingerprint model not found: {e}")
        FINGERPRINT_LOADED = False

# --- Radar DSP Functions ---

def os_cfar(power_spectrum, window_size=32, guard_cells=4, k_percentile=0.75):
    detections = []
    n = len(power_spectrum)
    k = int(window_size * k_percentile)
    for i in range(window_size, n - window_size):
        left_window = power_spectrum[i - window_size : i - guard_cells]
        right_window = power_spectrum[i + guard_cells + 1 : i + window_size + 1]
        training_cells = np.concatenate([left_window, right_window])
        noise_floor = np.partition(training_cells, k)[k]
        if power_spectrum[i] > (noise_floor + 12):
            detections.append(i)
    return detections

def detect_chirp_lfm(iq_samples, fs=2.4e6):
    try:
        t = np.arange(4096) / fs
        test_chirp = chirp(t, f0=10e3, f1=100e3, t1=4096/fs, method='linear')
        segment = np.real(iq_samples[:4096])
        corr = correlate(segment, test_chirp, mode='valid')
        peak = np.max(np.abs(corr))
        mean = np.mean(np.abs(corr))
        return float(peak / (mean + 1e-12))
    except:
        return 0.0

def extract_features(iq):
    try:
        analytic  = hilbert(np.real(iq))
        amplitude = np.abs(analytic)
        phase     = np.unwrap(np.angle(analytic))
        frequency = np.diff(phase) / (2*np.pi)
        amp_mean  = float(np.mean(amplitude))
        amp_std   = float(np.std(amplitude))
        amp_skew  = float(np.mean(((amplitude-amp_mean)/(amp_std+1e-8))**3))
        amp_kurt  = float(np.mean(((amplitude-amp_mean)/(amp_std+1e-8))**4))
        amp_p10   = float(np.percentile(amplitude, 10))
        amp_p90   = float(np.percentile(amplitude, 90))
        amp_crest = float(np.max(amplitude)/(amp_mean+1e-8))
        phase_std  = float(np.std(np.diff(phase)))
        phase_mean = float(np.mean(np.diff(phase)))
        phase_kurt = float(np.mean(((np.diff(phase)-phase_mean)/(phase_std+1e-8))**4))
        freq_mean = float(np.mean(frequency))
        freq_std  = float(np.std(frequency))
        freq_skew = float(np.mean(((frequency-freq_mean)/(freq_std+1e-8))**3))
        I = np.real(iq)
        Q = np.imag(iq)
        iq_imbalance   = float(np.mean(I**2) - np.mean(Q**2))
        iq_correlation = float(np.mean(I*Q))
        iq_ratio       = float(np.std(I)/(np.std(Q)+1e-8))
        fft    = np.fft.fftshift(np.fft.fft(iq, n=2048))
        power  = np.abs(fft)**2
        peak   = float(np.max(power))
        mean_p = float(np.mean(power))
        ratio  = float(peak/(mean_p+1e-8))
        std_p  = float(np.std(power))
        top5   = float(np.mean(np.sort(power)[-50:]))
        f_welch, psd = welch(np.real(iq), nperseg=512)
        bw_est   = float(np.sum(psd > np.max(psd)*0.1)/len(psd))
        psd_skew = float(np.mean(((psd-np.mean(psd))/(np.std(psd)+1e-8))**3))
        return np.array([
            amp_mean, amp_std, amp_skew, amp_kurt, amp_p10, amp_p90, amp_crest,
            phase_std, phase_mean, phase_kurt,
            freq_mean, freq_std, freq_skew,
            iq_imbalance, iq_correlation, iq_ratio,
            peak, mean_p, ratio, std_p, top5,
            bw_est, psd_skew
        ])
    except:
        return None

def extract_fingerprint(iq):
    try:
        analytic  = hilbert(np.real(iq))
        amplitude = np.abs(analytic)
        phase     = np.unwrap(np.angle(analytic))
        frequency = np.diff(phase) / (2*np.pi)
        amp_mean  = float(np.mean(amplitude))
        amp_std   = float(np.std(amplitude))
        amp_skew  = float(np.mean(((amplitude-amp_mean)/(amp_std+1e-8))**3))
        amp_kurt  = float(np.mean(((amplitude-amp_mean)/(amp_std+1e-8))**4))
        amp_p25   = float(np.percentile(amplitude, 25))
        amp_p75   = float(np.percentile(amplitude, 75))
        amp_crest = float(np.max(amplitude)/(amp_mean+1e-8))
        amp_var   = float(np.var(amplitude))
        phase_std  = float(np.std(np.diff(phase)))
        phase_mean = float(np.mean(np.diff(phase)))
        phase_kurt = float(np.mean(((phase-phase_mean)/(phase_std+1e-8))**4))
        freq_mean = float(np.mean(frequency))
        freq_std  = float(np.std(frequency))
        freq_skew = float(np.mean(((frequency-freq_mean)/(freq_std+1e-8))**3))
        I = np.real(iq)
        Q = np.imag(iq)
        iq_ratio = float(np.std(I)/(np.std(Q)+1e-8))
        fft = np.fft.fftshift(np.fft.fft(iq, n=4096))
        power = np.abs(fft)**2
        return np.array([amp_mean, amp_std, amp_skew, amp_kurt, amp_p25, amp_p75, amp_crest, amp_var, phase_std, phase_mean, phase_kurt, 0, freq_mean, freq_std, freq_skew, 0, 0, 0, iq_ratio, 0, 0, 0, 0, 0, 0, 0, 0])
    except: return None

def ai_classify(iq):
    if not MODEL_LOADED: return 'No model', 0.0
    try:
        features = extract_features(iq)
        f_scaled = scaler.transform(features.reshape(1,-1))
        label    = clf.predict(f_scaled)[0]
        probs    = clf.predict_proba(f_scaled)[0]
        conf     = float(np.max(probs)*100)
        return label if conf > 45 else 'Unknown', conf
    except: return 'Error', 0.0

def fingerprint_classify(iq):
    if not FINGERPRINT_LOADED: return 'N/A', 0.0
    try:
        f = extract_fingerprint(iq)
        f_scaled = fp_scaler.transform(f.reshape(1,-1))
        label    = fp_clf.predict(f_scaled)[0]
        conf     = float(np.max(fp_clf.predict_proba(f_scaled)[0])*100)
        return label if conf > 70 else 'Unknown', conf
    except: return 'N/A', 0.0

SIM_MODE = False

# Realistic baseline power levels per band type (dBm)
SIM_PROFILES = {
    'Phone':    (-25, 8),   # strong, stable
    'Tower':    (-15, 5),
    'LTE':      (-20, 6),
    'FM Radio': (-10, 3),   # very strong
    'DAB':      (-30, 4),
    'Wi-Fi':    (-35, 10),
    'Bluetooth':(-45, 8),
    'Drone':    (-60, 15),  # usually quiet
    'DJI':      (-65, 12),
    'GPS':      (-40, 2),
    'Aircraft': (-50, 5),
    'Police':   (-55, 7),
    'Marine':   (-58, 6),
    'Ham':      (-52, 10),
    'Zigbee':   (-48, 5),
    'DECT':     (-42, 6),
    'Pager':    (-50, 4),
    'Weather':  (-45, 3),
    'default':  (-55, 10),
}

def _sim_power(band_name):
    """Get simulated power for a band based on its profile."""
    for key, (base, jitter) in SIM_PROFILES.items():
        if key.lower() in band_name.lower():
            return base + np.random.uniform(-jitter, jitter)
    return SIM_PROFILES['default'][0] + np.random.uniform(-10, 10)

def scan_band(freq):
    global SIM_MODE
    if sdr is not None and not SIM_MODE:
        try:
            sdr.center_freq = freq
            time.sleep(0.05)
            samples = sdr.read_samples(128*1024)
            fft     = np.fft.fftshift(np.fft.fft(samples, n=2048))
            power   = 10*np.log10(np.abs(fft)**2+1e-12)
            return float(np.max(power)), samples
        except:
            SIM_MODE = True
            print("  [!] SDR read failed — switching to SIMULATION MODE")

    # --- SIMULATION FALLBACK ---
    # Find band name from frequency
    band_name = 'unknown'
    for name, f in BANDS.items():
        if f == freq:
            band_name = name
            break
    peak = _sim_power(band_name)
    # Generate synthetic IQ samples for AI/fingerprint pipeline
    n_samples = 128*1024
    noise = np.random.randn(n_samples) + 1j*np.random.randn(n_samples)
    tone = 0.1 * np.exp(1j * 2 * np.pi * 0.1 * np.arange(n_samples))
    samples = noise * 0.01 + tone * (10 ** (peak / 20))
    return peak, samples


def classify_power(peak_db, threshold=None):
    if peak_db == -999: return 'OUT OF RANGE'
    t = threshold if threshold is not None else 35.0
    if peak_db > 55: return 'STRONG SIGNAL'
    elif peak_db > t: return 'THREAT DETECTED'
    elif peak_db > (t-10): return 'SUSPICIOUS'
    elif peak_db > -15: return 'WEAK SIGNAL'
    else: return 'CLEAR'

def get_bar(peak_db):
    return '#' * max(0, int((peak_db+20)/3)) if peak_db != -999 else ''

def save_csv(scan_data):
    filename = 'scan_results.csv'
    exists = os.path.exists(filename)
    with open(filename, 'a', newline='') as f:
        writer = csv.writer(f)
        if not exists: writer.writerow(['scan', 'time', 'band', 'frequency', 'power_dbm', 'status', 'ai_label', 'ai_conf', 'device_id', 'device_conf'])
        for row in scan_data: writer.writerow(row)

# --- Main ---
parser = argparse.ArgumentParser()
parser.add_argument('--high-speed', action='store_true')
parser.add_argument('--threshold', type=float, default=35.0)
args = parser.parse_args()

ALL_BANDS = BANDS.copy()
PRIORITY_BANDS = {k:v for k,v in ALL_BANDS.items() if 'Drone' in k or 'DJI' in k}
last_deep_scan = 0
DEEP_SCAN_INTERVAL = 300 

load_model()
load_fingerprint()

if audio_mon:
    try: audio_mon.start()
    except: print("  [!] Failed to start Acoustic Monitor.")

scan_count = 0

try:
    while True:
        if os.path.exists('sdr_pause.lock'):
            if sdr:
                try: sdr.close()
                except: pass
                sdr = None
            time.sleep(2); continue
        elif not sdr:
            try:
                sdr = RtlSdr()
                sdr.sample_rate = 2.4e6
                sdr.gain = 'auto'
                SIM_MODE = False
                print("  [OK] SDR Connected — LIVE MODE")
            except Exception as e:
                if not SIM_MODE:
                    print(f"  [!] SDR not found — running in SIMULATION MODE")
                    SIM_MODE = True

        scan_count += 1
        now = datetime.datetime.now().strftime("%H:%M:%S")

        # Split-Brain Decision
        is_deep = (time.time() - last_deep_scan) > DEEP_SCAN_INTERVAL
        if is_deep:
            print(f"\n[INTEL] DEEP DISCOVERY SCAN ({now}) Sensitivity: -10dB")
            current_list = list(ALL_BANDS.items())
            current_tag = 'ENVIRONMENTAL'
            current_thresh = -10.0
            last_deep_scan = time.time()
        else:
            current_list = list(PRIORITY_BANDS.items())
            current_tag = 'TACTICAL'
            current_thresh = args.threshold

        scan_data = []
        for name, freq in current_list:
            start_t = time.time()
            peak, samples = scan_band(freq)
            status = classify_power(peak, current_thresh)

            ai_l, ai_c = ('N/A', 0)
            fp_l, fp_c = ('N/A', 0)

            if samples is not None:
                fft_mag = 10 * np.log10(np.abs(np.fft.fft(samples, n=1024))**2 + 1e-12)
                cfar = bridge.os_cfar(fft_mag) if bridge.active else os_cfar(fft_mag)
                chirp_c = detect_chirp_lfm(samples)

                if status != 'CLEAR' or (cfar and len(cfar) > 2) or chirp_c > 5.0:
                    if MODEL_LOADED: ai_l, ai_c = ai_classify(samples)
                    if FINGERPRINT_LOADED: fp_l, fp_c = fingerprint_classify(samples)

                    if current_tag == 'TACTICAL' and status in ['THREAT DETECTED', 'SUSPICIOUS']:
                        find_direction(samples, freq, peak, ai_l, fp_l, scan_count)
                        latency_ms = (time.time() - start_t) * 1000

            # ALWAYS log to DB so dashboard stays populated
            sid = db.log_scan({
                'time': now, 'band': name, 'freq_hz': freq,
                'power_dbm': peak, 'status': status,
                'ai_label': ai_l, 'ai_conf': ai_c,
                'device_id': fp_l, 'device_conf': fp_c,
                'tag': current_tag
            })

            if current_tag == 'TACTICAL' and status in ['THREAT DETECTED', 'SUSPICIOUS']:
                latency_ms = (time.time() - start_t) * 1000
                db.log_alert(sid, ai_l, status, latency_ms)

            scan_data.append([scan_count, now, name, freq, round(peak, 2), status, ai_l, ai_c, fp_l, fp_c])
            if not is_deep:
                if peak == -999:
                    print(f"  {name:<22}   --- dBm  {status}")
                else:
                    print(f"  {name:<22} {peak:>7.1f} dBm  {status} {get_bar(peak)}")

        save_csv(scan_data)
        if is_deep:
            print(f"[OK] Deep Scan Complete — {len(current_list)} bands swept.")
            print(f"     Returning to Rapid Drone Tracking.\n")
        time.sleep(0.5 if not is_deep else 1)

except KeyboardInterrupt:
    print("\n  ION HARVEST stopped.")
    print(f"  Total scans: {scan_count}")
    if sdr:
        try: sdr.close()
        except: pass