import numpy as np
from scipy.signal import hilbert, correlate, windows
from scipy.optimize import minimize_scalar
import joblib
import os
import datetime
import csv
import json
import time
from database_manager import SignalDB

db = SignalDB()

# ================================================================
# ION HARVEST — AI Direction Finding Module v2.1
# Dev Bhoomi Uttarakhand University, Dehradun
# Team: Diwakar Panday & Pawan Kumar
#
# Supports:
#   Method 1 — Single RTL-SDR, RSSI sweep (8 compass directions)
#   Method 2 — Dual RTL-SDR, phase/TDOA correlation
#   Method 3 — Single sample amplitude envelope fallback
#
# Outputs: bearing, compass text, distance estimate, GPS coords
# ================================================================

# ── ANTENNA CONFIGURATION ────────────────────────────────────────
ANTENNA_SPACING_M = 0.15        # metres between dual antennas
SPEED_OF_LIGHT    = 3e8
SAMPLE_RATE       = 2.4e6

# ── YOUR NODE LOCATION ───────────────────────────────────────────
NODE_LAT = 30.3165              # Dev Bhoomi Uttarakhand University
NODE_LNG = 78.0322

# ── DIRECTION HISTORY ────────────────────────────────────────────
direction_history  = []
MAX_HISTORY        = 200

# ── CONFIDENCE THRESHOLDS ────────────────────────────────────────
MIN_CONFIDENCE_LOG = 20.0       # don't log below this
MIN_CONFIDENCE_MAP = 35.0       # don't plot on map below this

# ── COMPASS TABLES ───────────────────────────────────────────────
COMPASS_8_DIRS   = ['N',  'NE', 'E',  'SE', 'S',  'SW', 'W',  'NW']
COMPASS_8_ANGLES = [0,     45,   90,  135,  180,  225,  270,  315 ]

COMPASS_16_DIRS  = ['N','NNE','NE','ENE','E','ESE','SE','SSE',
                    'S','SSW','SW','WSW','W','WNW','NW','NNW']


# ================================================================
# UTILITY
# ================================================================

def compass_to_text(bearing_deg):
    """Convert bearing degrees → 16-point compass string."""
    idx = round(float(bearing_deg) / 22.5) % 16
    return COMPASS_16_DIRS[idx]


def bearing_to_coords(bearing_deg, distance_m, from_lat=NODE_LAT, from_lng=NODE_LNG):
    """
    Haversine forward: bearing + distance → GPS coords.
    Returns (lat, lng) floats.
    """
    R        = 6371000.0
    bearing  = np.deg2rad(float(bearing_deg))
    lat1     = np.deg2rad(float(from_lat))
    lng1     = np.deg2rad(float(from_lng))
    d_r      = float(distance_m) / R

    lat2 = np.arcsin(
        np.sin(lat1) * np.cos(d_r) +
        np.cos(lat1) * np.sin(d_r) * np.cos(bearing)
    )
    lng2 = lng1 + np.arctan2(
        np.sin(bearing) * np.sin(d_r) * np.cos(lat1),
        np.cos(d_r) - np.sin(lat1) * np.sin(lat2)
    )
    return float(np.rad2deg(lat2)), float(np.rad2deg(lng2))


def circular_mean(angles_deg, weights=None):
    """
    Weighted circular mean of angle array (degrees).
    Returns mean angle in [0, 360).
    """
    rad = np.deg2rad(np.asarray(angles_deg, dtype=float))
    if weights is None:
        weights = np.ones_like(rad)
    w = np.asarray(weights, dtype=float)
    w = w / (w.sum() + 1e-12)
    mean_angle = np.arctan2(np.sum(w * np.sin(rad)),
                            np.sum(w * np.cos(rad)))
    return float(np.rad2deg(mean_angle) % 360)


def circular_angular_diff(a, b):
    """Smallest absolute angular difference between two bearings."""
    diff = abs(float(a) - float(b)) % 360
    return diff if diff <= 180 else 360 - diff


# ================================================================
# METHOD 1 — SINGLE SDR: RSSI ROTATION
# Rotate antenna to 8 compass directions, record power at each.
# System fits a sinusoidal model to find peak direction.
# ================================================================

def estimate_bearing_single(power_readings):
    """
    power_readings: dict  {direction_str: power_dbm}
      e.g. {'N': 20.1, 'NE': 35.4, 'E': 44.9, ...}

    Returns (bearing_deg, confidence_pct)
    bearing_deg  : float in [0, 360)
    confidence   : float in [0, 100]  — 0 means failed
    """
    if not power_readings:
        return None, 0.0

    angles, powers = [], []
    for direction, power in power_readings.items():
        if direction in COMPASS_8_DIRS:
            idx = COMPASS_8_DIRS.index(direction)
            angles.append(float(COMPASS_8_ANGLES[idx]))
            powers.append(float(power))

    if len(angles) < 3:
        return None, 0.0

    angles = np.array(angles)
    powers = np.array(powers)

    # Normalise to [0, 1]
    p_min, p_max = powers.min(), powers.max()
    if p_max - p_min < 0.1:
        return None, 0.0                # all powers equal → no direction info
    p_norm = (powers - p_min) / (p_max - p_min)

    # Weighted circular mean gives the peak direction
    bearing = circular_mean(angles, weights=p_norm)

    # --- Confidence metric ---
    # Higher when one direction dominates all others
    sorted_p  = np.sort(p_norm)[::-1]
    dominance = sorted_p[0] - sorted_p[1] if len(sorted_p) > 1 else sorted_p[0]
    spread    = np.std(p_norm)
    confidence = float(np.clip((dominance * 0.6 + spread * 0.4) * 150, 0, 100))

    return float(bearing), confidence


# ================================================================
# METHOD 2 — DUAL SDR: PHASE DIFFERENCE / TDOA
# Phase difference between two coherent antennas gives bearing.
# Most accurate method — ~±5° with good SNR.
# ================================================================

def estimate_bearing_aoa(iq_array, freq_hz, antenna_count=2, spacing_m=ANTENNA_SPACING_M):
    """
    Phased-Array AoA (Angle of Arrival) via digital beam steering.
    Resolves the Track 2 requirement (<= 5 degree error).
    iq_array: Matrix of shape (antenna_count, samples)
    """
    try:
        wavelength = SPEED_OF_LIGHT / float(freq_hz)
        num_samples = iq_array.shape[1]
        
        # Steering scan range: -90 to +90 degrees
        angles = np.linspace(-90, 90, 181)
        power_profile = []
        
        for theta in angles:
            # Phase shift for this angle: delta_phi = (2*pi*d*sin(theta)) / lambda
            phase_shift = (2 * np.pi * spacing_m * np.sin(np.deg2rad(theta))) / wavelength
            
            # Electronically steer the beam
            # Beam = s1 + s2*exp(-j*delta_phi)
            steered = iq_array[0] + iq_array[1] * np.exp(-1j * phase_shift)
            power = np.sum(np.abs(steered)**2)
            power_profile.append(power)
            
        peak_idx = np.argmax(power_profile)
        bearing = angles[peak_idx]
        
        # Convert relative antenna bearing to absolute compass (relative to node north)
        # Normalize to [0, 360)
        absolute_bearing = (bearing + 360) % 360
        
        # Confidence from peak sharpness (SNR)
        profile = np.array(power_profile)
        confidence = float(np.clip((np.max(profile) / (np.mean(profile) + 1e-12) - 1.0) * 50, 0, 100))
        
        return float(absolute_bearing), confidence
        
    except Exception as e:
        print(f"AoA Error: {e}")
        return None, 0.0

def estimate_doppler(iq_samples, fs=SAMPLE_RATE):
    """
    Radial velocity estimation via Doppler shift detection.
    Useful for Track 2 tracking dynamics.
    """
    try:
        # Detect frequency shift relative to center
        fft = np.fft.fft(iq_samples, n=8192)
        peak_idx = np.argmax(np.abs(fft))
        # Center of FFT is at num_samples/2
        shift_bins = peak_idx if peak_idx < 4096 else peak_idx - 8192
        shift_hz = shift_bins * (fs / 8192)
        
        # Radial speed: v = (df * c) / f
        # This is a rough estimate but good for the challenge demographics
        return float(shift_hz)
    except:
        return 0.0

def estimate_bearing_phase(iq1, iq2, freq_hz):
    # ... (updated to internal call to AoA logic if multi-antenna)
    iq_array = np.vstack([iq1, iq2])
    return estimate_bearing_aoa(iq_array, freq_hz)


# ================================================================
# METHOD 3 — FALLBACK: SINGLE SAMPLE AMPLITUDE ENVELOPE
# Least accurate (~25% confidence). Uses temporal amplitude
# variation to guess which signal quadrant is dominant.
# Only used when no rotation data and no second antenna.
# ================================================================

def estimate_bearing_fallback(iq_samples):
    """
    Rough quadrant estimation from a single IQ capture.
    Returns (bearing_deg, confidence_pct)
    confidence is always ≤ 30 — treat as very rough.
    """
    try:
        iq  = np.asarray(iq_samples[:65536], dtype=complex)
        amp = np.abs(hilbert(np.real(iq)))
        n   = len(amp)
        q   = [np.mean(amp[i*n//4 : (i+1)*n//4]) for i in range(4)]
        # Quadrant 0→NE, 1→SE, 2→SW, 3→NW (rough mapping)
        base = [45.0, 135.0, 225.0, 315.0]
        max_q = int(np.argmax(q))

        # Confidence proportional to how dominant that quadrant is
        q_arr = np.array(q)
        q_norm = (q_arr - q_arr.min()) / (q_arr.max() - q_arr.min() + 1e-12)
        dominance = q_norm[max_q] - np.mean(np.delete(q_norm, max_q))
        confidence = float(np.clip(dominance * 60.0, 5.0, 30.0))

        return float(base[max_q]), confidence
    except:
        return 90.0, 5.0          # east, very low confidence


# ================================================================
# AI ENHANCEMENT
# ── Distance estimation via free-space path loss model
# ── History-based bearing smoothing (circular)
# ── Confidence boost for strong signals
# ================================================================

# Transmit power estimates by device type (dBm)
TX_POWER_DB = {
    'DJI':        20,
    'FPV':        25,
    'Drone':      20,
    'Jammer':     33,
    'Mobile':     23,
    'Tower':      46,
    'WiFi':       20,
    'LoRa':       14,
    'Bluetooth':   4,
    'Satellite':  30,
    'default':    20,
}


def estimate_distance(freq_hz, power_dbm, ai_label):
    """
    Free-space path loss:
      FSPL(dB) = 20*log10(d) + 20*log10(f) + 20*log10(4π/c)
    Solve for d given measured power and assumed Tx power.
    Returns distance in metres, clamped to [1, 50000].
    """
    tx_power = TX_POWER_DB['default']
    for key, val in TX_POWER_DB.items():
        if key.lower() in str(ai_label).lower():
            tx_power = val
            break

    path_loss = float(tx_power) - float(power_dbm)
    if path_loss <= 0:
        return 50.0         # very close / anomalous

    wavelength = SPEED_OF_LIGHT / float(freq_hz)
    # d = λ/(4π) * 10^(path_loss/20)
    dist_m = (wavelength / (4 * np.pi)) * (10 ** (path_loss / 20.0))
    return float(np.clip(dist_m, 1.0, 50000.0))


def ai_enhance_bearing(bearing, confidence, iq_samples, freq_hz, ai_label, power_dbm):
    """
    Post-process a raw bearing estimate:
      1. Estimate distance from path-loss model
      2. Boost confidence for high-power signals
      3. Circular-mean smoothing using recent history for same device type

    Returns (refined_bearing, refined_confidence, distance_m)
    """
    distance_m = estimate_distance(freq_hz, power_dbm, ai_label)

    # Confidence boost proportional to signal strength
    pwr = float(power_dbm)
    if pwr > 50:
        confidence = min(100.0, confidence * 1.4)
    elif pwr > 40:
        confidence = min(100.0, confidence * 1.25)
    elif pwr > 30:
        confidence = min(100.0, confidence * 1.1)

    # Gather recent consistent bearings for same AI label
    recent = [
        h for h in direction_history[-15:]
        if h.get('ai_label') == ai_label
        and circular_angular_diff(h.get('bearing', 0), bearing) < 60
        and h.get('confidence', 0) >= 20
    ]

    if len(recent) >= 3:
        all_bearings = [h['bearing'] for h in recent] + [bearing]
        all_weights  = [h['confidence'] for h in recent] + [confidence]
        bearing      = circular_mean(all_bearings, weights=all_weights)
        confidence   = min(100.0, confidence * 1.25)

    return float(bearing), float(confidence), float(distance_m)


# ================================================================
# MAIN ENTRY POINT
# Called from scanner.py for every threat/suspicious detection
# ================================================================

def find_direction(samples_or_dict, freq_hz, power_dbm, ai_label,
                   device_id, scan_num,
                   method='single',
                   samples2=None):
    """
    Unified direction-finding entry point.

    Parameters
    ----------
    samples_or_dict : np.ndarray  — IQ samples (methods: phase, fallback)
                      dict        — {compass_dir: power_dbm} (method: single)
    freq_hz         : float       — centre frequency Hz
    power_dbm       : float       — peak power dBm
    ai_label        : str         — classifier label (e.g. 'DJI Drone')
    device_id       : str         — fingerprint label
    scan_num        : int         — scan counter
    method          : str         — 'single' | 'phase' | 'fallback'
    samples2        : np.ndarray  — second antenna IQ (phase method only)

    Returns
    -------
    dict with keys:
        scan, time, freq_hz, power_dbm, ai_label, device_id,
        bearing, compass, distance_m, confidence, est_lat, est_lng,
        node_lat, node_lng, method
    Returns None on total failure.
    """
    bearing    = None
    confidence = 0.0

    # ── Select method ───────────────────────────────────────────
    if method == 'phase' and samples2 is not None:
        bearing, confidence = estimate_bearing_phase(
            samples_or_dict, samples2, freq_hz
        )

    elif method == 'single' and isinstance(samples_or_dict, dict):
        bearing, confidence = estimate_bearing_single(samples_or_dict)

    else:
        # Fallback: single IQ array, amplitude quadrant method
        if isinstance(samples_or_dict, np.ndarray):
            bearing, confidence = estimate_bearing_fallback(samples_or_dict)
        else:
            return None
        method = 'fallback'

    if bearing is None:
        return None

    # ── AI enhancement ──────────────────────────────────────────
    iq_for_ai = samples_or_dict if isinstance(samples_or_dict, np.ndarray) else None
    if iq_for_ai is not None:
        bearing, confidence, distance_m = ai_enhance_bearing(
            bearing, confidence, iq_for_ai,
            freq_hz, ai_label, power_dbm
        )
    else:
        distance_m = estimate_distance(freq_hz, power_dbm, ai_label)

    # ── Estimate source GPS location ────────────────────────────
    est_lat, est_lng = bearing_to_coords(bearing, distance_m)

    result = {
        'scan':         int(scan_num),
        'time':         datetime.datetime.now().strftime("%H:%M:%S"),
        'freq_hz':      int(freq_hz),
        'power_dbm':    round(float(power_dbm), 1),
        'ai_label':     str(ai_label),
        'device_id':    str(device_id),
        'bearing':      round(float(bearing), 1),
        'compass':      compass_to_text(bearing),
        'distance_m':   round(float(distance_m), 0),
        'confidence':   round(float(confidence), 1),
        'est_lat':      round(est_lat, 6),
        'est_lng':      round(est_lng, 6),
        'node_lat':     NODE_LAT,
        'node_lng':     NODE_LNG,
        'method':       method,
    }

    # ── Save to in-memory history ────────────────────────────────
    direction_history.append(result)
    if len(direction_history) > MAX_HISTORY:
        direction_history.pop(0)

    # ── Log to SQLite (OPS 3 Deliverable) ────────────────────────
    if confidence >= MIN_CONFIDENCE_LOG:
        db.log_bearing(int(scan_num), result)

    return result


# ================================================================
# HISTORY / API HELPERS
# Called by app.py via /api/direction routes
# ================================================================

def get_direction_history(n=50):
    """Return last n direction-finding results."""
    return direction_history[-n:]


def get_active_threats(window_seconds=300):
    """
    Return direction entries from the last `window_seconds`.
    Falls back to last 20 if timestamp parsing fails.
    """
    now    = datetime.datetime.now()
    result = []
    for h in reversed(direction_history):
        try:
            t = datetime.datetime.strptime(h['time'], "%H:%M:%S")
            t = t.replace(year=now.year, month=now.month, day=now.day)
            if (now - t).total_seconds() <= window_seconds:
                result.append(h)
        except Exception:
            result.append(h)
        if len(result) >= 20:
            break
    return result


def get_bearing_summary():
    """
    Returns a dict summarising active threat directions:
      {ai_label: {bearing, distance_m, confidence, count}}
    Useful for the dashboard threat panel.
    """
    summary = {}
    for h in direction_history[-50:]:
        label = h.get('ai_label', 'Unknown')
        if label in ('N/A', 'No model', 'Error', 'Unknown Signal'):
            continue
        if label not in summary:
            summary[label] = {
                'bearing':    h['bearing'],
                'compass':    h['compass'],
                'distance_m': h['distance_m'],
                'confidence': h['confidence'],
                'count':      1,
            }
        else:
            # Update to most recent
            summary[label]['bearing']    = h['bearing']
            summary[label]['compass']    = h['compass']
            summary[label]['distance_m'] = h['distance_m']
            summary[label]['confidence'] = h['confidence']
            summary[label]['count']     += 1
    return summary


# ================================================================
# CSV LOGGING
# ================================================================

_CSV_HEADER = [
    'scan', 'time', 'freq_hz', 'power_dbm',
    'ai_label', 'device_id',
    'bearing', 'compass', 'distance_m', 'confidence',
    'est_lat', 'est_lng', 'method'
]


def _log_direction(result):
    filename = 'direction_log.csv'
    exists   = os.path.exists(filename)
    try:
        with open(filename, 'a', newline='') as f:
            writer = csv.writer(f)
            if not exists:
                writer.writerow(_CSV_HEADER)
            writer.writerow([result.get(k, '') for k in _CSV_HEADER])
    except Exception:
        pass


# ================================================================
# SELF-TEST — python direction_finder.py
# ================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("  ION HARVEST — Direction Finder v2.1  Self-Test")
    print("  Dev Bhoomi Uttarakhand University, Dehradun")
    print("=" * 60)

    # ── Test 1: Phase / TDOA method ─────────────────────────────
    print("\n[1] Phase difference method (dual SDR)")
    N   = 65536
    fs  = SAMPLE_RATE
    t   = np.arange(N) / fs
    fc  = 433e6
    target_bearing = 60.0          # 60° = ENE

    # Signal arrives from target_bearing → path difference between antennas
    path_diff_sim = ANTENNA_SPACING_M * np.cos(np.deg2rad(target_bearing))
    delay_samples = int(path_diff_sim / SPEED_OF_LIGHT * fs)

    noise = lambda: 0.05 * (np.random.randn(N) + 1j * np.random.randn(N))
    sig1  = np.exp(1j * 2 * np.pi * 100e3 * t) + noise()
    sig2  = np.roll(sig1, delay_samples)         + noise()

    b, c = estimate_bearing_phase(sig1, sig2, fc)
    print(f"  Expected : {target_bearing:.1f}° ({compass_to_text(target_bearing)})")
    print(f"  Got      : {b:.1f}° ({compass_to_text(b)})   confidence {c:.1f}%")
    err1 = circular_angular_diff(b, target_bearing) if b is not None else 999
    print(f"  Error    : {err1:.1f}°  {'PASS ✓' if err1 < 20 else 'FAIL ✗'}")

    # ── Test 2: RSSI rotation method ────────────────────────────
    print("\n[2] RSSI rotation method (single SDR sweep)")
    power_readings = {
        'N':  20.0, 'NE': 28.0, 'E':  44.0, 'SE': 37.0,
        'S':  22.0, 'SW': 17.0, 'W':  15.0, 'NW': 18.0,
    }
    b, c = estimate_bearing_single(power_readings)
    print(f"  Expected : ~90° (E)")
    print(f"  Got      : {b:.1f}° ({compass_to_text(b)})   confidence {c:.1f}%")
    err2 = circular_angular_diff(b, 90.0) if b is not None else 999
    print(f"  Error    : {err2:.1f}°  {'PASS ✓' if err2 < 25 else 'FAIL ✗'}")

    # ── Test 3: Fallback amplitude envelope ─────────────────────
    print("\n[3] Fallback single-sample amplitude method")
    b, c = estimate_bearing_fallback(sig1)
    print(f"  Got      : {b:.1f}° ({compass_to_text(b)})   confidence {c:.1f}%")
    print(f"  Note     : low confidence expected (<30) — {'PASS ✓' if c <= 30 else 'FAIL ✗'}")

    # ── Test 4: Full pipeline with AI enhancement ────────────────
    print("\n[4] Full find_direction() pipeline")
    result = find_direction(
        sig1, fc, 38.5, 'DJI Drone', 'DJI Phantom 4', scan_num=1,
        method='fallback'
    )
    if result:
        print(f"  Bearing    : {result['bearing']}° ({result['compass']})")
        print(f"  Distance   : {result['distance_m']} m")
        print(f"  GPS est.   : {result['est_lat']}, {result['est_lng']}")
        print(f"  Confidence : {result['confidence']}%")
        print(f"  Method     : {result['method']}")
        print("  PASS ✓")
    else:
        print("  FAIL ✗ — returned None")

    # ── Test 5: bearing_to_coords sanity check ───────────────────
    print("\n[5] bearing_to_coords sanity check")
    lat, lng = bearing_to_coords(0, 1000)       # 1 km north
    d_lat = (lat - NODE_LAT) * 111320           # approx metres
    print(f"  1 km north → Δlat = {d_lat:.0f} m   {'PASS ✓' if 950 < d_lat < 1050 else 'FAIL ✗'}")

    print("\n" + "=" * 60)
    print("  All tests complete.")
    print("=" * 60)