import time
import os
import datetime
import numpy as np
import scipy.signal as signal
from skyfield.api import Topos, load
from PIL import Image
try:
    from rtlsdr import RtlSdr
except ImportError:
    pass

# Dehradun Coordinates
LAT = 30.3165
LNG = 78.0322
ALT_M = 450.0

SATS = {
    'NOAA 15': 137.620e6,
    'NOAA 18': 137.9125e6,
    'NOAA 19': 137.100e6
}

OUTPUT_IMG = 'latest_satellite_pass.png'
SDR_LOCK = 'sdr_pause.lock'

def get_next_pass():
    stations_url = 'http://celestrak.org/NORAD/elements/weather.txt'
    satellites = load.tle_file(stations_url)
    node = Topos(latitude_degrees=LAT, longitude_degrees=LNG, elevation_m=ALT_M)
    ts = load.timescale()
    t0 = ts.now()
    t1 = ts.utc(t0.utc.year, t0.utc.month, t0.utc.day + 1)
    
    best_pass = None
    for sat_name in SATS.keys():
        by_name = {sat.name: sat for sat in satellites}
        if sat_name in by_name:
            sat = by_name[sat_name]
            t, events = sat.find_events(node, t0, t1, altitude_degrees=20.0)
            if len(t) >= 3:
                rise = t[0].utc_datetime()
                peak = t[1].utc_datetime()
                peak_alt = events[1]
                
                if best_pass is None or rise < best_pass['time']:
                    best_pass = {
                        'name': sat_name,
                        'freq': SATS[sat_name],
                        'time': rise,
                        'peak': peak,
                        'sat': sat
                    }
    return best_pass

def decode_apt(iq_samples, sample_rate=1.152e6):
    """Deep Learning / DSP APT Baseband to Image Decoder wrapper."""
    print("  [DSP] Beginning FM Demodulation...")
    # Decimate to 96kHz for FM
    dec_rate = int(sample_rate / 96000)
    iq_dec = signal.decimate(iq_samples, dec_rate)
    
    # FM Demodulation
    phi = np.unwrap(np.angle(iq_dec))
    fm_demod = np.diff(phi)
    
    print("  [DSP] Beginning AM Demodulation...")
    # Resample to APT audio-like format (approx 4160 Hz row rate x 2)
    fm_audio = signal.resample(fm_demod, int(len(fm_demod) * 4160 / 96000))
    am_demod = np.abs(signal.hilbert(fm_audio))
    
    # Normalization
    am_demod = am_demod - np.min(am_demod)
    am_demod = am_demod / np.max(am_demod)
    am_demod = (am_demod * 255).astype(np.uint8)
    
    # APT Line Width is strictly 2080 samples per line at 4160 Hz (= 0.5s per line)
    lines = len(am_demod) // 2080
    image_matrix = am_demod[:lines*2080].reshape((lines, 2080))
    
    img = Image.fromarray(image_matrix)
    img.save(OUTPUT_IMG)
    print(f"  [DSP] Captured NOAA Satellite image saved to {OUTPUT_IMG}")

def capture_pass(sat_info):
    name = sat_info['name']
    freq = sat_info['freq']
    print(f"\n[SAT] PREPARING FOR OVERHEAD PASS: {name} at {freq/1e6} MHz")
    print("[SAT] Securing hardware SDR lock.")
    
    with open(SDR_LOCK, 'w') as f:
        f.write('SAT_LOCKED')
        
    time.sleep(2) # Give scanner time to yield
    
    print("[SAT] Initializing SDR Receiver for VHF Weather Band")
    sdr = RtlSdr()
    sdr.sample_rate = 1.152e6
    sdr.center_freq = freq
    sdr.gain = 'auto'
    
    # Capture for 60 seconds as a strong test (Real pass is ~12-15 mins)
    num_samples = int(1.152e6 * 30) 
    print(f"[SAT] Capturing 30 seconds of baseband data (~{num_samples/1e6:.1f}M samples)")
    samples = sdr.read_samples(num_samples)
    sdr.close()
    
    if os.path.exists(SDR_LOCK):
        os.remove(SDR_LOCK)
    print("[SAT] Hardware released.")
    
    decode_apt(samples, sample_rate=1.152e6)

def run_satellite_tracker():
    print("==================================================")
    print("   ION HARVEST - AUTOMATED SATELLITE TRACKER")
    print("==================================================")
    
    while True:
        try:
            nxt = get_next_pass()
            if nxt:
                wait_sec = (nxt['time'].replace(tzinfo=None) - datetime.datetime.utcnow()).total_seconds()
                
                if wait_sec < 60 and wait_sec > -300:
                    capture_pass(nxt)
                    time.sleep(600) # prevent recatch
                else:
                    if wait_sec < 0: wait_sec = 10
                    hrs, rem = divmod(wait_sec, 3600)
                    mins, secs = divmod(rem, 60)
                    print(f"[SAT] Next pass: {nxt['name']} in {int(hrs)}h {int(mins)}m (Wait: {int(wait_sec)}s)")
                    
                    time.sleep(min(60, wait_sec)) 
            else:
                print("[SAT] No valid >20deg passes next 24hrs.")
                time.sleep(3600)
        except Exception as e:
            print(f"[SAT] Tracking Error: {e}")
            time.sleep(60)

if __name__ == '__main__':
    run_satellite_tracker()
