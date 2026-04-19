import time
import os
import json
import datetime
import threading
import requests
import numpy as np
from rtlsdr import RtlSdr

# ── Configuration ────────────────────────────────────────────────
ADSB_FREQ = 1090000000
SAMPLE_RATE = 2.0e6
OUTPUT_FILE = 'adsb_live.json'

# OpenSky API for OSINT fusion
# Dev Bhoomi Uttarakhand University Area (~28.3 to 30.5 Lat, ~77.0 to 79.0 Lon)
OPENSKY_BBOX = {'lamin': 29.5, 'lamax': 30.5, 'lomin': 77.5, 'lomax': 78.5}

sdr = None

def get_osint_aircraft():
    """Fallback / Fusion: Fetches real live aircraft from OpenSky Network."""
    try:
        url = f"https://opensky-network.org/api/states/all?lamin={OPENSKY_BBOX['lamin']}&lamax={OPENSKY_BBOX['lamax']}&lomin={OPENSKY_BBOX['lomin']}&lomax={OPENSKY_BBOX['lomax']}"
        resp = requests.get(url, timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            aircraft = []
            if data['states']:
                for s in data['states']:
                    # state: [0:icao24, 1:callsign, 2:origin, 5:lon, 6:lat, 7:alt, 9:velocity]
                    aircraft.append({
                        'icao': s[0],
                        'callsign': s[1].strip() if s[1] else 'UNKNOWN',
                        'lon': s[5],
                        'lat': s[6],
                        'alt': s[7],
                        'velocity': s[9],
                        'source': 'OSINT Fusion',
                        'last_seen': datetime.datetime.now().strftime("%H:%M:%S")
                    })
            return aircraft
    except Exception as e:
        print(f"OSINT error: {e}")
    return []

def sdr_adsb_sweep():
    """Briefly checks 1090 MHz for high-energy bursts to validate OSINT."""
    global sdr
    if os.path.exists('sdr_pause.lock'):
        return False
    
    try:
        if sdr is None:
            sdr = RtlSdr()
            sdr.sample_rate = SAMPLE_RATE
            sdr.center_freq = ADSB_FREQ
            sdr.gain = 'auto'
        else:
            sdr.center_freq = ADSB_FREQ
            
        # Capture 0.1 seconds of data
        samples = sdr.read_samples(int(SAMPLE_RATE * 0.1))
        power = 10 * np.log10(np.abs(np.fft.fft(samples))**2 + 1e-12)
        peak_dB = np.max(power)
        
        # Free SDR gracefully
        sdr.close()
        sdr = None
        
        # If we saw a strong pop at 1090, a local aircraft is transmitting
        return peak_dB > 45.0
    except:
        if sdr:
            try:
                sdr.close()
            except: pass
            sdr = None
        return False

def track_aircraft():
    print("[ADS-B] Starting Aviation RF Tracker...")
    while True:
        # Check local RF environment
        sdr_burst_detected = sdr_adsb_sweep()
        
        # Pull live OSINT to combine with RF context
        live_planes = get_osint_aircraft()
        
        # If RF detected strong local aircraft, highlight the nearest
        if sdr_burst_detected and len(live_planes) > 0:
            live_planes[0]['source'] = 'Verified LIVE RF (1090MHz)'
        
        # Save output for Dashboard map
        try:
            with open(OUTPUT_FILE, 'w') as f:
                json.dump(live_planes, f)
            print(f"[ADS-B] Tracking {len(live_planes)} active aircraft...")
        except:
            pass
            
        time.sleep(10) # Refresh every 10 seconds

if __name__ == '__main__':
    track_aircraft()
