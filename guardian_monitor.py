import random
import time
import requests
import threading

# --- Guardian Layers Support ---

class KavachEngine:
    """LAYER 2: GPS + NavIC Integrity Logic"""
    def __init__(self):
        self.consensus_score = 100.0
        self.constellations = {
            "GPS": {"status": "OK", "sats": 8, "snr": 32},
            "GLONASS": {"status": "OK", "sats": 6, "snr": 28},
            "GALILEO": {"status": "OK", "sats": 4, "snr": 25},
            "NavIC": {"status": "OK", "sats": 7, "snr": 35}
        }

    def poll(self):
        # Simulated drift detection logic
        # In a real environment, this would poll the u-blox serial port
        drift = random.uniform(0, 5)
        if drift > 4.0:
            self.constellations["GPS"]["status"] = "WARN"
            self.consensus_score = 75.0
        else:
            self.constellations["GPS"]["status"] = "OK"
            self.consensus_score = 100.0
        return self.consensus_score, self.constellations

class SmritiEngine:
    """LAYER 3: EM Baseline Fingerprinting"""
    def __init__(self):
        self.baseline = [0, 0, 0] # X, Y, Z
        self.current = [0, 0, 0]
        self.deviation = 0.0
        self.calibration_done = False
        
    def poll(self):
        # Simulated magnetometer reading
        # Real hardware would use smbus/i2c to read HMC5883L
        self.current = [
            random.uniform(-0.5, 0.5),
            random.uniform(-0.5, 0.5),
            random.uniform(-0.5, 0.5)
        ]
        
        # Calculate Euclidean deviation from baseline (0,0,0)
        self.deviation = sum((a - b) ** 2 for a, b in zip(self.current, self.baseline)) ** 0.5
        return self.deviation, self.current

class GuardianMonitor:
    def __init__(self):
        self.kavach = KavachEngine()
        self.smriti = SmritiEngine()
        self.kp_index = 0
        self.health = {
            "cpu_temp": 42.0,
            "uptime_h": 0,
            "power_source": "Supercap Bank",
            "capacity": 98
        }
        self.start_time = time.time()
        self._lock = threading.Lock()
        
        # Start NOAA fetching thread
        self.weather_thread = threading.Thread(target=self._noaa_worker, daemon=True)
        self.weather_thread.start()

    def _noaa_worker(self):
        """Background thread to poll NOAA for Kp Index every 15 mins"""
        url = "https://services.swpc.noaa.gov/json/planetary_k_index_1m.json"
        while True:
            try:
                r = requests.get(url, timeout=10)
                if r.status_code == 200:
                    data = r.json()
                    # Get most recent entry
                    if data:
                        latest_kp = float(data[-1].get('kp_index', 0))
                        with self._lock:
                            self.kp_index = latest_kp
            except:
                pass
            time.sleep(900) # 15 mins

    def get_diagnostics(self):
        with self._lock:
            consensus, const = self.kavach.poll()
            mag_dev, axes = self.smriti.poll()
            
            uptime = (time.time() - self.start_time) / 3600
            self.health["uptime_h"] = round(uptime, 1)
            self.health["cpu_temp"] = 45.0 + random.uniform(-2, 2) # Simulated Pi temp

            return {
                "kavach": {
                    "consensus": consensus,
                    "constellations": const
                },
                "smriti": {
                    "deviation": round(mag_dev, 4),
                    "axes": axes
                },
                "space_weather": {
                    "kp_index": self.kp_index,
                    "status": "NORMAL" if self.kp_index < 4 else "STORM"
                },
                "health": self.health
            }

# GLOBAL INSTANCE
guardian = GuardianMonitor()

if __name__ == "__main__":
    # Self-test
    monitor = GuardianMonitor()
    time.sleep(1) # wait for NOAA thread to at least start
    print(monitor.get_diagnostics())
