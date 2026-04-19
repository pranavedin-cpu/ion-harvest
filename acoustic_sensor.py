import numpy as np
import scipy.signal as signal
try:
    import sounddevice as sd
except ImportError:
    sd = None
import time
import threading
from database_manager import SignalDB

# ================================================================
# RAKSHA-NETRA — Acoustic UAS Detection Module (Track 3 Fail-Safe)
# Detects drones via propeller hum (Fundamental + Harmonics)
# ================================================================

SAMPLE_RATE = 44100
FFT_SIZE = 4096
# Drone propeller fundamental freq is typically 150Hz - 600Hz
TARGET_FREQ_MIN = 150
TARGET_FREQ_MAX = 2000
THRESHOLD_RATIO = 5.0 # Peak to noise ratio for alert

class AcousticMonitor:
    def __init__(self):
        self.db = SignalDB()
        self.active = False
        self.alert_triggered = False
        self.thread = None

    def _callback(self, indata, frames, time_info, status):
        """Streaming callback for real-time FFT analysis"""
        if status:
            print(f"Audio Status: {status}")
        
        # 1. Take Magnus-weighted average if stereo
        if indata.shape[1] > 1:
            data = np.mean(indata, axis=1)
        else:
            data = indata[:, 0]
            
        # 2. Compute Magnitude Spectrum
        fft = np.abs(np.fft.rfft(data * np.hanning(len(data)), n=FFT_SIZE))
        freqs = np.fft.rfftfreq(FFT_SIZE, 1/SAMPLE_RATE)
        
        # 3. Focus on UAS hum range
        mask = (freqs >= TARGET_FREQ_MIN) & (freqs <= TARGET_FREQ_MAX)
        target_spectrum = fft[mask]
        
        if len(target_spectrum) > 0:
            peak_val = np.max(target_spectrum)
            noise_floor = np.mean(target_spectrum) + 1e-12
            
            # 4. Harmonic check (simplified peak ratio)
            if peak_val > (noise_floor * THRESHOLD_RATIO):
                self.alert_triggered = True
                # Log to DB as a potential silent threat
                self.db.log_alert(None, "ACOUSTIC_UAS", "SUSPICIOUS", 0.0)
            else:
                self.alert_triggered = False

    def start(self):
        if sd is None:
            print("(!) sounddevice not installed. Acoustic monitoring disabled.")
            return
            
        self.active = True
        self.thread = threading.Thread(target=self._run_stream, daemon=True)
        self.thread.start()
        print(" [ACOUSTIC] Listening for drone signatures...")

    def _run_stream(self):
        try:
            with sd.InputStream(callback=self._callback, channels=1, samplerate=SAMPLE_RATE):
                while self.active:
                    time.sleep(1)
        except Exception as e:
            print(f" [ACOUSTIC] Error in stream: {e}")
            self.active = False

    def stop(self):
        self.active = False
        if self.thread:
            self.thread.join()

if __name__ == "__main__":
    # Test Standalone
    monitor = AcousticMonitor()
    monitor.start()
    try:
        while True:
            if monitor.alert_triggered:
                print(">> [ALERT] UAS Acoustic Signature Detected!")
            time.sleep(0.5)
    except KeyboardInterrupt:
        monitor.stop()
