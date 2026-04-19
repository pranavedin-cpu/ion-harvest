import numpy as np
import os

try:
    import matlab.engine
    MATLAB_AVAILABLE = True
except ImportError:
    MATLAB_AVAILABLE = False

class MATLABBridge:
    _instance = None
    _engine = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(MATLABBridge, cls).__new__(cls)
        return cls._instance

    def __init__(self):
        self.active = False
        if MATLAB_AVAILABLE and self._engine is None:
            self.start_engine()

    def start_engine(self):
        """Starts the MATLAB engine in a background process."""
        if not MATLAB_AVAILABLE:
            print("  [!] MATLAB Engine API for Python not installed.")
            print("      Run: pip install matlabengine")
            return

        try:
            print("  [~] Starting MATLAB Engine (RAKSHA-NETRA DSP)...")
            self._engine = matlab.engine.start_matlab()
            # Add the current directory to MATLAB path to find .m files
            self._engine.addpath(os.getcwd(), nargout=0)
            self.active = True
            print("  [OK] MATLAB Engine Active - Industrial DSP Mode Enabled")
        except Exception as e:
            print(f"  [!] Failed to start MATLAB: {e}")
            self.active = False

    def os_cfar(self, power_spectrum, threshold=12.0):
        """Calls MATLAB's OS-CFAR implementation."""
        if not self.active:
            return None
        
        try:
            # Convert numpy to matlab.double
            mspectrum = matlab.double(power_spectrum.tolist())
            hits = self._engine.rf_dsp_toolbox('os_cfar', mspectrum, float(threshold))
            # MATLAB returns a 1xN matrix, convert to list
            if hits:
                return [int(x) - 1 for x in hits[0]] # Adjust for 1-based indexing
            return []
        except Exception as e:
            print(f"  [MATLAB ERR] OS-CFAR failed: {e}")
            return None

    def extract_features(self, iq_samples):
        """Calls MATLAB's feature extraction logic."""
        if not self.active:
            return None

        try:
            # Convert complex numpy to MATLAB complex double
            # MATLAB engine handles complex numbers if passed as matlab.double(raw_list, is_complex=True)
            re = iq_samples.real.tolist()
            im = iq_samples.imag.tolist()
            miq = matlab.double(re, is_complex=True)
            miq.reshape((1, len(re)))
            miq.imag = im

            features = self._engine.rf_dsp_toolbox('extract_features', miq)
            return np.array(features[0])
        except Exception as e:
            print(f"  [MATLAB ERR] Feature Extraction failed: {e}")
            return None

    def stop(self):
        if self._engine:
            self._engine.quit()
            self._engine = None
            self.active = False

# Global instance for easy access
bridge = MATLABBridge()

if __name__ == "__main__":
    # Self-test
    if bridge.active:
        print("  [Test] Running MATLAB Bridge Self-Test...")
        test_data = np.random.rand(1024)
        hits = bridge.os_cfar(test_data)
        print(f"  [Test] OS-CFAR Hits: {len(hits) if hits is not None else 'N/A'}")
        
        test_iq = np.random.randn(1024) + 1j*np.random.randn(1024)
        feats = bridge.extract_features(test_iq)
        print(f"  [Test] Features: {feats if feats is not None else 'N/A'}")
    else:
        print("  [!] Bridge test skipped (Engine not active)")
