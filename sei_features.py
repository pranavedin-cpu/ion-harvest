"""
RAKSHA-NETRA — Advanced SEI (Specific Emitter Identification)
=============================================================
Digital Microscope for Signal Fingerprinting
Optimization: RTL-SDR v4 (0.5ppm TCXO)

This module extracts unique hardware-level 'DNA' from RF signals:
1. GSO: Gram-Schmidt Orthogonalization (IQ Imbalance)
2. CFO: Carrier Frequency Offset (Tuned for v4 TCXO)
3. Transient: Power-up envelope characteristics
"""

import numpy as np
import scipy.signal as signal

def extract_fingerprint(iq_samples, fs=2.4e6, is_v4=True):
    """
    Extract a high-fidelity hardware fingerprint from raw IQ.
    
    Args:
        iq_samples: complex numpy array
        fs: sampling rate
        is_v4: optimization for RTL-SDR v4 stability
    """
    features = {}

    # 1. IQ Imbalance (GSO)
    # ---------------------
    # Calculates the Amplitude and Phase mismatch in the mixer
    i = np.real(iq_samples)
    q = np.imag(iq_samples)
    
    # Amplitude imbalance (rho)
    rho = np.sqrt(np.mean(q**2) / np.mean(i**2))
    
    # Phase imbalance (phi)
    phi = np.arcsin(np.mean(i * q) / (np.sqrt(np.mean(i**2) * np.mean(q**2))))
    
    features['iq_amp_imb'] = float(rho)
    features['iq_phase_imb'] = float(phi)

    # 2. CFO (Carrier Frequency Offset)
    # ---------------------------------
    # Measures the precision of the target's oscillator
    # v4 baseline: 0.5ppm stability
    phase_diff = np.angle(iq_samples[1:] * np.conj(iq_samples[:-1]))
    cfo = np.mean(phase_diff) * fs / (2 * np.pi)
    
    # Normalize by frequency if center_freq known, otherwise raw Hz
    features['cfo_hz'] = float(cfo)

    # 3. Transients (Power-up spike)
    # ------------------------------
    # Only useful if iq_samples contains the 'burst' start
    amplitude = np.abs(iq_samples)
    features['peak_to_average'] = float(np.max(amplitude)**2 / np.mean(amplitude)**2)
    features['kurtosis'] = float(np.mean((amplitude - np.mean(amplitude))**4) / (np.var(amplitude)**2))

    # 4. Digital DNA Vector
    # ---------------------
    dna_vector = np.array([
        rho, phi, cfo, 
        features['peak_to_average'],
        features['kurtosis']
    ])
    
    return features, dna_vector

if __name__ == "__main__":
    # Test with dummy data
    test_iq = np.random.normal(0, 1, 1024) + 1j * np.random.normal(0.05, 1.1, 1024)
    feat, dna = extract_fingerprint(test_iq)
    print("--- [TACTICAL FINGERPRINT EXTRACTED] ---")
    for k, v in feat.items():
        print(f"  {k:<15} : {v:.6f}")
    print(f"  DNA VECTOR      : {dna}")
