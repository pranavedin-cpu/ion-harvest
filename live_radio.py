import numpy as np
from rtlsdr import RtlSdr
import scipy.signal as signal
import sounddevice as sd
import argparse
import sys

def main():
    parser = argparse.ArgumentParser(description="RAKSHA-NETRA - Live Radio Demodulator")
    parser.add_argument("--freq", type=float, default=100.1, help="FM Frequency in MHz (default: 100.1)")
    args = parser.parse_args()

    # Hardware constants
    center_freq = args.freq * 1e6 # True frequency
    sample_rate = 1.152e6         # RTL-SDR sample rate
    audio_rate = 48000            # Standard audio output rate
    decimation = int(sample_rate / audio_rate)

    print("="*60)
    print(" 📡 RAKSHA-NETRA RADIO LISTENING MODULE")
    print(f"    Tuning to: {args.freq} MHz WBFM")
    print("="*60)

    try:
        sdr = RtlSdr()
        sdr.sample_rate = sample_rate
        # Tune slightly off center to avoid DC spike in the audio
        sdr.center_freq = center_freq - 250000 
        sdr.gain = 'auto'
    except Exception as e:
        print(f"ERROR: Could not connect to RTL-SDR. {e}")
        print("Please check USB connection and Zadig WinUSB driver.")
        sys.exit(1)

    # Initialize low-pass filter for FM isolation (100kHz passband)
    b, a = signal.butter(4, 100000 / (sample_rate / 2), btype='low')

    print("🎙️ Starting live audio stream. Press Ctrl+C to stop...")

    def audio_callback(outdata, frames, time_info, status):
        # 1. Read Raw IQ Samples
        iq_samples = sdr.read_samples(frames * decimation)

        # 2. Shift frequency back to center (undo the 250kHz offset)
        t = np.arange(len(iq_samples)) / sample_rate
        shifted = iq_samples * np.exp(-1j * 2 * np.pi * 250000 * t)

        # 3. Apply Low Pass Filter to isolate station
        filtered = signal.lfilter(b, a, shifted)

        # 4. FM Demodulation (find changing phase angle)
        # Note: angle of consecutive sample difference
        phase_diff = np.angle(filtered[1:] * np.conj(filtered[:-1]))
        
        # 5. Decimate down to 48kHz audio rate
        audio = signal.decimate(phase_diff, decimation)
        
        # 6. Normalize volume
        audio = audio / (np.max(np.abs(audio)) + 1e-8) * 0.8
        
        # Output to speakers (stereo format)
        outdata[:, 0] = audio[:frames]
        outdata[:, 1] = audio[:frames]

    try:
        # Open live audio output stream
        with sd.OutputStream(channels=2, callback=audio_callback, samplerate=audio_rate, blocksize=2048):
            while True:
                sd.sleep(1000) # Keep script running
    except KeyboardInterrupt:
        print("\nStopping Radio...")
    finally:
        sdr.close()

if __name__ == '__main__':
    main()
