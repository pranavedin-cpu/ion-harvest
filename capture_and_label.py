"""
RAKSHA-NETRA | Tier 3 Intelligence Gatherer
===========================================
This tool captures live IQ samples from an RTL-SDR and saves them 
directly into the ION HARVEST pipeline for custom training.

USAGE:
  python capture_and_label.py --freq 433.92e6 --label "Car_Key_Fob" --seconds 2
"""

import os
import sys
import time
import argparse
import numpy as np
from pathlib import Path

# Ensure pyrtlsdr is installed
try:
    from rtlsdr import RtlSdr
except ImportError:
    print("CRITICAL: pyrtlsdr is required. Run: pip install pyrtlsdr")
    sys.exit(1)

BASE_DIR = Path('C:/Users/DELL/ionharvest')
DATA_DIR = BASE_DIR / 'real_data' / 'manual'

def main():
    parser = argparse.ArgumentParser(description="RAKSHA-NETRA | Custom Signal Capture")
    parser.add_argument("--freq",    type=float, required=True, help="Center frequency in Hz (e.g. 100.1e6)")
    parser.add_argument("--label",   type=str,   required=True, help="Label for this signal (e.g. Baofeng_UV5R)")
    parser.add_argument("--seconds", type=float, default=2.0,   help="Duration of capture in seconds")
    parser.add_argument("--rate",    type=float, default=2.4e6, help="Sample rate (default 2.4 MHz)")
    parser.add_argument("--gain",    type=str,   default='auto',help="SDR Gain (default auto)")
    
    args = parser.parse_args()

    # Create target directory
    out_dir = DATA_DIR / args.label.replace(' ', '_')
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "="*50)
    print("  RAKSHA-NETRA | TIER 3 CAPTURE")
    print("="*50)

    try:
        sdr = RtlSdr()
        sdr.sample_rate = args.rate
        sdr.center_freq = args.freq
        sdr.gain        = args.gain
        
        print(f"  [SDR] Tuning to {args.freq/1e6:.3f} MHz...")
        print(f"  [SDR] Sample Rate: {args.rate/1e6:.3f} Msps")
        print(f"  [SDR] Gain: {args.gain}")
        
        # Warm up
        time.sleep(0.5)
        
        num_samples = int(args.rate * args.seconds)
        # Read in blocks of 128k to avoid overflow
        block_size  = 131072
        num_blocks  = num_samples // block_size
        
        print(f"  [REC] Capturing {args.seconds}s of IQ data for '{args.label}'...")
        
        iq_data = []
        for i in range(num_blocks):
            captured = sdr.read_samples(block_size)
            iq_data.append(captured)
            sys.stdout.write(f"\r     Progress: {((i+1)/num_blocks)*100:.1f}%")
            sys.stdout.flush()
        
        full_iq = np.concatenate(iq_data).astype(np.complex64)
        print("\n  [DONE] Capture complete.")
        
        # Generate unique filename
        timestamp = int(time.time())
        fname = out_dir / f"cap_{timestamp}.npy"
        np.save(str(fname), full_iq)
        
        print(f"  [SAVE] Saved to: {fname.relative_to(BASE_DIR)}")
        print(f"  [INFO] Total Samples: {len(full_iq)}")
        print(f"\n  Next Step: Run 'python datapipeline.py --convert' to integrate.")
        
    except Exception as e:
        print(f"\n  [ERROR] Capture failed: {e}")
        print("  Make sure your RTL-SDR is plugged in and no other SDR tools are running.")
    finally:
        try:
            sdr.close()
        except:
            pass

if __name__ == '__main__':
    main()
