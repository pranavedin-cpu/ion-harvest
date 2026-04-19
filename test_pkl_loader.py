import os
import sys
import pickle
import numpy as np
from pathlib import Path

# Setup paths
BASE_DIR = Path('C:/Users/DELL/ionharvest')
RAW_DIR  = BASE_DIR / 'real_data' / '_raw' / 'radioml'
RAW_DIR.mkdir(parents=True, exist_ok=True)

def create_mock_pkl():
    print("🛠️ Generating mock RadioML 2016 .pkl file...")
    # Structure: {(b'mod', snr): np.array(samples, 2, 128)}
    mock_data = {
        (b'QPSK', 10): np.random.rand(10, 2, 128).astype(np.float32),
        (b'BPSK', 10): np.random.rand(10, 2, 128).astype(np.float32),
        (b'WBFM', 10): np.random.rand(10, 2, 128).astype(np.float32),
    }
    
    pkl_path = RAW_DIR / 'RML2016.10a_dict.pkl'
    with open(pkl_path, 'wb') as f:
        pickle.dump(mock_data, f)
    print(f"✅ Created: {pkl_path}")
    return pkl_path

def verify_conversion():
    print("\n🧐 Verifying .pkl Parser in datapipeline.py...")
    # Import the function from our script
    sys.path.append(str(BASE_DIR))
    from datapipeline import _convert_pkl, DATASETS
    
    ds_config = DATASETS['radioml2016']
    count = _convert_pkl(RAW_DIR, ds_config, tier=1, snr_min=0)
    
    print(f"✅ Parser reported {count} chunks extracted.")
    
    # Check if files exist
    conv_dir = BASE_DIR / 'real_data' / '_converted'
    labels = ['Digital_Signal', 'FM_Broadcast']
    for label in labels:
        found = list((conv_dir / label).glob('*.npy'))
        print(f"   - {label}: {len(found)} files found.")
        if len(found) == 0:
            raise Exception(f"FAILED: No files created for {label}")

if __name__ == '__main__':
    try:
        create_mock_pkl()
        verify_conversion()
        print("\n✅ VERIFICATION SUCCESSFUL: .pkl Parser is functional.")
    except Exception as e:
        print(f"\n❌ VERIFICATION FAILED: {e}")
