"""
ION HARVEST — Master Data Integration Pipeline
================================================
Dev Bhoomi Uttarakhand University, Dehradun
Team: Diwakar Panday & Pawan Kumar

WHAT THIS DOES:
  1. Downloads real RF datasets from the internet
  2. Converts every format (.dat .bin .sigmf .hdf5 .npy .csv) to standard .npy
  3. Augments data (noise, freq shift, time shift) to multiply sample count
  4. Extracts features and builds master dataset
  5. Retrains classifier + fingerprint models
  6. Shows accuracy report

DATASETS INCLUDED:
  - DroneDetect   : 7 DJI drone models, real IQ captures (IEEE DataPort)
  - RadioML 2018  : 24 modulation types, 2.5M samples (DeepSig)
  - Sub-GHz GitHub: LoRa, Sigfox, IoT signals (RTL-SDR compatible)
  - ORACLE        : WiFi RF fingerprinting, 16 devices (GenesysLab)
  - CardRF        : UAV + controller + BT + WiFi (IEEE DataPort)
  - Manual folder : Your own RTL-SDR captures

RUN:
  python data_pipeline.py --download    # download all datasets
  python data_pipeline.py --convert     # convert to .npy
  python data_pipeline.py --augment     # augment data
  python data_pipeline.py --train       # retrain models
  python data_pipeline.py --all         # do everything
  python data_pipeline.py --status      # show what data you have
"""

import os
import sys
import argparse
import numpy as np
import sys
import shutil
import tarfile
import zipfile
import numpy as np
import scipy.io as sio  # For DroneDetect .mat files
from pathlib import Path
import json
import csv
import time
import datetime
import h5py  # For RadioSpin .h5 files

# ── Optional heavy imports (loaded only when needed) ─────────────
def _import_scipy():
    from scipy.signal import hilbert, welch, spectrogram
    from scipy.ndimage import zoom
    return hilbert, welch, spectrogram, zoom

def _import_sklearn():
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.model_selection import train_test_split, StratifiedKFold
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
    import joblib
    return (RandomForestClassifier, GradientBoostingClassifier,
            StandardScaler, LabelEncoder,
            train_test_split, StratifiedKFold,
            classification_report, confusion_matrix, accuracy_score,
            joblib)

# ================================================================
# CONFIGURATION
# ================================================================

BASE_DIR    = Path('C:/Users/DELL/ionharvest')
DATA_DIR    = BASE_DIR / 'real_data'
MODELS_DIR  = BASE_DIR / 'models'
LOGS_DIR    = BASE_DIR / 'pipeline_logs'

# Subdirectories under real_data/
RAW_DIR     = DATA_DIR / '_raw'          # downloaded archives
CONVERTED   = DATA_DIR / '_converted'    # .npy files by label
AUGMENTED   = DATA_DIR / '_augmented'    # augmented .npy files
FEATURES_F  = DATA_DIR / '_features' / 'features.npz'

# Minimum samples per class before augmentation
MIN_SAMPLES = 50

# Target samples per class after augmentation
TARGET_SAMPLES = 500

# ================================================================
# DATASET REGISTRY
# Every dataset has: name, url, format, label_map
# ================================================================

DATASETS = {

    'dronedetect': {
        'name'      : 'DroneDetect — DJI IQ Captures',
        'url'       : 'https://ieee-dataport.org/open-access/dronedetect-dataset-radio-frequency-dataset-unmanned-aerial-system-uas-signals-machine',
        'manual'    : True,   # needs IEEE login — download manually
        'format'    : 'dat_interleaved_float32',
        'chunk_size': 131072,  # samples per chunk (from 1.2e8 total)
        'label_map' : {
            'DJI_Mavic_Pro'    : 'DJI Drone',
            'DJI_Mavic_Pro2'   : 'DJI Drone',
            'DJI_Mavic_Mini'   : 'DJI Drone',
            'DJI_Mavic_Air_S'  : 'DJI Drone',
            'DJI_Inspire2'     : 'DJI Drone',
            'DJI_Phantom4'     : 'DJI Drone',
            'Parrot_Disco'     : 'FPV Racing Drone',
        },
        'place_files_in': RAW_DIR / 'dronedetect',
        'instructions': [
            '1. Go to: https://ieee-dataport.org/open-access/dronedetect-dataset',
            '2. Create free IEEE account and login',
            '3. Download all .dat files',
            '4. Place them in: real_data/_raw/dronedetect/',
            '5. Run: python data_pipeline.py --convert',
        ],
    },

    'radioml2018': {
        'name'      : 'RadioML 2018 — 24 Modulation Types',
        'url'       : 'https://www.deepsig.ai/datasets',
        'manual'    : True,
        'format'    : 'hdf5',
        'label_map' : {
            'OOK'    : 'AM Broadcast',
            'AM-DSB' : 'AM Broadcast',
            'AM-SSB' : 'AM Broadcast',
            'WBFM'   : 'FM Broadcast',
            'NBFM'   : 'FM Broadcast',
            'BPSK'   : 'Digital Signal',
            'QPSK'   : 'Digital Signal',
            '8PSK'   : 'Digital Signal',
            'QAM16'  : 'Digital Signal',
            'QAM64'  : 'Digital Signal',
            'GFSK'   : 'Bluetooth Device',
            'CPFSK'  : 'LoRa IoT Device',
        },
        'place_files_in': RAW_DIR / 'radioml',
        'instructions': [
            '1. Go to: https://www.deepsig.ai/datasets',
            '2. Register free and download RADIOML 2018.01A',
            '3. File is: 2018.01A.tar.bz2 (~7GB) OR 2018.01.OSC.0724.tar.gz',
            '4. Extract and place .hdf5 file in: real_data/_raw/radioml/',
            '5. Run: python data_pipeline.py --convert',
        ],
    },

    'subghz': {
        'name'      : 'Sub-GHz GitHub — LoRa, Sigfox, IoT',
        'url'       : 'https://github.com/JaronFontaine/Sub-GHz-IQ-signals-dataset',
        'manual'    : False,  # can auto-download
        'format'    : 'npy',
        'label_map' : {
            'Sigfox'       : 'LoRa IoT Device',
            'LoRa'         : 'LoRa IoT Device',
            'IEEE802154g'  : 'LoRa IoT Device',
            'IEEE80211ah'  : 'WiFi Router',
        },
        'place_files_in': RAW_DIR / 'subghz',
        'instructions': [
            '1. Run: python data_pipeline.py --download --dataset subghz',
            '   (auto-downloads from GitHub)',
        ],
    },

    'oracle': {
        'name'      : 'ORACLE — WiFi RF Fingerprinting',
        'url'       : 'https://www.genesys-lab.org/oracle',
        'manual'    : True,
        'format'    : 'sigmf',
        'label_map' : {
            # ORACLE has 16 identical WiFi radios — good for fingerprinting
            'WiFi_air_X310': 'WiFi Router',
        },
        'place_files_in': RAW_DIR / 'oracle',
        'instructions': [
            '1. Go to: https://www.genesys-lab.org/oracle',
            '2. Download the dataset (~500MB)',
            '3. Extract .sigmf-data files to: real_data/_raw/oracle/',
        ],
    },

    'cardrf': {
        'name'      : 'CardRF — UAV + Controller + BT + WiFi',
        'url'       : 'https://ieee-dataport.org/open-access/cardrf',
        'manual'    : True,
        'format'    : 'dat_interleaved_float32',
        'label_map' : {
            'Drone'      : 'DJI Drone',
            'Controller' : 'DJI Drone',
            'Bluetooth'  : 'Bluetooth Device',
            'WiFi'       : 'WiFi Router',
        },
        'place_files_in': RAW_DIR / 'cardrf',
        'instructions': [
            '1. Go to: https://ieee-dataport.org/open-access/cardrf',
            '2. Login with free IEEE account',
            '3. Download dataset files',
            'Place in: real_data/_raw/cardrf/',
        ],
    },

    'radiospin': {
        'name'      : 'RadioSpin — UAV & Controller Fingerprinting',
        'url'       : 'https://zenodo.org/records/4536551',
        'manual'    : True,
        'format'    : 'hdf5_spectrogram',
        'label_map' : {
            '0': 'Parrot Disco (UAV)',
            '1': 'Q205 (UAV)',
            '2': 'Tello (UAV)',
            '3': 'MultiTx (UAV)',
            '4': 'Nine Eagles (UAV)',
            '5': 'Spektrum DX4e (CTRL)',
            '6': 'Spektrum DX6i (CTRL)',
            '7': 'Wltoys (UAV)',
            '8': 'S500 (UAV)',
            '9': 'Linksys Router (WiFi)',
        },
        'place_files_in': RAW_DIR / 'radiospin',
    },

    'lora_rffi': {
        'name'      : 'LoRa-RFFI — 10 Identical IoT Nodes',
        'url'       : 'https://zenodo.org/records/7646236',
        'manual'    : True,
        'format'    : 'mat_folders',
        'label_map' : {
            'Node_1':  'LoRa Node 01',
            'Node_2':  'LoRa Node 02',
            'Node_3':  'LoRa Node 03',
            'Node_4':  'LoRa Node 04',
            'Node_5':  'LoRa Node 05',
            'Node_6':  'LoRa Node 06',
            'Node_7':  'LoRa Node 07',
            'Node_8':  'LoRa Node 08',
            'Node_9':  'LoRa Node 09',
            'Node_10': 'LoRa Node 10',
        },
        'place_files_in': RAW_DIR / 'lora_rffi',
    },

    'electrosense': {
        'name'      : 'Electrosense — Real-World Crowdsourced IQ',
        'url'       : 'https://electrosense.org/open-data-api.html',
        'manual'    : True, # Needs API key or manual download of SigMF samples
        'format'    : 'sigmf',
        'label_map' : {
            'LTE'   : 'Mobile Tower 4G',
            'GSM'   : 'Mobile Tower 2G',
            'T-DAB' : 'Digital Signal',
        },
        'place_files_in': RAW_DIR / 'electrosense',
        'instructions': [
            '1. Go to Electrosense Open Data',
            '2. Download SigMF (.sigmf-meta + .sigmf-data) samples',
            '3. Place in: real_data/_raw/electrosense/',
        ],
    },

    'radioml2016a': {
        'name'      : 'RadioML 2016.10A — 11 Modulations',
        'url'       : 'http://opendata.deepsig.io/datasets/2016.10/RML2016.10a.tar.bz2',
        'manual'    : True,
        'format'    : 'pkl',
        'label_map' : {
            'BPSK': 'Digital Signal', 'QPSK': 'Digital Signal', '8PSK': 'Digital Signal',
            'QAM16': 'Digital Signal', 'QAM64': 'Digital Signal', 'CPFSK': 'IoT/LoRa',
            'GFSK': 'Bluetooth', 'WBFM': 'FM Broadcast', 'AM-DSB': 'AM Broadcast',
            'AM-SSB': 'AM Broadcast', 'PAM4': 'Digital Signal'
        },
        'place_files_in': RAW_DIR / 'radioml',
        'instructions': [
            '1. Extract RML2016.10a_dict.pkl into real_data/_raw/radioml/',
        ],
    },

    'radioml2016b': {
        'name'      : 'RadioML 2016.10B — 10 Modulations (Larger)',
        'url'       : 'http://opendata.deepsig.io/datasets/2016.10/RML2016.10b.tar.bz2',
        'manual'    : True,
        'format'    : 'pkl',
        'label_map' : {
            # Same mapping as 10A for consistency
            'BPSK': 'Digital Signal', 'QPSK': 'Digital Signal', '8PSK': 'Digital Signal',
            'QAM16': 'Digital Signal', 'QAM64': 'Digital Signal', 'CPFSK': 'IoT/LoRa',
            'GFSK': 'Bluetooth', 'WBFM': 'FM Broadcast', 'AM-DSB': 'AM Broadcast',
            'AM-SSB': 'AM Broadcast'
        },
        'place_files_in': RAW_DIR / 'radioml',
        'instructions': [
            '1. Extract RML2016.10b_dict.pkl into real_data/_raw/radioml/',
        ],
    },

    'dronedetect': {
        'name'      : 'DroneDetect — 15 UAV Models',
        'url'       : 'https://ieee-dataport.org/open-access/dronedetect',
        'manual'    : True,
        'format'    : 'mat',
        'label_map' : {
            'Bebop_2'       : 'Parrot Bebop 2',
            'DJI_Mavic_2'   : 'DJI Mavic 2',
            'DJI_Mavic_Pro' : 'DJI Mavic Pro',
            'DJI_Phantom_4' : 'DJI Phantom 4',
        },
        'place_files_in': RAW_DIR / 'dronedetect',
        'instructions': [
            '1. Go to: https://ieee-dataport.org/open-access/dronedetect',
            '2. Download .mat files for different drone models',
            '3. Place in: real_data/_raw/dronedetect/<ModelName>/',
        ],
    },

    'manual': {
        'name'      : 'Your Own RTL-SDR Captures (Tier 3)',
        'url'       : None,
        'manual'    : True,
        'format'    : 'npy',
        'label_map' : {},    # auto-detected from folder names
        'place_files_in': DATA_DIR / 'manual',
        'instructions': [
            '1. Run capture_and_label.py to record signals',
            '2. Files go to: real_data/manual/<label>/*.npy',
            '3. Run: python datapipeline.py --convert',
        ],
    },
}


# ================================================================
# STEP 1 — DOWNLOAD
# ================================================================

def download_datasets(dataset_filter=None):
    """Auto-download datasets that support it. Print instructions for manual ones."""
    print("\n" + "="*60)
    print("  STEP 1 — DOWNLOAD DATASETS")
    print("="*60)

    for key, ds in DATASETS.items():
        if dataset_filter and key != dataset_filter:
            continue

        print(f"\n[{key.upper()}] {ds['name']}")

        if ds['manual']:
            print("  ⚠  Manual download required:")
            for line in ds['instructions']:
                print(f"     {line}")
            continue

        # Auto-download: subghz from GitHub
        if key == 'subghz':
            _download_subghz(ds)
        elif key == 'dronedetect':
            print("  ⚠  DroneDetect is a 5GB+ dataset. Please download manually.")

def _convert_mat_folder(src_dir, ds, tier):
    """Convert DroneDetect Matlab (.mat) files."""
    label_map = ds['label_map']
    count = 0
    for fpath in sorted(src_dir.rglob('*.mat')):
        # Get label from parent folder name
        parent = fpath.parent.name
        label  = label_map.get(parent, parent)
        try:
            print(f"  Loading {fpath.name} (Model: {label})...", end='\r')
            mat_data = sio.loadmat(str(fpath))
            # DroneDetect usually has a variable like 'v' or 'iq'
            # We'll search for the largest numerical array
            iq_key = None
            max_size = 0
            for k, v in mat_data.items():
                if isinstance(v, np.ndarray) and v.size > max_size:
                    max_size = v.size
                    iq_key = k
            
            if not iq_key: continue
            
            iq = mat_data[iq_key].flatten()
            if not np.iscomplexobj(iq):
                # Check for interleaved I/Q
                iq = iq[0::2] + 1j * iq[1::2]
            
            # Split into RAKSHA-NETRA standard chunks
            chunk_size = 131072 # 128ms @ 1MHz
            for i, start in enumerate(range(0, len(iq) - chunk_size, chunk_size)):
                _save_chunk(iq[start:start+chunk_size], label, fpath.stem, i, tier)
                count += 1
        except Exception as e:
            print(f"  Skipped {fpath.name}: {e}")
    return count


def _convert_hdf5_spectrogram(src_dir, ds, tier):
    """Convert RadioSpin HDF5 spectrogram-based data."""
    try:
        import h5py
    except ImportError:
        print("  h5py missing.")
        return 0

    label_map = ds['label_map']
    count = 0
    for fpath in sorted(src_dir.rglob('*.h5')):
        try:
            with h5py.File(str(fpath), 'r') as f:
                # RadioSpin structure: 'Signals' (Samples, 256), 'Targets' (Samples,)
                signals = f['Signals'][:]
                targets = f['Targets'][:]
                
                print(f"  {fpath.name}: {len(signals)} specialized signatures detected.")
                for idx in range(len(signals)):
                    target_id = str(int(targets[idx]))
                    label = label_map.get(target_id, f"ID_{target_id}")
                    # RadioSpin is already featured-extracted (256-point spectra)
                    # We store it as a specific 'identity' chunk
                    _save_chunk(signals[idx], label, f'radiospin_{target_id}', idx, tier)
                    count += 1
        except Exception as e:
            print(f"  Skipped {fpath.name}: {e}")
    return count


def _convert_mat_folders(src_dir, ds, tier):
    """Convert LoRa-RFFI structure (Folders with multiple .mat files)."""
    label_map = ds['label_map']
    count = 0
    # Search for all subfolders (Node_1, Node_2, etc.)
    for folder in sorted(src_dir.glob('*')):
        if not folder.is_dir(): continue
        
        label = label_map.get(folder.name, folder.name)
        print(f"  Processing {label}...")
        
        for fpath in sorted(folder.glob('*.mat')):
            try:
                mat_data = sio.loadmat(str(fpath))
                # LoRa-RFFI .mat usually has IQ data in a large array
                iq_key = None
                max_size = 0
                for k, v in mat_data.items():
                    if isinstance(v, np.ndarray) and v.size > max_size:
                        max_size = v.size
                        iq_key = k
                
                if not iq_key: continue
                iq = mat_data[iq_key].flatten()
                
                # Split into smaller chunks for identification
                chunk_size = 1024 # Shorter chunks for fingerprint stability
                for i, start in enumerate(range(0, len(iq)-chunk_size, chunk_size)):
                    _save_chunk(iq[start:start+chunk_size], label, f"{fpath.stem}_{i}", i, tier)
                    count += 1
            except Exception as e:
                pass
    return count


def _download_subghz(ds):
    """Download Sub-GHz dataset from GitHub releases."""
    try:
        import urllib.request
        import zipfile

        out_dir = ds['place_files_in']
        out_dir.mkdir(parents=True, exist_ok=True)

        zip_url  = 'https://github.com/JaronFontaine/Sub-GHz-IQ-signals-dataset/archive/refs/heads/master.zip'
        zip_path = out_dir / 'subghz.zip'

        if zip_path.exists():
            print("  Already downloaded.")
            return

        print("  Downloading Sub-GHz dataset from GitHub (~200MB)...")
        urllib.request.urlretrieve(zip_url, zip_path,
            reporthook=lambda b, bs, t: print(
                f"\r  {min(b*bs,t)/1e6:.1f} / {t/1e6:.1f} MB", end='', flush=True
            ))
        print()

        print("  Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(out_dir)
        print("  Done.")

    except Exception as e:
        print(f"  Download failed: {e}")
        print("  Download manually from: https://github.com/JaronFontaine/Sub-GHz-IQ-signals-dataset")


# ================================================================
# STEP 2 — CONVERT ALL FORMATS TO .NPY
# ================================================================

def convert_all():
    """Convert every raw dataset format to standard .npy chunks."""
    print("\n" + "="*60)
    print("  STEP 2 — CONVERT TO .NPY")
    print("="*60)

    # Debug Registry
    print(f"  [PIPELINE DEBUG] Registry contains: {list(DATASETS.keys())}")

    # Ensure directories exist
    CONVERTED.mkdir(parents=True, exist_ok=True)

    total = 0
    for key, ds in DATASETS.items():
        fmt = ds['format']
        src = ds.get('place_files_in', RAW_DIR / key)
        print(f"  Checking {key:<12} | PATH: {src} | EXISTS: {src.exists()}")
        if not src.exists():
            print(f"\n[{key}] Folder not found: {src}  — skipping")
            continue

        print(f"\n[{key}] Converting {fmt} files from {src}")

        # Map dataset keys to tiers for the tiered training strategy
        # Tier 1: Foundational (Synthetics, RadioML)
        # Tier 2: Real-World Validation (Electrosense, Oracle, DroneDetect)
        # Tier 3: Custom Signal intelligence (Manual RTL-SDR)
        tier = 1
        if key in ['dronedetect', 'oracle', 'electrosense', 'cardrf']:
            tier = 2
        elif key == 'manual':
            tier = 3

        if fmt == 'dat_interleaved_float32':
            n = _convert_dat(src, ds, tier)
        elif fmt == 'hdf5':
            n = _convert_hdf5(src, ds, tier)
        elif fmt == 'sigmf':
            n = _convert_sigmf(src, ds, tier)
        elif fmt == 'pkl':
            n = _convert_pkl(src, ds, tier)
        elif fmt == 'npy':
            n = _convert_npy_folder(src, ds, tier)
        elif fmt == 'hdf5_spectrogram':
            n = _convert_hdf5_spectrogram(src, ds, tier)
        elif fmt == 'mat_folders':
            n = _convert_mat_folders(src, ds, tier)
        else:
            print(f"  Unknown format: {fmt}")
            n = 0

        print(f"  → {n} chunks saved")
        total += n

    print(f"\nTotal converted: {total} sample chunks")


def _save_chunk(iq_chunk, label, source_name, idx, tier=1):
    """Save one IQ chunk as .npy under converted/<label>/ with tier metadata."""
    out_dir = CONVERTED / _safe_label(label)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Metadata included in filename or a side-car JSON
    fname = out_dir / f't{tier}_{source_name}_{idx:06d}.npy'
    np.save(fname, iq_chunk.astype(np.complex64))
    return fname


def _safe_label(label):
    return label.replace(' ', '_').replace('/', '_')


def _resolve_label(filename, label_map, default_label=None):
    """Match filename against label_map keys (case-insensitive substring)."""
    fname = Path(filename).stem.upper()
    for key, label in label_map.items():
        if key.upper() in fname:
            return label
    if default_label:
        return default_label
    # Use filename stem as label
    return Path(filename).stem.split('_')[0]


def _convert_dat(src_dir, ds, tier):
    """Convert interleaved float32 .dat binary files."""
    chunk_size = ds.get('chunk_size', 131072)
    label_map  = ds['label_map']
    count = 0
    for fpath in sorted(src_dir.rglob('*.dat')):
        label = _resolve_label(fpath, label_map)
        try:
            raw = np.fromfile(str(fpath), dtype=np.float32)
            iq  = raw[0::2] + 1j * raw[1::2]
            for i, start in enumerate(range(0, len(iq) - chunk_size, chunk_size)):
                chunk = iq[start:start + chunk_size]
                _save_chunk(chunk, label, fpath.stem, i, tier)
                count += 1
            print(f"  {fpath.name} → {label} ({i+1} chunks)")
        except Exception as e:
            print(f"  Skipped {fpath.name}: {e}")
    return count


def _convert_hdf5(src_dir, ds, tier):
    """Convert RadioML HDF5 format."""
    try:
        import h5py
    except ImportError:
        print("  h5py not installed. Run: pip install h5py")
        return 0

    label_map = ds['label_map']
    count = 0
    for fpath in sorted(src_dir.rglob('*.hdf5')) + list(sorted(src_dir.rglob('*.h5'))):
        try:
            with h5py.File(str(fpath), 'r') as f:
                # RadioML 2018 format: X=(N,2,1024), Y=one-hot, Z=snr
                X = f['X'][:]          # shape (N, 2, 1024)
                Y = f['Y'][:]          # one-hot labels
                # Class list embedded in file or hardcoded
                try:
                    classes = [c.decode() for c in f['classes'][:]]
                except:
                    classes = [
                        'OOK','AM-DSB','AM-SSB','WBFM','NBFM',
                        'BPSK','QPSK','8PSK','QAM16','QAM64',
                        'GFSK','CPFSK','4-PAM','16QAM','64QAM',
                        '8PSK','B-FM','AM-DSB-SC','AM-USB','AM-LSB',
                        'OFDM-64','OFDM-72','OFDM-128','OFDM-512',
                    ]

                class_idx = np.argmax(Y, axis=1)
                print(f"  {fpath.name}: {len(X)} samples, {len(set(class_idx))} classes")

                for idx in range(len(X)):
                    mod_name = classes[class_idx[idx]] if class_idx[idx] < len(classes) else 'Unknown'
                    label    = label_map.get(mod_name, mod_name)
                    # Convert (2, 1024) to complex
                    iq = X[idx, 0, :] + 1j * X[idx, 1, :]
                    _save_chunk(iq, label, f'radioml_{mod_name}', idx, tier)
                    count += 1

        except Exception as e:
            print(f"  Skipped {fpath.name}: {e}")
    return count


def _convert_sigmf(src_dir, ds, tier):
    """Convert SigMF (.sigmf-data + .sigmf-meta) pairs."""
    label_map = ds['label_map']
    chunk_size = 131072
    count = 0
    for fpath in sorted(src_dir.rglob('*.sigmf-data')):
        meta_path = fpath.with_suffix('').with_suffix('.sigmf-meta')
        label = _resolve_label(fpath, label_map, default_label='Unknown')
        try:
            # Read datatype from meta if available
            dtype = np.complex64
            if meta_path.exists():
                with open(str(meta_path)) as mf:
                    meta = json.load(mf)
                    dt = meta.get('global', {}).get('core:datatype', 'cf32_le')
                    if 'cf32' in dt:
                        dtype = np.complex64
                    elif 'ci16' in dt:
                        dtype = np.int16

            raw = np.fromfile(str(fpath), dtype=dtype)
            if dtype == np.int16:
                raw = raw.astype(np.float32) / 32768.0
                iq  = raw[0::2] + 1j * raw[1::2]
            else:
                iq = raw  # already complex

            for i, start in enumerate(range(0, len(iq) - chunk_size, chunk_size)):
                _save_chunk(iq[start:start+chunk_size], label, fpath.stem, i, tier)
                count += 1
            print(f"  {fpath.name} → {label} ({i+1} chunks)")
        except Exception as e:
            print(f"  Skipped {fpath.name}: {e}")
    return count


def _convert_pkl(src_dir, ds, tier, snr_min=0):
    """Convert RadioML 2016 Pickle format (.pkl)."""
    import pickle
    label_map = ds['label_map']
    count = 0
    # The file is usually RML2016.10a_dict.pkl or similar
    for fpath in sorted(src_dir.rglob('*.pkl')):
        try:
            print(f"  Loading {fpath.name}...")
            with open(str(fpath), 'rb') as f:
                # Load with latin1 to handle Python 2 legacy encoding
                data = pickle.load(f, encoding='latin1')
            
            # Structure is {(mod, snr): np_array(1000, 2, 128)}
            for combo, samples in data.items():
                mod, snr = combo
                # Convert bytes to string if needed
                if isinstance(mod, bytes): mod = mod.decode()
                
                # Filter by SNR for quality control
                if snr < snr_min and mod != 'Jammer':
                    continue
                
                label = label_map.get(mod, mod)
                print(f"    Extracting {mod} @ {snr}dB...", end='\r')
                
                for i in range(len(samples)):
                    # Convert (2, 128) to complex
                    iq = samples[i, 0, :] + 1j * samples[i, 1, :]
                    _save_chunk(iq, label, f'rml2016_{mod}_{snr}db', i, tier)
                    count += 1
            print(f"\n  {fpath.name} → Total Chunks: {count}")
        except Exception as e:
            print(f"  Skipped {fpath.name}: {e}")
    return count


def _convert_npy_folder(src_dir, ds, tier):
    """Copy/index .npy files already in correct format."""
    label_map = ds['label_map']
    count = 0
    for fpath in sorted(src_dir.rglob('*.npy')):
        # Try to get label from parent folder name first
        parent = fpath.parent.name
        label  = label_map.get(parent, _resolve_label(fpath, label_map, parent))
        try:
            iq = np.load(str(fpath))
            if not np.iscomplexobj(iq):
                iq = iq[0::2] + 1j * iq[1::2]
            # Split long arrays
            chunk_size = 131072
            if len(iq) > chunk_size:
                for i, start in enumerate(range(0, len(iq)-chunk_size, chunk_size)):
                    _save_chunk(iq[start:start+chunk_size], label, fpath.stem, i, tier)
                    count += 1
            else:
                _save_chunk(iq, label, fpath.stem, 0, tier)
                count += 1
        except Exception as e:
            print(f"  Skipped {fpath.name}: {e}")
    return count


# ================================================================
# STEP 3 — AUGMENTATION
# Multiply data count by applying realistic RF distortions
# ================================================================

def _save_chunk(iq, label, source_name, index, tier):
    """Save a single IQ chunk to the converted library with tier metadata."""
    out_dir = CONVERTED / label.replace(' ', '_')
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Filename format: t<tier>_<source>_<index>.npy (e.g. t1_rml2016_bpsk_0.npy)
    fname = f"t{tier}_{source_name}_{index}.npy"
    fpath = out_dir / fname
    
    # Normalize and save as complex64
    iq = iq.astype(np.complex64)
    # Basic normalization to unit power
    pwr = np.mean(np.abs(iq)**2)
    if pwr > 1e-12:
        iq = iq / np.sqrt(pwr)
        
    np.save(str(fpath), iq)


def augment_all():
    """Augment converted data to reach TARGET_SAMPLES per class."""
    print("\n" + "="*60)
    print("  STEP 3 — DATA AUGMENTATION")
    print("="*60)

    if not CONVERTED.exists():
        print("  No converted data found. Run --convert first.")
        return

    AUGMENTED.mkdir(parents=True, exist_ok=True)
    total_new = 0

    for label_dir in sorted(CONVERTED.iterdir()):
        if not label_dir.is_dir():
            continue
        label    = label_dir.name
        files    = list(label_dir.glob('*.npy'))
        n_have   = len(files)
        n_need   = max(0, TARGET_SAMPLES - n_have)

        print(f"\n  {label}: {n_have} originals → need {n_need} augmented")

        out_dir  = AUGMENTED / label
        out_dir.mkdir(parents=True, exist_ok=True)

        # Copy originals first
        for f in files:
            shutil.copy(str(f), str(out_dir / f.name))

        if n_need == 0:
            continue

        # Augment
        aug_count = 0
        rng       = np.random.default_rng(42)
        while aug_count < n_need:
            src_file  = files[aug_count % len(files)]
            iq        = np.load(str(src_file)).astype(np.complex64)
            augmented = _augment_iq(iq, rng)
            fname     = out_dir / f'aug_{aug_count:06d}.npy'
            np.save(str(fname), augmented)
            aug_count += 1

        print(f"  → {aug_count} augmented chunks saved")
        total_new += aug_count

    print(f"\nTotal new augmented samples: {total_new}")


def _augment_iq(iq, rng):
    """
    Apply one or more realistic RF augmentations.
    These simulate real-world channel effects:
      - AWGN noise         : SNR variations
      - Frequency offset   : oscillator drift
      - Phase rotation     : propagation delay
      - Time shift         : timing uncertainty
      - Amplitude scaling  : path loss variation
      - IQ imbalance       : hardware imperfection
    """
    iq = iq.copy()

    # Pick 1–3 augmentations randomly
    methods = rng.choice([
        'noise', 'freq_offset', 'phase', 'time_shift',
        'amplitude', 'iq_imbalance', 'multipath'
    ], size=rng.integers(1, 4), replace=False)

    for method in methods:
        if method == 'noise':
            # AWGN: SNR between 5 and 30 dB
            snr_db   = rng.uniform(5, 30)
            sig_pwr  = np.mean(np.abs(iq)**2)
            noise_pwr = sig_pwr / (10**(snr_db/10))
            noise    = np.sqrt(noise_pwr/2) * (
                rng.standard_normal(len(iq)) + 1j * rng.standard_normal(len(iq))
            )
            iq += noise.astype(np.complex64)

        elif method == 'freq_offset':
            # Frequency offset ±20 kHz (oscillator drift)
            offset_hz = rng.uniform(-20e3, 20e3)
            t = np.arange(len(iq)) / 2.4e6
            iq *= np.exp(1j * 2 * np.pi * offset_hz * t).astype(np.complex64)

        elif method == 'phase':
            # Random phase rotation
            phi = rng.uniform(0, 2 * np.pi)
            iq *= np.exp(1j * phi)

        elif method == 'time_shift':
            # Circular time shift up to 1% of signal length
            shift = rng.integers(0, max(1, len(iq) // 100))
            iq    = np.roll(iq, shift)

        elif method == 'amplitude':
            # Amplitude scaling ±3 dB
            scale = 10 ** (rng.uniform(-1.5, 1.5) / 20)
            iq   *= scale

        elif method == 'iq_imbalance':
            # Hardware IQ imbalance
            alpha = rng.uniform(0.95, 1.05)   # gain imbalance
            phi   = rng.uniform(-0.05, 0.05)  # phase imbalance
            I     = np.real(iq)
            Q     = np.imag(iq)
            I_new = alpha * I
            Q_new = alpha * np.sin(phi) * I + np.cos(phi) * Q
            iq    = (I_new + 1j * Q_new).astype(np.complex64)

        elif method == 'multipath':
            # Simple 2-ray multipath: delayed copy added
            delay = rng.integers(5, 50)
            att   = rng.uniform(0.1, 0.4)
            delayed = np.roll(iq, delay) * att
            iq    = (iq + delayed).astype(np.complex64)

    return iq.astype(np.complex64)


# ================================================================
# STEP 4 — FEATURE EXTRACTION
# ================================================================

def extract_features_from_iq(iq):
    """
    Full 30-feature vector from IQ samples.
    Same features as scanner.py for compatibility.
    """
    hilbert_fn, welch_fn = _import_scipy()
    try:
        iq = np.asarray(iq[:131072], dtype=complex)
        analytic  = hilbert_fn(np.real(iq))
        amplitude = np.abs(analytic)
        phase     = np.unwrap(np.angle(analytic))
        frequency = np.diff(phase) / (2 * np.pi)

        amp_mean  = float(np.mean(amplitude))
        amp_std   = float(np.std(amplitude))
        amp_skew  = float(np.mean(((amplitude - amp_mean) / (amp_std + 1e-8))**3))
        amp_kurt  = float(np.mean(((amplitude - amp_mean) / (amp_std + 1e-8))**4))
        amp_p10   = float(np.percentile(amplitude, 10))
        amp_p90   = float(np.percentile(amplitude, 90))
        amp_crest = float(np.max(amplitude) / (amp_mean + 1e-8))
        amp_var   = float(np.var(amplitude))

        ph_diff   = np.diff(phase)
        ph_mean   = float(np.mean(ph_diff))
        ph_std    = float(np.std(ph_diff))
        ph_kurt   = float(np.mean(((ph_diff - ph_mean) / (ph_std + 1e-8))**4))
        ph_skew   = float(np.mean(((ph_diff - ph_mean) / (ph_std + 1e-8))**3))

        freq_mean = float(np.mean(frequency))
        freq_std  = float(np.std(frequency))
        freq_skew = float(np.mean(((frequency - freq_mean) / (np.std(frequency) + 1e-8))**3))

        I, Q = np.real(iq), np.imag(iq)
        iq_imb  = float(np.mean(I**2) - np.mean(Q**2))
        iq_corr = float(np.mean(I * Q))
        iq_rat  = float(np.std(I) / (np.std(Q) + 1e-8))
        dc_i    = float(np.mean(I))
        dc_q    = float(np.mean(Q))

        fft   = np.fft.fftshift(np.fft.fft(iq, n=2048))
        pwr   = np.abs(fft)**2
        peak  = float(np.max(pwr))
        meanp = float(np.mean(pwr))
        ratio = float(peak / (meanp + 1e-8))
        stdp  = float(np.std(pwr))
        top5  = float(np.mean(np.sort(pwr)[-50:]))
        entropy = float(-np.sum((pwr/np.sum(pwr)+1e-12) * np.log(pwr/np.sum(pwr)+1e-12)))

        _, psd   = welch_fn(np.real(iq), nperseg=512)
        bw_est   = float(np.sum(psd > np.max(psd) * 0.1) / len(psd))
        psd_skew = float(np.mean(((psd - np.mean(psd)) / (np.std(psd) + 1e-8))**3))

        return np.array([
            amp_mean, amp_std, amp_skew, amp_kurt,
            amp_p10, amp_p90, amp_crest, amp_var,
            ph_mean, ph_std, ph_kurt, ph_skew,
            freq_mean, freq_std, freq_skew,
            iq_imb, iq_corr, iq_rat, dc_i, dc_q,
            peak, meanp, ratio, stdp, top5, entropy,
            bw_est, psd_skew,
        ])
    except Exception:
        return None


def build_feature_matrix():
    """Load all augmented .npy files, extract features, save master matrix."""
    print("\n" + "="*60)
    print("  STEP 4 — FEATURE EXTRACTION")
    print("="*60)

    src = AUGMENTED if AUGMENTED.exists() else CONVERTED
    if not src.exists():
        print("  No data found. Run --convert and --augment first.")
        return None, None

    X, y = [], []
    label_counts = {}

    label_dirs = sorted(src.iterdir())
    for label_dir in label_dirs:
        if not label_dir.is_dir():
            continue
        label = label_dir.name.replace('_', ' ')
        files = list(label_dir.glob('*.npy'))
        print(f"  {label}: {len(files)} files", end='', flush=True)
        ok = 0
        for f in files:
            try:
                iq   = np.load(str(f))
                feat = extract_features_from_iq(iq)
                if feat is not None and not np.any(np.isnan(feat)):
                    X.append(feat)
                    y.append(label)
                    ok += 1
            except Exception:
                pass
        label_counts[label] = ok
        print(f" → {ok} features extracted")

    if not X:
        print("  No valid features extracted.")
        return None, None

    X = np.array(X, dtype=np.float32)
    y = np.array(y)

    # Save
    feat_dir = FEATURES_F.parent
    feat_dir.mkdir(parents=True, exist_ok=True)
    np.savez(str(FEATURES_F), X=X, y=y)
    print(f"\n  Saved: {FEATURES_F}")
    print(f"  Matrix shape: {X.shape}  ({len(set(y))} classes)")

    # Save label counts summary
    summary_path = feat_dir / 'label_counts.json'
    with open(str(summary_path), 'w') as f:
        json.dump(label_counts, f, indent=2)

    return X, y


# ================================================================
# STEP 5 — TRAIN MODELS
# ================================================================

def _prepare_cnn_dataset():
    """
    Convert all .npy IQ chunks into 64x64 spectrogram tensors.
    Saves a master .npz file for the CNN pipeline.
    """
    hilbert_fn, welch_fn, spec_fn, zoom_fn = _import_scipy()
    
    src = AUGMENTED if AUGMENTED.exists() else CONVERTED
    if not src.exists():
        print("  No data found to prepare for CNN.")
        return

    X, Y, T = [], [], [] # Features, Labels, Tiers
    label_dirs = sorted(src.iterdir())
    
    # We need a label encoder to turn strings into numbers for the CNN
    all_labels = sorted([d.name.replace('_', ' ') for d in label_dirs if d.is_dir()])
    label_to_idx = {l: i for i, l in enumerate(all_labels)}

    print(f"  Target Classes: {len(all_labels)}")

    for label_dir in label_dirs:
        if not label_dir.is_dir(): continue
        label = label_dir.name.replace('_', ' ')
        label_idx = label_to_idx[label]
        
        files = list(label_dir.glob('*.npy'))
        print(f"  Processing {label}...", end='', flush=True)
        
        count = 0
        for fpath in files:
            try:
                # Extract tier from filename (e.g., t1_radioml_000001.npy)
                tier = int(fpath.name[1]) if fpath.name.startswith('t') and fpath.name[1].isdigit() else 1
                
                iq = np.load(str(fpath)).astype(np.complex64)
                
                # Generate spectrogram (identical logic to cnn_pipeline.py)
                f, t, Sxx = spec_fn(iq, fs=2.4e6, nperseg=256, nfft=256, return_onesided=False)
                Sxx = np.fft.fftshift(Sxx, axes=0)
                Sxx_log = 10 * np.log10(np.abs(Sxx) + 1e-12)
                Sxx_norm = (Sxx_log - np.min(Sxx_log)) / (np.max(Sxx_log) - np.min(Sxx_log) + 1e-8)
                
                # Resize to 64x64
                zoom_factors = (64 / Sxx_norm.shape[0], 64 / Sxx_norm.shape[1])
                img = zoom_fn(Sxx_norm, zoom_factors)
                
                X.append(img.astype(np.float32))
                Y.append(label_idx)
                T.append(tier)
                count += 1
            except Exception:
                continue
        print(f" {count} samples")

    if not X:
        print("  No samples processed.")
        return

    X = np.array(X) # (N, 64, 64)
    Y = np.array(Y)
    T = np.array(T)

    out_path = MODELS_DIR / 'cnn_dataset.npz'
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out_path), X=X, Y=Y, T=T, labels=all_labels)
    
    print(f"\n  ✅ CNN Dataset Saved: {out_path}")
    print(f"  Total samples: {len(X)} | Matrix: {X.shape}")

def train_models():
    """Train classifier and fingerprint models on the feature matrix."""
    print("\n" + "="*60)
    print("  STEP 5 — TRAIN MODELS")
    print("="*60)

    # Load features
    if FEATURES_F.exists():
        data = np.load(str(FEATURES_F), allow_pickle=True)
        X, y = data['X'], data['y']
        print(f"  Loaded: {X.shape[0]} samples, {len(set(y))} classes")
    else:
        print("  Features not found — running extraction first...")
        X, y = build_feature_matrix()
        if X is None:
            return

    (RandomForestClassifier, GradientBoostingClassifier,
     StandardScaler, LabelEncoder,
     train_test_split, StratifiedKFold,
     classification_report, confusion_matrix, accuracy_score,
     joblib) = _import_sklearn()

    # Filter classes with too few samples
    unique, counts = np.unique(y, return_counts=True)
    valid_classes  = unique[counts >= 5]
    mask           = np.isin(y, valid_classes)
    X, y           = X[mask], y[mask]
    print(f"  Classes with ≥5 samples: {len(valid_classes)}")

    # Encode labels
    le      = LabelEncoder()
    y_enc   = le.fit_transform(y)

    # Train/test split stratified
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42,
        stratify=y_enc
    )

    # Scale
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # ── Train classifier ─────────────────────────────────────────
    print("\n  Training classifier (Random Forest 300 trees)...")
    t0  = time.time()
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42,
        class_weight='balanced',
    )
    clf.fit(X_train, y_train)
    elapsed = time.time() - t0

    y_pred = clf.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    print(f"  Accuracy : {acc*100:.1f}%   (trained in {elapsed:.1f}s)")
    print()
    print(classification_report(y_test, y_pred,
                                 target_names=le.classes_))

    # Save
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf,    str(MODELS_DIR / 'classifier.pkl'))
    joblib.dump(scaler, str(MODELS_DIR / 'scaler.pkl'))
    joblib.dump(le,     str(MODELS_DIR / 'label_encoder.pkl'))

    # Save class list for scanner.py
    with open(str(MODELS_DIR / 'device_list.txt'), 'w') as f:
        for cls in le.classes_:
            f.write(cls + '\n')

    print(f"\n  Saved: models/classifier.pkl  ({len(le.classes_)} classes)")

    # ── CNN Preprocessing ────────────────────────────────────────
    print("\n" + "="*60)
    print("  ADDITIONAL: PREPARE FOR CNN")
    print("="*60)
    print("  Generating 64x64 spectrogram tensors for deep learning...")
    _prepare_cnn_dataset()

    # ── Train fingerprint model (same features, more trees) ──────
    print("\n  Training fingerprint model (RF 500 trees, depth 20)...")
    t0    = time.time()
    fp_clf = RandomForestClassifier(
        n_estimators=500,
        max_depth=20,
        min_samples_leaf=1,
        n_jobs=-1,
        random_state=42,
        class_weight='balanced',
    )
    fp_clf.fit(X_train, y_train)
    elapsed = time.time() - t0

    y_fp_pred = fp_clf.predict(X_test)
    fp_acc    = accuracy_score(y_test, y_fp_pred)
    print(f"  Fingerprint accuracy: {fp_acc*100:.1f}%  (trained in {elapsed:.1f}s)")

    joblib.dump(fp_clf, str(MODELS_DIR / 'fingerprint.pkl'))
    joblib.dump(scaler, str(MODELS_DIR / 'fingerprint_scaler.pkl'))
    print(f"  Saved: models/fingerprint.pkl")

    # ── Save training report ─────────────────────────────────────
    report = {
        'timestamp'        : datetime.datetime.now().isoformat(),
        'total_samples'    : int(X.shape[0]),
        'n_classes'        : int(len(le.classes_)),
        'classes'          : list(le.classes_),
        'classifier_acc'   : round(float(acc * 100), 2),
        'fingerprint_acc'  : round(float(fp_acc * 100), 2),
        'feature_dim'      : int(X.shape[1]),
    }
    with open(str(MODELS_DIR / 'training_report.json'), 'w') as f:
        json.dump(report, f, indent=2)

    print(f"\n  Training report saved: models/training_report.json")
    print(f"\n  ✓ All models ready. Restart scanner.py to use them.")


# ================================================================
# STATUS — show what data you currently have
# ================================================================

def show_status():
    print("\n" + "="*60)
    print("  ION HARVEST — DATA PIPELINE STATUS")
    print("="*60)

    print("\n[RAW DATASETS]")
    for key, ds in DATASETS.items():
        folder = ds['place_files_in']
        if folder.exists():
            files = list(folder.rglob('*.*'))
            size  = sum(f.stat().st_size for f in files if f.is_file()) / 1e6
            print(f"  ✓ {key:<15} {len(files):>5} files  {size:>8.1f} MB")
        else:
            print(f"  ✗ {key:<15} not found  ({folder})")

    print("\n[CONVERTED .NPY]")
    if CONVERTED.exists():
        total = 0
        for label_dir in sorted(CONVERTED.iterdir()):
            if label_dir.is_dir():
                n = len(list(label_dir.glob('*.npy')))
                print(f"  {label_dir.name:<30} {n:>5} chunks")
                total += n
        print(f"  TOTAL: {total} chunks")
    else:
        print("  None yet.")

    print("\n[AUGMENTED .NPY]")
    if AUGMENTED.exists():
        total = 0
        for label_dir in sorted(AUGMENTED.iterdir()):
            if label_dir.is_dir():
                n = len(list(label_dir.glob('*.npy')))
                bar = '█' * min(40, n // 10)
                print(f"  {label_dir.name:<30} {n:>5}  {bar}")
                total += n
        print(f"  TOTAL: {total} samples")
    else:
        print("  None yet.")

    print("\n[MODELS]")
    model_files = [
        'classifier.pkl', 'scaler.pkl',
        'fingerprint.pkl', 'fingerprint_scaler.pkl',
        'label_encoder.pkl', 'training_report.json',
    ]
    for mf in model_files:
        p = MODELS_DIR / mf
        if p.exists():
            size = p.stat().st_size / 1e3
            print(f"  ✓ {mf:<35} {size:>8.1f} KB")
        else:
            print(f"  ✗ {mf}")

    report_path = MODELS_DIR / 'training_report.json'
    if report_path.exists():
        with open(str(report_path)) as f:
            r = json.load(f)
        print(f"\n[LAST TRAINING]")
        print(f"  Timestamp       : {r.get('timestamp','?')}")
        print(f"  Samples         : {r.get('total_samples','?')}")
        print(f"  Classes         : {r.get('n_classes','?')}")
        print(f"  Classifier acc  : {r.get('classifier_acc','?')}%")
        print(f"  Fingerprint acc : {r.get('fingerprint_acc','?')}%")

    print("\n[3-TIER INTELLIGENCE SUMMARY]")
    counts = {1:[], 2:[], 3:[]}
    if CONVERTED.exists():
        for f in CONVERTED.rglob('*.npy'):
            source = f.name.split('_')[1]
            if f.name.startswith('t1_'): 
                if source not in counts[1]: counts[1].append(source)
            elif f.name.startswith('t2_'): 
                if source not in counts[2]: counts[2].append(source)
            elif f.name.startswith('t3_'): 
                if source not in counts[3]: counts[3].append(source)
    
    tier_desc = {
        1: "Foundational (Physics)",
        2: "Validation   (Noise)",
        3: "Specialized  (Local)"
    }
    for t in [1, 2, 3]:
        n_ds = len(counts[t])
        status = "✓" if n_ds > 0 else "✗"
        ds_list = f"({', '.join(counts[t])})" if n_ds > 0 else ""
        print(f"  {status} Tier {t} | {tier_desc[t]:<25} | {n_ds:>2} datasets active {ds_list}")


# ================================================================
# CAPTURE HELPER — quick capture script
# ================================================================

def run_capture(label, freq_hz, n_samples=30):
    """Capture real signals with RTL-SDR and save to manual folder."""
    try:
        from rtlsdr import RtlSdr
    except ImportError:
        print("rtlsdr not available")
        return

    out_dir = DATA_DIR / 'manual' / label.replace(' ', '_')
    out_dir.mkdir(parents=True, exist_ok=True)

    sdr = RtlSdr()
    sdr.sample_rate = 2.4e6
    sdr.center_freq = freq_hz
    sdr.gain        = 'auto'

    print(f"\nCapturing '{label}' at {freq_hz/1e6:.3f} MHz")
    print(f"Saving to {out_dir}")
    print(f"Samples: {n_samples}  — press Ctrl+C to stop early\n")

    i = 0
    try:
        while i < n_samples:
            time.sleep(0.1)
            iq    = sdr.read_samples(131072)
            fname = out_dir / f'{i:04d}.npy'
            np.save(str(fname), iq.astype(np.complex64))
            pwr   = 10 * np.log10(np.mean(np.abs(iq)**2) + 1e-12)
            print(f"  [{i+1:3d}/{n_samples}] {fname.name}  power={pwr:.1f} dBm")
            i += 1
    except KeyboardInterrupt:
        print("\nStopped early.")
    finally:
        sdr.close()

    print(f"\nSaved {i} captures. Run --convert --augment --train to update models.")


# ================================================================
# CLI
# ================================================================

def main():
    parser = argparse.ArgumentParser(
        description='ION HARVEST Data Integration Pipeline'
    )
    parser.add_argument('--all',      action='store_true', help='Run full pipeline')
    parser.add_argument('--download', action='store_true', help='Download datasets')
    parser.add_argument('--convert',  action='store_true', help='Convert to .npy')
    parser.add_argument('--augment',  action='store_true', help='Augment data')
    parser.add_argument('--features', action='store_true', help='Extract features')
    parser.add_argument('--train',    action='store_true', help='Train models')
    parser.add_argument('--status',   action='store_true', help='Show status')
    parser.add_argument('--capture',  action='store_true', help='Capture live signals')
    parser.add_argument('--prepare-cnn', action='store_true', help='Generate 64x64 spectrogram tensors for CNN')
    parser.add_argument('--dataset',  type=str, default=None, help='Filter to one dataset')
    parser.add_argument('--label',    type=str, default='Unknown', help='Label for capture')
    parser.add_argument('--freq',     type=float, default=433e6, help='Frequency Hz for capture')
    parser.add_argument('--nsamples', type=int,   default=30,    help='Number of captures')
    args = parser.parse_args()

    print("\n" + "█"*60)
    print("  ION HARVEST — Data Integration Pipeline v1.0")
    print("  Dev Bhoomi Uttarakhand University, Dehradun")
    print("█"*60)

    if args.capture:
        run_capture(args.label, args.freq, args.nsamples)
    elif args.status:
        show_status()
    elif args.all:
        download_datasets(args.dataset)
        convert_all()
        augment_all()
        build_feature_matrix()
        _prepare_cnn_dataset()
        train_models()
    else:
        if args.download: download_datasets(args.dataset)
        if args.convert:  convert_all()
        if args.augment:  augment_all()
        if args.features: build_feature_matrix()
        if args.prepare_cnn: _prepare_cnn_dataset()
        if args.train:    train_models()

    if not any(vars(args).values()):
        parser.print_help()


if __name__ == '__main__':
    main()