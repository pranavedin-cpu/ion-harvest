import os
import sys
import time
import numpy as np
import scipy.signal as signal
from scipy.ndimage import zoom

# Ensure PyTorch is installed before running
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import TensorDataset, DataLoader
except ImportError:
    print("CRITICAL: PyTorch is required for Deep Learning models.")
    print("Please install it running: pip install torch")
    sys.exit(1)

from rtlsdr import RtlSdr

# Standard classes (will be overwritten if real data is loaded)
CLASSES = ['Drone Signal (FHSS)', 'RF Jammer (Wideband)', 'Clear Environment (Noise)']

# ========================================================
# 1. SPECTROGRAM PRE-PROCESSOR
# Converts raw 1D IQ arrays into 64x64 pixel 2D image tensors
# ========================================================
def generate_spectrogram(iq_samples, size=64):
    """
    Takes 1D complex IQ data, computes Power Spectral Density over time,
    and returns a scaled 2x2D image structure (Size x Size).
    """
    f, t, Sxx = signal.spectrogram(iq_samples, fs=2.4e6, nperseg=256, nfft=256, return_onesided=False)
    
    # Shift zero frequency to center
    Sxx = np.fft.fftshift(Sxx, axes=0)
    
    # Log scale to emulate visual representation
    Sxx_log = 10 * np.log10(Sxx + 1e-12)
    
    # Normalize between 0 and 1
    Sxx_norm = (Sxx_log - np.min(Sxx_log)) / (np.max(Sxx_log) - np.min(Sxx_log) + 1e-8)
    
    # Resize matrix directly to exactly (size, size) for the CNN
    zoom_factors = (size / Sxx_norm.shape[0], size / Sxx_norm.shape[1])
    spectrogram_img = zoom(Sxx_norm, zoom_factors)
    
    return spectrogram_img

def print_ascii_spectrogram(img_matrix):
    """Forensic visual output for the terminal demo."""
    chars = " .:-=+*#%@"
    # Downsample visually for the terminal
    small = zoom(img_matrix, (16/64, 40/64))
    print("\n   [LIVE RF SPECTROGRAM]")
    for row in small:
        line = ""
        for pixel in row:
            idx = int(pixel * (len(chars) - 1))
            line += chars[idx] * 2
        print("   " + line)
    print("-" * 50)

# ========================================================
# 2. CONVOLUTIONAL NEURAL NETWORK ARCHITECTURE
# Deep learning model structurally identical to image recognition
# ========================================================
class RAKSHACNN(nn.Module):
    def __init__(self, num_classes=3):
        super(RAKSHACNN, self).__init__()
        # Input channel: 1 (Grayscale image), Output channels: 16
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.pool  = nn.MaxPool2d(2, 2) # Reduces dimension from 64 to 32
        
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        # Another pool reduces dimension from 32 to 16
        # Final flattened size: 32 channels * 16 * 16 = 8192
        
        self.fc1   = nn.Linear(32 * 16 * 16, 128)
        self.relu  = nn.ReLU()
        self.fc2   = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 32 * 16 * 16) # Flatten image to 1D vector
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# ========================================================
# 3. TIERED DATA ENGINE (REAL WORLD)
# Loads 3 levels of data for progressive learning
# ========================================================
def load_tiered_data(tier=1):
    """Loads specific tier from models/cnn_dataset.npz."""
    global CLASSES
    path = "models/cnn_dataset.npz"
    if not os.path.exists(path):
        print(f"⚠️ CNN Dataset not found at {path}. Run datapipeline.py --all first.")
        return None, None

    data = np.load(path, allow_pickle=True)
    X_all = data['X']
    Y_all = data['Y']
    T_all = data['T']
    CLASSES = list(data['labels'])

    # Filter by tier
    mask = (T_all == tier)
    if not np.any(mask):
        print(f"⚠️ No samples found for Tier {tier}. Skipping.")
        return None, None

    X = X_all[mask]
    Y = Y_all[mask]
    
    # Reshape for CNN: (N, 1, 64, 64)
    X = X.reshape(-1, 1, 64, 64)
    
    return torch.tensor(X, dtype=torch.float32), torch.tensor(Y, dtype=torch.long)

def train_cnn():
    # Detect num classes from dataset
    path = "models/cnn_dataset.npz"
    if os.path.exists(path):
        data = np.load(path, allow_pickle=True)
        # Harmonize labels: remove bytes and clean up names
        CLASSES[:] = [l if isinstance(l, str) else l.decode() for l in data['labels']]
    
    model = RAKSHACNN(num_classes=len(CLASSES))
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    print("\n🧠 Initiating 3-Tiered CNN Deep Learning Process...")
    
    # Tiered Training Logic
    # 1. Foundational (RadioML)
    # 2. Validation (Electrosense)
    # 3. Custom (RTL-SDR)
    for tier in [1, 2, 3]:
        X_tier, Y_tier = load_tiered_data(tier)
        if X_tier is None: continue
        
        print(f"\n🚀 Phase {tier}: Training on Tier {tier} Data ({len(X_tier)} samples)...")
        dataset = TensorDataset(X_tier, Y_tier)
        loader  = DataLoader(dataset, batch_size=min(32, len(X_tier)), shuffle=True)
        
        epochs = 10 if tier == 1 else 5 # More epochs for foundation
        for epoch in range(epochs):
            model.train()
            total_loss = 0
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            print(f"   Tier {tier} | Epoch [{epoch+1}/{epochs}] — Loss: {total_loss/len(loader):.4f}")
        
    print("\n✅ CNN Model Successfully Trained on 3-Tier Pipeline!")
    return model

# ========================================================
# 4. LIVE INFERENCE PIPELINE
# ========================================================
def live_demo(model):
    print("\n" + "="*50)
    print(" RAKSHA-NETRA | CNN SPECTROGRAM CLASSIFIER")
    print("="*50)
    
    try:
        sdr = RtlSdr()
        sdr.sample_rate = 2.4e6
        sdr.center_freq = 100.1e6 # Center testing band
        sdr.gain = 'auto'
    except Exception as e:
        print("[!] RTL-SDR hardware not found or locked by another script.")
        print("Please ensure scanner.py is stopped.")
        return

    try:
        print(">> Monitoring live spectrum. Press Ctrl+C to stop.\n")
        while True:
            # Capturing raw baseband
            raw_iq = sdr.read_samples(128 * 1024)
            
            # Step 1: Preprocess to 2D Spectrogram
            img = generate_spectrogram(raw_iq)
            
            # Print forensic GUI
            print_ascii_spectrogram(img)
            
            # Step 2: Feed Tensor Image into Convolutional Neural Network
            tensor_img = torch.tensor([[img]], dtype=torch.float32)
            
            model.eval()
            with torch.no_grad():
                predictions = model(tensor_img)
                probabilities = torch.nn.functional.softmax(predictions[0], dim=0)
                pred_class = torch.argmax(probabilities).item()
                confidence = probabilities[pred_class].item() * 100
                
            prediction_label = CLASSES[pred_class]
            
            print(f"🔥 CNN PREDICTION: [{prediction_label}] | Confidence: {confidence:.1f}%\n")
            time.sleep(2)
            
    except KeyboardInterrupt:
        print("\nStopping CNN Pipeline.")
    finally:
        sdr.close()

if __name__ == '__main__':
    cnn_model = train_cnn()
    live_demo(cnn_model)
