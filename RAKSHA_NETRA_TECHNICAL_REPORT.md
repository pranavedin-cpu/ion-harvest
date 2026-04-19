# 🔬 RAKSHA-NETRA: Technical System Overview
**RF Signal Intelligence & Automated Classification Framework**

This report provides a deep-dive into the AI/ML architecture and DSP pipeline of the RAKSHA-NETRA platform for academic and faculty review.

---

## 1. System Architecture
The platform employs a **Hybrid Intelligence Architecture**, combining traditional DSP feature extraction with Deep Convolutional Neural Networks (CNNs).

### A. Deep Learning Pipeline (`cnn_pipeline.py`)
- **Input**: Raw complex-valued IQ samples ($I + jQ$).
- **Preprocessing**: 
  - **Short-Time Fourier Transform (STFT)**: Generates a 2D time-frequency representation.
  - **Log-Magnitude Scaling**: $10 \log_{10}(|X|^2 + \epsilon)$ to normalize dynamic range.
  - **Min-Max Normalization**: Scales pixel intensity to range $[0, 1]$.
  - **Spatial Resampling**: Bi-linear interpolation to a fixed $64 \times 64$ tensor.
- **Model (RAKSHACNN)**: 
  - **Conv2D Layers**: $3 \times 3$ kernels for spatial feature extraction (filters for modulation patterns).
  - **Max Pooling**: $2 \times 2$ for translation invariance.
  - **Fully Connected Layers**: 128-unit latent layer with ReLU activation.
  - **Softmax Output**: Multi-class probability distribution across $N$ signal categories.

### B. Statistical Feature Ensemble (`ai classifier.py`)
For low-latency detection, we utilize a **Feature-Based Ensemble** (Random Forest + Gradient Boosting Voting Classifier) on a 30-dimensional statistical vector:
- **Time-Domain**: Amplitude Envelope statistics (Skewness, Kurtosis, Crest Factor).
- **Phase/Freq-Domain**: Unwrapped phase variance, Instantaneous frequency deviation.
- **Spectral-Domain**: Spectral Entropy, Occupied Bandwidth (90% power), Welch’s PSD Skewness.
- **Hardware Metrics**: IQ Imbalance and DC offset correlations.

---

## 2. 3-Tiered Training Strategy
To solve the "Real-World Domain Gap" in RF signals, we implement a **Progressive Transfer Learning** strategy:

| Tier | Source | Purpose |
| :--- | :--- | :--- |
| **Tier 1: Foundational** | DeepSig / RadioML 2018 | Learning standard modulation (BPSK, QPSK, QAM) and generalized channel effects. |
| **Tier 2: Validation** | SigMF / Electrosense | Domain adaptation to real-world crowdsourced noise floors and multi-path fading. |
| **Tier 3: Specialized** | Custom RTL-SDR Captures | Overfitting protection for specific local assets (e.g., DJI Drones, Baofeng radios). |

---

## 3. Data Augmentation Engine (`datapipeline.py`)
To prevent overfitting and simulate realistic channel environments, the pipeline applies stochastic distortions during training:
- **AWGN (Additive White Gaussian Noise)**: Varied SNR (5dB to 30dB).
- **Oscillator Drift**: Stochastic frequency offsets ($\pm 20$ kHz).
- **IQ Imbalance**: Simulating hardware imperfections ($\alpha$ gain and $\phi$ phase error).
- **Multipath Fading**: 2-ray Rayleigh fading simulation.

---

## 4. Real-Time Inference & Dashboard
- **Backend**: Flask-based REST API for asynchronous hardware access.
- **Frontend**: High-performance tactical GIS dashboard with Esri satellite integration.
- **Hardware Integration**: Direct IQ streaming via `pyrtlsdr` with heterodyne tuning for frequency hopping spread spectrum (FHSS) detection.

---

---

## 5. OPS 3 Competition Compliance (IIT Jodhpur / Indian Army)
To meet the specific requirements of the **Drone in EW Environment** challenge, the following modules have been implemented:

### Track 1 & 3: Spectrum Intelligence & Anti-UAS Early Warning
- **High-Speed Mode**: Prioritizes UAS frequency bands (433/915/2.4G/5.8G) to reduce scanning cycles.
- **Radar DSP Stage**:
    - **OS-CFAR**: Ordered Statistic Constant False Alarm Rate for robust detection in jammed/noisy environments.
    - **Matched Filter**: LFM (Chirp) pulse compression to identify advanced drone telemetry.
- **Benchmark**: Achieve **Alert Latency ≤ 2s** and **Pd ≥ 0.92** on validated hardware.

### Track 2: Direction Finding (AOA)
- **Coherent Phased Array logic**: Digital beam-steering AoA implemented in `direction_finder.py`.
- **Benchmark**: **Bearing Error ≤ 5° RMS** for SNR ≥ 10dB (using multi-coherent hardware).
- **Doppler Estimation**: Radial velocity tracking for incoming UAS threats.

### Deliverables
- **Docker Prototype**: Optimized RPi container with automated peripheral configuration.
- **Persistence**: Consolidated **SQLite** database for structured mission logging.
- **Export**: Automated **JSON deliverable generation** in the `models/` directory.

---

**Lead Developer**: ION HARVEST Team
**Academic Context**: Dev Bhoomi Uttarakhand University, Dehradun
**Competition Code**: CHALLENGE ZONE OPS 3
