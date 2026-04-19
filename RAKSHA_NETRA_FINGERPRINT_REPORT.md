# RAKSHA-NETRA — RF Fingerprinting & SEI Tactical Report
=====================================================
Status: **FULLY OPERATIONAL**
Hardware: **RTL-SDR v4 (0.5ppm TCXO)**

## 🛡️ Fingerprinting Intelligence Summary
Your system has been upgraded with a 3-Tier Identity Library that moves beyond modulation to **Hardware-level Specific Emitter Identification (SEI)**.

### 🧠 Identity Databases Integrated:
1. **RadioSpin (UAV/Drone Identity)**: 10 unique classes including Parrot Disco, DJI Tello, and various Spektrum Controllers.
2. **LoRa-RFFI (IoT Identity)**: 10 identical LoRa nodes identified by manufacturing defects.
3. **ORACLE (WiFi Identity)**: 16 individual USRP X310 radios captured in anechoic environments.

## 🔬 SEI "Digital DNA" Microscope (`sei_features.py`)
Deployed a custom DSP pipeline optimized for the **RTL-SDR v4**.
- **GSO (Gram-Schmidt)**: Extracts IQ Amplitude and Phase imbalance signatures from the target's mixer.
- **CFO Precision**: Leverages your v4's 0.5ppm stability to isolate frequency drift in the target transmitter.
- **Transient Profiling**: Analyzes power-up energy bursts for unique hardware identity.

## 📊 Dashboard Implementation
- **Target Enrollment**: UI updated with "ENROLL" buttons for 1-shot fingerprint tagging.
- **Fast-Tail Link**: Backend optimized to handle 10MB+ live signal streams in milliseconds.
- **Persistence**: Enrollments are securely logged in `enrollments.json`.

## 🚀 How to use
1. **Identify**: When a signal appears in the "Live ID Grid", check the "DEVICE ID" column.
2. **Enroll**: Click **ENROLL** to manually tag a signature with a tactical name (e.g. "UAV-UNIT-7").
3. **Synthesis**: Run `python datapipeline.py --status` to view your current intelligence count.

---
*Dev Bhoomi Uttarakhand University, Dehradun*
*Team: Diwakar Panday & Pawan Kumar*
