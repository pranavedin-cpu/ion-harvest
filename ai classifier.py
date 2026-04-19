


import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from scipy.signal import hilbert, welch
import joblib
import os

CLASSES = [
    'DJI Drone',
    'FPV Racing Drone',
    'Syma Drone',
    'RF Jammer',
    'Mobile Tower 4G',
    'Mobile Tower 2G',
    'WiFi Router',
    'Bluetooth Device',
    'Weather Satellite',
    'FM Broadcast',
    'LoRa IoT Device',
    'Unknown Threat'
]

def simulate_signal(signal_type, n=300):
    N = 65536
    fs = 2.4e6 # SDR sample rate
    t = np.arange(N) / fs
    samples = []
    rng = np.random.RandomState(hash(signal_type) % 9999)

    params = {
        'DJI Drone':         dict(f=840e3,  iq=0.018, pn=0.009, amp=1.2, bw=0.8),
        'FPV Racing Drone':  dict(f=915e3,  iq=0.055, pn=0.035, amp=1.6, bw=1.2),
        'Syma Drone':        dict(f=433e3,  iq=0.042, pn=0.028, amp=1.1, bw=0.6),
        'RF Jammer':         dict(f=100e3,  iq=0.180, pn=0.250, amp=3.5, bw=2.0),
        'Mobile Tower 4G':   dict(f=1800e3, iq=0.008, pn=0.004, amp=2.2, bw=1.8),
        'Mobile Tower 2G':   dict(f=900e3,  iq=0.010, pn=0.006, amp=2.0, bw=0.9),
        'WiFi Router':       dict(f=2400e3, iq=0.028, pn=0.018, amp=1.9, bw=2.2),
        'Bluetooth Device':  dict(f=2402e3, iq=0.035, pn=0.025, amp=0.9, bw=0.5),
        'Weather Satellite': dict(f=137e3,  iq=0.007, pn=0.003, amp=0.7, bw=0.3),
        'FM Broadcast':      dict(f=100e3,  iq=0.009, pn=0.006, amp=4.2, bw=0.2),
        'LoRa IoT Device':   dict(f=868e3,  iq=0.022, pn=0.012, amp=0.6, bw=0.1),
        'Unknown Threat':    dict(f=500e3,  iq=0.090, pn=0.080, amp=2.0, bw=1.0),
    }

    p = params.get(signal_type, params['Unknown Threat'])

    for _ in range(n):
        amp_v  = p['amp'] + rng.uniform(-0.1, 0.1)
        noise  = rng.uniform(0.03, 0.15)
        # SDR Baseband uses small frequency offset, not absolute RF
        f_offset = rng.uniform(-50000, 50000)
        I = amp_v * np.cos(2*np.pi*f_offset*t + p['pn']*rng.randn(N))
        Q = amp_v * (1+p['iq']) * np.sin(2*np.pi*f_offset*t + p['pn']*rng.randn(N))
        n_ = noise * (rng.randn(N) + 1j*rng.randn(N))
        samples.append(I + 1j*Q + n_)

    return samples

def extract_features(iq):
    analytic  = hilbert(np.real(iq))
    amplitude = np.abs(analytic)
    phase     = np.unwrap(np.angle(analytic))
    frequency = np.diff(phase) / (2*np.pi)

    amp_mean = float(np.mean(amplitude))
    amp_std  = float(np.std(amplitude))
    amp_skew = float(np.mean(((amplitude-amp_mean)/(amp_std+1e-8))**3))
    amp_kurt = float(np.mean(((amplitude-amp_mean)/(amp_std+1e-8))**4))
    amp_p10  = float(np.percentile(amplitude, 10))
    amp_p90  = float(np.percentile(amplitude, 90))
    amp_crest= float(np.max(amplitude) / (amp_mean+1e-8))

    phase_std  = float(np.std(np.diff(phase)))
    phase_mean = float(np.mean(np.diff(phase)))
    phase_kurt = float(np.mean(((np.diff(phase)-phase_mean)/(phase_std+1e-8))**4))

    freq_mean = float(np.mean(frequency))
    freq_std  = float(np.std(frequency))
    freq_skew = float(np.mean(((frequency-freq_mean)/(freq_std+1e-8))**3))

    I = np.real(iq)
    Q = np.imag(iq)
    iq_imbalance   = float(np.mean(I**2) - np.mean(Q**2))
    iq_correlation = float(np.mean(I*Q))
    iq_ratio       = float(np.std(I) / (np.std(Q)+1e-8))

    fft    = np.fft.fftshift(np.fft.fft(iq, n=2048))
    power  = np.abs(fft)**2
    peak   = float(np.max(power))
    mean_p = float(np.mean(power))
    ratio  = float(peak / (mean_p+1e-8))
    std_p  = float(np.std(power))
    top5   = float(np.mean(np.sort(power)[-50:]))

    f_welch, psd = welch(np.real(iq), nperseg=512)
    bw_est = float(np.sum(psd > np.max(psd)*0.1) / len(psd))
    psd_skew = float(np.mean(((psd-np.mean(psd))/(np.std(psd)+1e-8))**3))

    return np.array([
        amp_mean, amp_std, amp_skew, amp_kurt, amp_p10, amp_p90, amp_crest,
        phase_std, phase_mean, phase_kurt,
        freq_mean, freq_std, freq_skew,
        iq_imbalance, iq_correlation, iq_ratio,
        peak, mean_p, ratio, std_p, top5,
        bw_est, psd_skew
    ])

def train():
    print("Building training dataset...")
    X, y = [], []

    for label in CLASSES:
        print(f"  Simulating: {label}")
        for iq in simulate_signal(label, n=300):
            try:
                X.append(extract_features(iq))
                y.append(label)
            except:
                pass

    X = np.array(X)
    y = np.array(y)

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\nTraining ensemble AI model...")

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=25,
        min_samples_split=3,
        random_state=42,
        n_jobs=-1
    )

    gb = GradientBoostingClassifier(
        n_estimators=150,
        max_depth=6,
        learning_rate=0.1,
        random_state=42
    )

    ensemble = VotingClassifier(
        estimators=[('rf', rf), ('gb', gb)],
        voting='soft'
    )

    ensemble.fit(X_train, y_train)
    y_pred = ensemble.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)

    print(f"\nModel accuracy: {acc*100:.1f}%")
    print("\nDetailed report:")
    print(classification_report(y_test, y_pred))

    os.makedirs('models', exist_ok=True)
    joblib.dump(ensemble, 'models/classifier.pkl')
    joblib.dump(scaler,   'models/scaler.pkl')
    print("Model saved to models/")

    return ensemble, scaler

def identify(iq_samples):
    if not os.path.exists('models/classifier.pkl'):
        train()

    clf    = joblib.load('models/classifier.pkl')
    scaler = joblib.load('models/scaler.pkl')

    features        = extract_features(iq_samples).reshape(1, -1)
    features_scaled = scaler.transform(features)
    label           = clf.predict(features_scaled)[0]
    probs           = clf.predict_proba(features_scaled)[0]
    confidence      = float(np.max(probs) * 100)

    return label, confidence

if __name__ == '__main__':
    clf, scaler = train()

    print("\nLive identification test:")
    print("-" * 60)

    for signal_type in CLASSES:
        test = simulate_signal(signal_type, n=3)
        for iq in test[:1]:
            label, conf = identify(iq)
            status = 'PASS' if label == signal_type else 'FAIL'
            print(f"  [{status}] Real: {signal_type:<22} Got: {label:<22} {conf:.1f}%")
