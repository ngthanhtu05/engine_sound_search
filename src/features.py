"""Trích 95 đặc trưng thủ công thuộc 4 nhóm A–D.

A thời gian (7), B tần số (23), C nhịp nổ (5), D MFCC (60)."""
import numpy as np, librosa, scipy.signal as sps, scipy.ndimage as ndi

SR, NFFT, HOP = 22050, 2048, 512
ENV_FRAME, ENV_HOP = 256, 64  # Đường bao lấy mẫu ở khoảng 344,5 Hz
FIRE_BAND = (5.0, 120.0)  # Dải nhịp nổ (Hz)
BANDS = [(0, 150), (150, 500), (500, 1500), (1500, 4000), (4000, SR / 2)]
GROUPS = {"A": "Miền thời gian", "B": "Miền tần số", "C": "Nhịp nổ động cơ", "D": "MFCC"}


def _slope(v, hop=HOP, sr=SR):
    t = np.arange(len(v)) * hop / sr
    return float(np.polyfit(t, v, 1)[0]) if len(v) > 1 else 0.0


def load(path, sr=SR):
    y, _ = librosa.load(path, sr=sr, mono=True)
    y, _ = librosa.effects.trim(y, top_db=40)
    if len(y) == 0 or np.max(np.abs(y)) < 1e-4:  # Im lặng: không có gì để trích, chuẩn hoá sẽ sinh NaN
        raise ValueError("âm thanh rỗng hoặc gần như im lặng")
    if len(y) < sr:  # Lặp cho đủ 1 giây
        y = np.tile(y, int(np.ceil(sr / max(len(y), 1))))[:sr]
    return y / (np.max(np.abs(y)) + 1e-9) * 10 ** (-1 / 20)


def envelope_spectrum(y, sr=SR):
    """Tính phổ đường bao RMS để tìm nhịp nổ."""
    env = librosa.feature.rms(y=y, frame_length=ENV_FRAME, hop_length=ENV_HOP, center=True)[0]
    env_sr = sr / ENV_HOP
    env = sps.detrend(env)
    nfft = max(len(env), int(env_sr / 0.1))  # Đệm 0 cho lưới 0,1 Hz
    spec = np.abs(np.fft.rfft(env * np.hanning(len(env)), n=nfft))
    freqs = np.fft.rfftfreq(nfft, 1 / env_sr)
    return freqs, spec, env, env_sr


def firing_peak(freqs, spec):
    """Lọc theo độ nổi bật, rồi chọn đỉnh theo s(f) + s(2f)/2 + s(3f)/3."""
    df = freqs[1] - freqs[0]
    tol = 2 * max(1, int(round(0.3 / df))) + 1
    base = ndi.median_filter(spec, size=max(3, int(10 / df) | 1), mode="nearest") + 1e-12
    r = ndi.maximum_filter(spec / base, size=tol)
    smax = ndi.maximum_filter(spec, size=tol)
    at = lambda arr, x: arr[np.clip(np.round(np.asarray(x) / df).astype(int), 0, len(arr) - 1)]
    band = (freqs >= FIRE_BAND[0]) & (freqs <= FIRE_BAND[1])
    f = freqs[band]; rb = at(r, f)
    score = at(smax, f) + at(smax, 2 * f) / 2 + at(smax, 3 * f) / 3
    score[rb < 0.3 * rb.max()] = -np.inf
    k = int(np.argmax(score))
    # Tinh chỉnh đỉnh trong ±0,3 Hz
    lo, hi = max(0, int(round(f[k] / df)) - tol // 2), int(round(f[k] / df)) + tol // 2 + 1
    i0 = lo + int(np.argmax(spec[lo:hi])); f0 = float(freqs[i0])
    harm = (float(at(smax, 2 * f0)) + float(at(smax, 3 * f0))) / (2 * float(spec[i0]) + 1e-12)
    return f0, float(at(r, f0)), harm


def firing_track(y, sr=SR, win=1.0, step=0.5):
    """Theo dõi nhịp nổ qua cửa sổ 1 s, bước 0,5 s."""
    L, H = int(win * sr), int(step * sr)
    fs = []
    for a in range(0, max(1, len(y) - L + 1), H):
        fr, sp, _, _ = envelope_spectrum(y[a:a + L], sr)
        fs.append(firing_peak(fr, sp)[0])
    fs = np.array(fs)
    t = np.arange(len(fs)) * step
    return fs, t


def frame_features(y, sr=SR):
    S = np.abs(librosa.stft(y, n_fft=NFFT, hop_length=HOP))
    return dict(
        S=S,
        rms=librosa.feature.rms(S=S, frame_length=NFFT)[0],
        zcr=librosa.feature.zero_crossing_rate(y, frame_length=NFFT, hop_length=HOP)[0],
        centroid=librosa.feature.spectral_centroid(S=S, sr=sr)[0],
        bandwidth=librosa.feature.spectral_bandwidth(S=S, sr=sr)[0],
        rolloff=librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.85)[0],
        flatness=librosa.feature.spectral_flatness(S=S)[0],
        flux=librosa.onset.onset_strength(S=librosa.amplitude_to_db(S, ref=np.max), sr=sr),
        contrast=librosa.feature.spectral_contrast(S=S, sr=sr),
        mfcc=librosa.feature.mfcc(S=librosa.power_to_db(librosa.feature.melspectrogram(S=S**2, sr=sr)), n_mfcc=20),
    )


def extract(y, sr=SR, return_frames=False):
    """Trả tên và vector 95 chiều, kèm dữ liệu theo khung nếu được yêu cầu."""
    F = frame_features(y, sr)
    f = {}
    # A. Miền thời gian
    rms = F["rms"]
    f["A_rms_mean"], f["A_rms_std"], f["A_rms_slope"] = rms.mean(), rms.std(), _slope(rms)
    f["A_zcr_mean"], f["A_zcr_std"] = F["zcr"].mean(), F["zcr"].std()
    # Lặng nếu RMS dưới 10% đỉnh trong ít nhất 3 khung
    quiet = rms < 0.1 * rms.max()
    runs = np.diff(np.r_[0, quiet.astype(int), 0]); st, en = np.where(runs == 1)[0], np.where(runs == -1)[0]
    f["A_silence_ratio"] = sum(e - s for s, e in zip(st, en) if e - s >= 3) / len(rms)
    f["A_crest"] = np.max(np.abs(y)) / (np.sqrt(np.mean(y ** 2)) + 1e-9)
    # B. Miền tần số
    c = F["centroid"]
    f["B_centroid_mean"], f["B_centroid_std"], f["B_centroid_slope"] = c.mean(), c.std(), _slope(c)
    for k in ["bandwidth", "rolloff", "flatness", "flux"]:
        f[f"B_{k}_mean"], f[f"B_{k}_std"] = F[k].mean(), F[k].std()
    for i, v in enumerate(F["contrast"].mean(axis=1)):
        f[f"B_contrast_{i}"] = v
    freqs = librosa.fft_frequencies(sr=sr, n_fft=NFFT); P = (F["S"] ** 2).sum(axis=1)
    for lo, hi in BANDS:
        f[f"B_band_{lo}_{int(hi)}"] = P[(freqs >= lo) & (freqs < hi)].sum() / (P.sum() + 1e-12)
    # C. Nhịp nổ
    fr, sp, _, _ = envelope_spectrum(y, sr)
    f0, prom, harm = firing_peak(fr, sp)
    track, t = firing_track(y, sr)
    f["C_fire_freq"], f["C_fire_prom"], f["C_fire_harm"] = f0, np.log(prom), harm
    f["C_fire_cv"] = track.std() / (track.mean() + 1e-9)
    f["C_fire_slope"] = float(np.polyfit(t, track, 1)[0]) if len(track) > 1 else 0.0
    # D. MFCC
    m = F["mfcc"]; dm = librosa.feature.delta(m, width=min(9, m.shape[1] - (1 - m.shape[1] % 2)))
    for i in range(20):
        f[f"D_mfcc{i}_mean"] = m[i].mean()
    for i in range(20):
        f[f"D_mfcc{i}_std"] = m[i].std()
    for i in range(20):
        f[f"D_dmfcc{i}_std"] = dm[i].std()
    names = list(f)
    vec = np.array([float(f[n]) for n in names], dtype=np.float64)
    if return_frames:
        F["fire_freqs"], F["fire_spec"], F["fire_track"], F["fire_t"] = fr, sp, track, t
        return names, vec, F
    return names, vec


def group_of(names):
    return np.array([n.split("_")[0] for n in names])

