import numpy as np
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import uniform_filter1d

ACCENT = "#0D99FF"   # blue
RED = "#F24822"      # markers / detected points
GRAY = "#B3B3B3"


# ---------------- synthetic signal ----------------
def make_click_track(bpm, duration=20, sr=22050):
    x = np.zeros(int(duration * sr), dtype=np.float32)
    n = int(0.01 * sr)                                   # 10 ms click
    tc = np.arange(n) / sr
    click = (np.sin(2 * np.pi * 1000 * tc) * np.exp(-tc * 400)).astype(np.float32)
    for sec in np.arange(0, duration - 0.05, 60 / bpm):
        i = int(round(sec * sr))
        x[i:i + n] += click
    return x


# ---------------- STFT ----------------
def stft_mag(x, n_fft=1024, hop=256):
    """Magnitude STFT, shape (frames, n_fft//2 + 1)."""
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    win = np.hanning(n_fft)
    frames = sliding_window_view(x, n_fft)[::hop]
    return np.abs(np.fft.rfft(frames * win, axis=1)).astype(np.float32)


def log_compress(mag, gamma=100):
    return np.log1p(gamma * mag)


# ---------------- onsets ----------------
def spectral_flux(Y):
    d = np.maximum(np.diff(Y, axis=0), 0)        # half-wave rectified difference
    return np.concatenate([[0], d.sum(axis=1)])  # pad so length == frames


def onset_envelope(Y, sr, hop, avg_sec=0.5):
    flux = spectral_flux(Y)
    win = max(1, int(avg_sec * sr / hop))
    env = np.maximum(flux - uniform_filter1d(flux, size=win), 0)  # detrend
    env = env / (env.max() + 1e-9)                                # normalize
    return flux, env


def pick_peaks(env, sr, hop, delta=0.1, local_sec=0.5, min_gap_sec=0.1):
    win = max(1, int(local_sec * sr / hop))
    thresh = uniform_filter1d(env, size=win) + delta              # adaptive threshold
    min_gap = max(1, int(min_gap_sec * sr / hop))

    peaks = []
    for t in range(1, len(env) - 1):
        is_local_max = env[t] > env[t - 1] and env[t] >= env[t + 1]
        if is_local_max and env[t] > thresh[t]:
            if not peaks or t - peaks[-1] >= min_gap:
                peaks.append(t)
            elif env[t] > env[peaks[-1]]:                         # keep the stronger one
                peaks[-1] = t
    return np.array(peaks, dtype=int), thresh


# ---------------- tempo ----------------
def autocorr_fft(env):
    e = env - env.mean()
    n = len(e)
    nfft = 1 << (2 * n - 1).bit_length()          # zero-pad to avoid wraparound
    F = np.fft.rfft(e, nfft)
    ac = np.fft.irfft(np.abs(F) ** 2)[:n]         # Wiener-Khinchin
    return ac / (ac[0] + 1e-12)


def estimate_tempo(env, sr, hop, min_bpm=60, max_bpm=200,
                   prior_bpm=120, prior_sigma=1.0):
    fr = sr / hop                                  # envelope frame rate (Hz)
    ac = autocorr_fft(env)

    min_lag = max(1, int(np.floor(60 * fr / max_bpm)))
    max_lag = min(int(np.ceil(60 * fr / min_bpm)), len(ac) - 2)
    if max_lag <= min_lag:
        raise ValueError("Audio too short for tempo estimation (need ~5 s or more).")

    lags = np.arange(min_lag, max_lag + 1)
    bpms = 60 * fr / lags
    prior = np.exp(-0.5 * (np.log2(bpms / prior_bpm) / prior_sigma) ** 2)
    weighted = ac[lags] * prior
    p = lags[np.argmax(weighted)]                  # best integer lag

    a, b, c = ac[p - 1], ac[p], ac[p + 1]          # parabolic interpolation
    denom = a - 2 * b + c
    delta = 0.5 * (a - c) / denom if denom != 0 else 0.0
    lag_refined = p + delta

    return dict(
        bpm=60 * fr / lag_refined,
        lag=lag_refined,
        ac=ac, lags=lags, bpms=bpms, weighted=weighted,
        confidence=ac[p] / (np.mean(np.abs(ac[lags])) + 1e-12),
    )


# ---------------- full pipeline ----------------
def analyze(y, sr, n_fft=1024, hop=256, gamma=100, avg_sec=0.5,
            delta=0.1, local_sec=0.5, min_gap_sec=0.1,
            prior_bpm=120, prior_sigma=1.0):
    """audio -> onsets + BPM. Returns a dict used by the plotting functions."""
    Y = log_compress(stft_mag(y, n_fft, hop), gamma)
    flux, env = onset_envelope(Y, sr, hop, avg_sec)
    peaks, thresh = pick_peaks(env, sr, hop, delta, local_sec, min_gap_sec)
    tempo = estimate_tempo(env, sr, hop, prior_bpm=prior_bpm, prior_sigma=prior_sigma)

    tf = (np.arange(len(env)) * hop + n_fft / 2) / sr   # frame centers (s)
    return dict(y=y, sr=sr, n_fft=n_fft, hop=hop, Y=Y, flux=flux, env=env,
                peaks=peaks, thresh=thresh, tf=tf, onset_times=tf[peaks],
                t=np.arange(len(y)) / sr, tempo=tempo)


# ---------------- plots ----------------
def fig_waveform_onsets(r):
    fig, ax = plt.subplots(figsize=(12, 2.8))
    ax.plot(r["t"], r["y"], lw=0.6, color=ACCENT)
    m = np.max(np.abs(r["y"])) + 1e-9
    ax.vlines(r["onset_times"], -m, m, color=RED, alpha=0.7, lw=1)
    ax.set_title(f"Waveform with {len(r['peaks'])} detected onsets")
    ax.set_xlabel("Time (s)")
    fig.tight_layout()
    return fig


def fig_spectrogram(r):
    fig, ax = plt.subplots(figsize=(12, 3.2))
    im = ax.imshow(r["Y"].T, origin="lower", aspect="auto",
                   extent=[r["tf"][0], r["tf"][-1], 0, r["sr"] / 2])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title("Log-compressed spectrogram")
    fig.colorbar(im, ax=ax, label="log(1 + γ|X|)")
    fig.tight_layout()
    return fig


def fig_envelope(r):
    fig, ax = plt.subplots(2, 1, figsize=(12, 4.6), sharex=True)
    ax[0].plot(r["tf"], r["flux"], color=ACCENT)
    ax[0].set_title("Raw spectral flux")
    ax[1].plot(r["tf"], r["env"], color=ACCENT, label="envelope")
    ax[1].plot(r["tf"], r["thresh"], "--", color=GRAY, label="threshold")
    ax[1].plot(r["tf"][r["peaks"]], r["env"][r["peaks"]], "v",
               color=RED, markersize=5, label="onsets")
    ax[1].set_title("Onset envelope (detrended, normalized)")
    ax[1].set_xlabel("Time (s)")
    ax[1].legend()
    fig.tight_layout()
    return fig


def fig_tempo(r):
    tp = r["tempo"]
    fr = r["sr"] / r["hop"]
    n = min(400, len(tp["ac"]))
    fig, ax = plt.subplots(2, 1, figsize=(12, 5.4))
    ax[0].plot(np.arange(n) / fr, tp["ac"][:n], color=ACCENT)
    ax[0].axvline(60 / tp["bpm"], color=RED, ls="--", label=f"{tp['bpm']:.1f} BPM")
    ax[0].set_xlabel("Lag (s)")
    ax[0].set_title("Autocorrelation")
    ax[0].legend()
    ax[1].plot(tp["bpms"], tp["ac"][tp["lags"]], color=GRAY, label="autocorr")
    ax[1].plot(tp["bpms"], tp["weighted"], color=ACCENT, label="autocorr × prior")
    ax[1].axvline(tp["bpm"], color=RED, ls="--")
    ax[1].set_xlabel("BPM")
    ax[1].set_title("Tempo curve")
    ax[1].legend()
    fig.tight_layout()
    return fig
