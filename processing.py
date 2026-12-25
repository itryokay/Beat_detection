import sys

import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import gaussian_filter1d, median_filter, uniform_filter1d
from scipy.signal import resample_poly

SR = 22050        # samples per second
N_FFT = 1024      # samples in one frame (about 46 ms)
HOP = 256         # samples between frame starts (about 12 ms)
FPS = SR / HOP    # frames per second, about 86

MIN_BPM = 60
MAX_BPM = 200

BLUE = "#0D99FF"
RED = "#F24822"
GREEN = "#14AE5C"
GRAY = "#B3B3B3"

# legends sit above the plot so they never cover the data
LEGEND = dict(loc="lower right", bbox_to_anchor=(1, 1), ncol=3, borderaxespad=0.2, frameon=False)


# Getting the audio

def make_click_track(bpm=120, duration=20):
    audio = np.zeros(int(duration * SR), dtype=np.float32)
    t = np.arange(int(0.01 * SR)) / SR
    click = np.sin(2 * np.pi * 1000 * t) * np.exp(-400 * t)

    for beat_time in np.arange(0, duration - 0.05, 60 / bpm):
        start = int(round(beat_time * SR))
        audio[start:start + len(click)] += click.astype(np.float32)
    return audio


def load_audio(file):
    """Read a song as mono at our sample rate, scaled so its peak is 1."""
    audio, file_sr = sf.read(file, always_2d=True)
    audio = audio.mean(axis=1)
    if file_sr != SR:
        audio = resample_poly(audio, SR, file_sr)
    return audio / (np.abs(audio).max() + 1e-9)


# Spectrogram and spectral flux

def spectrogram(audio):
    """Rows are frames (time), columns are frequencies."""
    if len(audio) < N_FFT:
        audio = np.pad(audio, (0, N_FFT - len(audio)))
    frames = sliding_window_view(audio, N_FFT)[::HOP]
    magnitude = np.abs(np.fft.rfft(frames * np.hanning(N_FFT), axis=1))
    return np.log1p(100 * magnitude.astype(np.float32))


def spectral_flux(spec):
    change = np.diff(spec, axis=0)
    increase = np.maximum(change, 0)     # energy going up means a sound is starting
    return np.concatenate([[0], increase.sum(axis=1)])


def clean_up(flux):
    """Subtract the local average, then scale to 0-1."""
    background = uniform_filter1d(flux, size=int(0.5 * FPS))
    envelope = np.maximum(flux - background, 0)
    return envelope / (envelope.max() + 1e-9)


# Onsets

def find_onsets(envelope):
    """Return the onset frames and the threshold they had to beat."""
    threshold = median_filter(envelope, size=int(0.5 * FPS)) + 0.1
    min_gap = int(0.1 * FPS)

    onsets = []
    for i in range(1, len(envelope) - 1):
        is_peak = envelope[i - 1] < envelope[i] >= envelope[i + 1]
        if not is_peak or envelope[i] <= threshold[i]:
            continue

        if not onsets or i - onsets[-1] >= min_gap:
            onsets.append(i)
        elif envelope[i] > envelope[onsets[-1]]:
            onsets[-1] = i               # too close together, keep the bigger one
    return np.array(onsets, dtype=int), threshold


# Tempo

def autocorrelate(envelope):
    """How well the envelope matches itself at every delay (1 = perfectly)."""
    x = envelope - envelope.mean()
    size = 1 << (2 * len(x) - 1).bit_length()     # zero padding stops wrap-around
    spectrum = np.fft.rfft(x, size)
    ac = np.fft.irfft(np.abs(spectrum) ** 2)[:len(x)]
    return ac / (ac[0] + 1e-12)


def estimate_tempo(envelope, typical_bpm=120):
    ac = autocorrelate(envelope)

    # a fast tempo repeats after a short lag, a slow one after a long lag
    shortest = int(np.floor(60 * FPS / MAX_BPM))
    longest = min(int(np.ceil(60 * FPS / MIN_BPM)), len(ac) - 2)
    if longest <= shortest:
        raise ValueError("This clip is too short to find a tempo.")
    lags = np.arange(shortest, longest + 1)
    bpms = 60 * FPS / lags

    # a real beat should also match two beats later
    padded = np.append(ac, np.zeros(2 * longest + 2))
    one_beat = ac[lags]
    two_beats = np.max([padded[2 * lags - 1], padded[2 * lags], padded[2 * lags + 1]], axis=0)
    match = (one_beat + two_beats) / 2

    # prefer tempos near typical_bpm, measured in octaves (doublings)
    octaves_away = np.log2(bpms / typical_bpm)
    score = match * np.exp(-0.5 * (octaves_away / 0.6) ** 2)
    lag = lags[np.argmax(score)]

    # move to the top of the nearest autocorrelation peak
    nearby = np.arange(max(1, lag - 2), min(lag + 3, len(ac) - 1))
    lag = nearby[np.argmax(ac[nearby])]

    # the true peak is usually between two frames, so fit a parabola
    left, middle, right = ac[lag - 1], ac[lag], ac[lag + 1]
    curve = left - 2 * middle + right
    if middle >= left and middle >= right and curve != 0:
        lag = lag + 0.5 * (left - right) / curve

    return {"bpm": 60 * FPS / lag, "lag": lag,
            "ac": ac, "lags": lags, "bpms": bpms, "score": score}


# Beats

def track_beats(envelope, lag):
    """Find beats that are strong and evenly spaced (Ellis, 2007)."""
    if envelope.max() == 0:
        return np.array([], dtype=int)
    strength = envelope / (envelope.std() + 1e-9)

    # the beat before this one was half a beat to two beats ago, ideally one
    gaps = np.arange(int(round(lag / 2)), int(round(2 * lag)) + 1)
    penalty = 100 * np.log(gaps / lag) ** 2

    best = strength.copy()                       # best total score ending at each frame
    previous = np.full(len(strength), -1)        # the beat that came before it

    for i in range(gaps[0], len(strength)):
        possible = gaps <= i
        totals = best[i - gaps[possible]] - penalty[possible]
        k = np.argmax(totals)
        if totals[k] > 0:
            best[i] = strength[i] + totals[k]
            previous[i] = i - gaps[possible][k]

    # start from the best frame near the end and follow the links back
    last_part = max(0, len(best) - int(round(lag)))
    beat = last_part + int(np.argmax(best[last_part:]))
    beats = []
    while beat >= 0:
        beats.append(beat)
        beat = previous[beat]
    return np.array(beats[::-1], dtype=int)


# Everything together

def analyze(audio, typical_bpm=120):
    spec = spectrogram(audio)
    flux = spectral_flux(spec)

    onset_env = clean_up(flux)
    onsets, threshold = find_onsets(onset_env)

    # smoothing helps the tempo and beats, but would hide quiet onsets
    beat_env = clean_up(gaussian_filter1d(flux, sigma=2))
    tempo = estimate_tempo(beat_env, typical_bpm)
    beats = track_beats(beat_env, tempo["lag"])

    times = (np.arange(len(flux)) * HOP + N_FFT / 2) / SR      # middle of each frame
    return {"audio": audio, "spec": spec, "flux": flux, "times": times,
            "onset_env": onset_env, "threshold": threshold, "beat_env": beat_env,
            "onsets": onsets, "onset_times": times[onsets],
            "beats": beats, "beat_times": times[beats],
            "tempo": tempo, "bpm": tempo["bpm"]}


# Plots

def plot_waveform(r):
    fig, ax = plt.subplots(figsize=(12, 2.8))
    ax.plot(np.arange(len(r["audio"])) / SR, r["audio"], color=BLUE, lw=0.6)
    height = np.abs(r["audio"]).max()
    ax.vlines(r["onset_times"], -height, height, color=RED, lw=1, alpha=0.7)
    ax.set_title(f"Waveform with {len(r['onsets'])} onsets")
    ax.set_xlabel("Time (s)")
    fig.tight_layout()
    return fig


def plot_spectrogram(r):
    fig, ax = plt.subplots(figsize=(12, 3.2))
    image = ax.imshow(r["spec"].T, origin="lower", aspect="auto",
                      extent=[r["times"][0], r["times"][-1], 0, SR / 2])
    fig.colorbar(image, ax=ax, label="Log magnitude")
    ax.set_title("Spectrogram")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    fig.tight_layout()
    return fig


def plot_onsets(r):
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 4.6), sharex=True)
    top.plot(r["times"], r["flux"], color=BLUE)
    top.set_title("Spectral flux")

    bottom.plot(r["times"], r["onset_env"], color=BLUE, label="envelope")
    bottom.plot(r["times"], r["threshold"], "--", color=GRAY, label="threshold")
    bottom.plot(r["onset_times"], r["onset_env"][r["onsets"]], "v",
                color=RED, markersize=5, label="onsets")
    bottom.set_title("Onset envelope")
    bottom.set_xlabel("Time (s)")
    bottom.legend(**LEGEND)
    fig.tight_layout()
    return fig


def plot_tempo(r):
    tempo = r["tempo"]
    ac = tempo["ac"][:400]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 5.4))
    top.plot(np.arange(len(ac)) / FPS, ac, color=BLUE)
    top.axvline(tempo["lag"] / FPS, color=RED, ls="--", label=f"{r['bpm']:.1f} BPM")
    top.set_title("Autocorrelation")
    top.set_xlabel("Lag (s)")
    top.legend(**LEGEND)

    bottom.plot(tempo["bpms"], tempo["ac"][tempo["lags"]], color=GRAY, label="autocorrelation")
    bottom.plot(tempo["bpms"], tempo["score"], color=BLUE, label="final score")
    bottom.axvline(r["bpm"], color=RED, ls="--")
    bottom.set_title("Score for each tempo")
    bottom.set_xlabel("BPM")
    bottom.legend(**LEGEND)
    fig.tight_layout()
    return fig


def plot_beats(r):
    fig, ax = plt.subplots(figsize=(12, 2.8))
    ax.plot(r["times"], r["beat_env"], color=BLUE, label="smoothed envelope")
    ax.vlines(r["beat_times"], 0, 1, color=GREEN, ls="--", lw=1, label="beats")
    ax.set_title(f"{len(r['beats'])} beats at {r['bpm']:.1f} BPM")
    ax.set_xlabel("Time (s)")
    ax.legend(**LEGEND)
    fig.tight_layout()
    return fig


# python processing.py            uses the click track
# python processing.py song.mp3   uses your song
if __name__ == "__main__":
    if len(sys.argv) > 1:
        audio = load_audio(sys.argv[1])
    else:
        print("No song given, using a 120 BPM click track.")
        audio = make_click_track(120)

    result = analyze(audio)
    print(f"Tempo:  {result['bpm']:.1f} BPM")
    print(f"Onsets: {len(result['onsets'])}")
    print(f"Beats:  {len(result['beats'])}")

    plot_waveform(result)
    plot_spectrogram(result)
    plot_onsets(result)
    plot_tempo(result)
    plot_beats(result)
    plt.show()
