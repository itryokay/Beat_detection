import os
import tempfile

import matplotlib.pyplot as plt
import streamlit as st

import processing as p

st.set_page_config(page_title="Beat & BPM detector", layout="wide")
st.title("Beat detection & BPM estimation")
st.caption("Spectral-flux onset detection + autocorrelation tempo estimation")


@st.cache_data(show_spinner=False)
def get_trumpet():
    return p.load_trumpet()


@st.cache_data(show_spinner=False)
def run(y, sr, **params):
    return p.analyze(y, sr, **params)


# ---------- sidebar ----------
st.sidebar.header("Audio source")
source = st.sidebar.radio("Choose", ["librosa trumpet example",
                                     "Synthetic click track",
                                     "Upload a file"])

st.sidebar.header("Parameters")
gamma = st.sidebar.slider("Log compression γ", 1, 1000, 100)
avg_sec = st.sidebar.slider("Detrend window (s)", 0.2, 1.5, 0.5, 0.1)
delta = st.sidebar.slider("Peak threshold δ", 0.02, 0.4, 0.1, 0.01)
min_gap = st.sidebar.slider("Min gap between onsets (s)", 0.05, 0.3, 0.1, 0.01)
prior_bpm = st.sidebar.slider("Tempo prior center (BPM)", 60, 180, 120)
prior_sigma = st.sidebar.slider("Tempo prior width (octaves)", 0.3, 2.0, 1.0, 0.1)

# ---------- load audio ----------
if source == "librosa trumpet example":
    y, sr = get_trumpet()
elif source == "Synthetic click track":
    bpm_true = st.sidebar.slider("True BPM", 60, 200, 120)
    sr = 22050
    y = p.make_click_track(bpm_true, duration=20, sr=sr)
else:
    up = st.file_uploader("Audio file", type=["wav", "mp3", "flac", "ogg", "m4a"])
    if up is None:
        st.info("Upload a file, or pick another source in the sidebar.")
        st.stop()
    with tempfile.NamedTemporaryFile(delete=False,
                                     suffix=os.path.splitext(up.name)[1]) as f:
        f.write(up.getbuffer())
        path = f.name
    y, sr = p.load_audio(path, max_sec=60)      # cap at 60 s
    os.remove(path)

st.audio(y, sample_rate=sr)

# ---------- analyze ----------
try:
    r = run(y, sr, gamma=gamma, avg_sec=avg_sec, delta=delta,
            min_gap_sec=min_gap, prior_bpm=prior_bpm, prior_sigma=prior_sigma)
except ValueError as e:
    st.error(str(e))
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Estimated BPM", f"{r['tempo']['bpm']:.1f}")
c2.metric("Confidence", f"{r['tempo']['confidence']:.2f}")
c3.metric("Onsets detected", len(r["peaks"]))
if source == "librosa trumpet example":
    st.caption("The trumpet clip has no steady beat, so BPM/confidence are not "
               "meaningful here. Try the click-track source to see BPM working.")

# ---------- plots ----------
for fig_fn in (p.fig_waveform_onsets, p.fig_spectrogram,
               p.fig_envelope, p.fig_tempo):
    fig = fig_fn(r)
    st.pyplot(fig)
    plt.close(fig)
