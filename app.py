import io

import matplotlib.pyplot as plt
import streamlit as st

import processing as p

TRUE_BPM = 120
DURATION = 20

st.set_page_config(page_title="Beat detection", layout="wide")

# ---------- plot style (flat, light, one accent) ----------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titlelocation": "left",
    "axes.edgecolor": "#CFCFCF",
    "axes.labelcolor": "#6B6B6B",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#EDEDED",
    "grid.linewidth": 0.8,
    "xtick.color": "#8C8C8C",
    "ytick.color": "#8C8C8C",
    "lines.linewidth": 1.0,
    "axes.prop_cycle": plt.cycler(color=["#0D99FF", "#B3B3B3", "#F24822"]),
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "image.cmap": "Blues",
    "legend.frameon": False,
})

# ---------- page style ----------
st.markdown("""
<style>
html, body, [class*="css"], .stApp {
    font-family: Inter, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
}
.stApp { background: #F5F5F5; }
header, footer, #MainMenu { visibility: hidden; }
.block-container { padding-top: 2rem; max-width: 1100px; }
h1 { font-size: 20px !important; font-weight: 600 !important;
     color: #1E1E1E; padding: 0 !important; }
.sub { font-size: 12px; color: #8C8C8C; margin: 2px 0 18px 0; }
.card { background: #fff; border: 1px solid #E6E6E6; border-radius: 8px;
        padding: 14px 16px; }
.card .k { font-size: 11px; color: #8C8C8C; }
.card .v { font-size: 22px; font-weight: 600; color: #1E1E1E; margin-top: 2px; }
[class*="st-key-panel"] {
    background: #fff; border-color: #E6E6E6 !important; border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner="Finding the beats...", max_entries=5)
def run(song, typical_bpm):
    if song is None:
        y = p.make_click_track(TRUE_BPM, DURATION)
    else:
        y = p.load_audio(io.BytesIO(song))
    return y, p.analyze(y, typical_bpm)


def card(col, key, value):
    col.markdown(f'<div class="card"><div class="k">{key}</div>'
                 f'<div class="v">{value}</div></div>', unsafe_allow_html=True)


def panel(name):
    return st.container(border=True, key=f"panel-{name}")


# ---------- page ----------
st.title("Beat detection and BPM estimation")
subtitle = st.empty()

with panel("upload"):
    left, right = st.columns([2, 1])
    upload = left.file_uploader("Upload a song", type=["wav", "mp3", "flac", "ogg"])
    typical_bpm = right.slider("Rough tempo (BPM)", p.MIN_BPM, p.MAX_BPM, 120,
                               help="Move this if the result is half or double the real tempo.")

if upload is None:
    source = f"Synthetic click track, {TRUE_BPM} BPM, {DURATION} s."
else:
    source = "Uploaded song."
subtitle.markdown(f'<div class="sub">{source} Spectral flux onsets + autocorrelation '
                  'tempo + dynamic programming beats.</div>', unsafe_allow_html=True)

try:
    y, r = run(upload.getvalue() if upload else None, typical_bpm)
except ValueError as error:          # clip too short
    st.error(str(error))
    st.stop()
except Exception:
    st.error("That file couldn't be read. Try a WAV or MP3.")
    st.stop()

length = len(y) / p.SR
est = r["bpm"]

if upload is None:                   # the true BPM is only known for the click track
    cards = [("True BPM", TRUE_BPM),
             ("Estimated BPM", f"{est:.1f}"),
             ("Error (BPM)", f"{est - TRUE_BPM:+.2f}")]
else:
    cards = [("Length", f"{int(length // 60)}:{int(length % 60):02d}"),
             ("Estimated BPM", f"{est:.1f}")]
cards += [("Onsets detected", len(r["onsets"])),
          ("Beats detected", len(r["beats"]))]

for col, (key, value) in zip(st.columns(len(cards)), cards):
    card(col, key, value)

st.write("")
with panel("audio"):
    st.audio(y, sample_rate=p.SR)
    start, end = 0.0, length
    if length > DURATION:            # a whole song is too crowded to read at once
        start, end = st.slider("Part of the song to plot (seconds)",
                               0.0, length, (0.0, float(DURATION)))
        end = max(end, start + 1)

sections = [
    (p.plot_waveform, True),
    (p.plot_spectrogram, False),     # no grid over the image
    (p.plot_onsets, True),
    (p.plot_tempo, True),
    (p.plot_beats, True),
]
for fn, grid in sections:
    with panel(fn.__name__):
        fig = fn(r)
        for a in fig.axes:
            if a.get_xlabel() == "Time (s)":
                a.set_xlim(start, end)
            if not grid:
                a.grid(False)
        st.pyplot(fig)
        plt.close(fig)
