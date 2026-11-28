import matplotlib.pyplot as plt
import streamlit as st

import processing as p

TRUE_BPM = 120
DURATION = 20
SR = 22050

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
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #fff; border-color: #E6E6E6 !important; border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def run():
    y = p.make_click_track(TRUE_BPM, DURATION, SR)
    return y, p.analyze(y, SR)


def card(col, key, value):
    col.markdown(f'<div class="card"><div class="k">{key}</div>'
                 f'<div class="v">{value}</div></div>', unsafe_allow_html=True)


# ---------- page ----------
st.title("Beat detection and BPM estimation")
st.markdown('<div class="sub">Synthetic click track, 120 BPM, 20 s. '
            'Spectral flux onsets + autocorrelation tempo.</div>',
            unsafe_allow_html=True)

y, r = run()
est = r["tempo"]["bpm"]

c1, c2, c3, c4 = st.columns(4)
card(c1, "True BPM", TRUE_BPM)
card(c2, "Estimated BPM", f"{est:.1f}")
card(c3, "Error (BPM)", f"{est - TRUE_BPM:+.2f}")
card(c4, "Onsets detected", len(r["peaks"]))

st.write("")
with st.container(border=True):
    st.audio(y, sample_rate=SR)

sections = [
    (p.fig_waveform_onsets, True),
    (p.fig_spectrogram, False),     # no grid over the image
    (p.fig_envelope, True),
    (p.fig_tempo, True),
]
for fn, grid in sections:
    with st.container(border=True):
        fig = fn(r)
        if not grid:
            for a in fig.axes:
                a.grid(False)
        st.pyplot(fig)
        plt.close(fig)
