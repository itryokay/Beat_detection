# Beat_detection

# Beat Detection and BPM Estimation

Finds the onsets, tempo and beats in a music recording, and shows each
stage of the analysis in a web app.

By: [names and roll numbers]
Live app: [your Streamlit link]

## Setup
You need Python 3.10 or newer. Open a terminal in this folder and run:

    pip install -r requirements.txt

## Run
    streamlit run app.py

Upload a WAV, MP3, FLAC or OGG file, or leave it empty to use a 120 BPM
click track. If the tempo is half or double the real speed, move the
"Rough tempo" slider closer to the real tempo.

## Files
- app.py: web interface
- processing.py: signal processing and plots
- requirements.txt: Python packages needed
- sample_data/: a song to try

No pre-trained models or calibration files are used.

## Sample song credit
"Brain Dance" Kevin MacLeod (incompetech.com)
Licensed under Creative Commons: By Attribution 4.0
https://creativecommons.org/licenses/by/4.0/
