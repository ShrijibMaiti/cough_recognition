"""Dashboard. Run from the project root: streamlit run app.py"""
import time
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from serial.tools import list_ports

from audio import LABELS, SR
from live import Cnn, PacketParser, Session, mic_blocks, serial_blocks, wav_blocks

st.set_page_config(page_title="Cough detection", layout="wide")
st.title("Respiratory sound monitor")
st.caption("Experimental cough-event detector. It does not diagnose any disease, "
           "and confidence is a model output, not medical certainty.")

if not (Path("cough_cnn.keras").exists() and Path("cough_rule.json").exists()):
    st.error("No trained model yet. Run `python train_cnn.py`, then `python evaluate.py`.")
    st.stop()
model = st.cache_resource(Cnn)()
session = st.session_state.get("session")

with st.sidebar:
    source = st.radio("Audio source", ["ESP32 over USB", "Laptop microphone", "Replay a WAV file"])
    if source == "ESP32 over USB":
        choice = st.selectbox("Port", [p.device for p in list_ports.comports()], placeholder="No serial port found")
    elif source == "Laptop microphone":
        choice = source
        st.caption("Uses the Windows default input. Audio is analysed live and not saved.")
    else:
        choice = st.file_uploader("WAV file", type=["wav", "flac", "ogg"])
    if st.button("Start", type="primary", disabled=choice is None):
        if session:
            session.stopping.set()
            session.join(timeout=2)     # frees the serial port before it is opened again
        if source == "ESP32 over USB":
            parser = PacketParser()
            session = Session(serial_blocks(choice, parser), model, parser)
        elif source == "Laptop microphone":
            session = Session(mic_blocks(), model)
        else:
            session = Session(wav_blocks(choice), model)
        session.start()
        st.session_state.session = session
    if st.button("Stop", disabled=session is None):
        session.stopping.set()


@st.fragment(run_every=0.5)
def view():
    s = st.session_state.get("session")
    if s is None:
        st.info("Choose a source and press Start.")
        return
    d = s.detector
    receiving = s.last_block and time.monotonic() - s.last_block < 1
    if s.error:
        st.error(f"Audio stopped: {s.error}")
    elif not s.is_alive():
        st.info("Session finished.")
    elif receiving:
        st.success("Receiving audio")
    else:
        st.warning("Connected, but no audio is arriving")

    if s.log_error:
        st.warning(f"{len(d.events) - s.saved} events not saved yet. Is recordings/events.csv open in Excel? ({s.log_error})")

    a, b, c, e = st.columns(4)
    a.metric("Now hearing", d.label)
    b.metric("Confidence", f"{d.probs.get(d.label, 0):.0%}")
    c.metric("Cough events", len(d.events))
    e.metric("Packets lost", s.parser.lost if s.parser else "n/a")

    left, right = st.columns([2, 1])
    x = np.array(d.audio.copy(), dtype="float32")
    if len(x) >= 512:
        t = np.arange(len(x)) / SR
        wave = go.Figure(go.Scatter(x=t[::16], y=x[::16], mode="lines"))
        wave.update_layout(title="Waveform, last 4 s", height=230, margin=dict(t=40, b=10), xaxis_title="seconds")
        left.plotly_chart(wave, key="wave")
        mel = librosa.power_to_db(librosa.feature.melspectrogram(y=x, sr=SR, n_mels=64), ref=np.max)
        spec = go.Figure(go.Heatmap(z=mel, x=np.arange(mel.shape[1]) * 512 / SR,
                                    y=librosa.mel_frequencies(64, fmax=SR / 2), colorscale="Viridis"))
        spec.update_layout(title="Mel spectrogram (dB)", height=280, margin=dict(t=40, b=10),
                           xaxis_title="seconds", yaxis_title="Hz")
        left.plotly_chart(spec, key="spec")
    bars = go.Figure(go.Bar(x=[d.probs[k] for k in LABELS], y=LABELS, orientation="h"))
    bars.update_layout(title="Class probability", height=230, margin=dict(t=40, b=10), xaxis_range=[0, 1])
    right.plotly_chart(bars, key="bars")
    right.write(f"**Session:** {d.samples / SR:.0f} s of audio")
    right.dataframe(pd.DataFrame([d.counts], index=["windows"]))
    right.write("**Cough events**")
    right.dataframe(pd.DataFrame(d.events[::-1]), hide_index=True)


view()
