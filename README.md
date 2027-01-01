<div align="center">

# 🎙️ Cough Recognition

**A low-cost microphone that hears a cough, and knows it wasn't you talking.**

An ESP32 streams live audio to a laptop, where a small neural network spots coughs in real time.

![ESP32](https://img.shields.io/badge/ESP32-INMP441-E7352C?logo=espressif&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/CNN-98k_parameters-FF6F00?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)

[Results](#-results) · [Quick start](#-quick-start) · [Hardware](#-hardware) · [How it works](#-how-it-works) · [Train it yourself](#-train-it-yourself) · [Limitations](#-limitations)

</div>

> [!IMPORTANT]
> This is an experimental sound detector, **not a medical device**. It does not diagnose asthma, tuberculosis, pneumonia, COVID-19 or anything else. A confidence score is a model output, not medical certainty.

## ✨ What it does

- **Listens live** from an ESP32 + INMP441, your laptop's microphone, or a replayed WAV file
- **Tells apart** coughs, speech and background noise several times a second
- **Shows everything** on a dashboard: waveform, Mel spectrogram, class probabilities, event history and lost packets
- **Logs each cough** to a CSV file as soon as it is detected
- **Is tested the hard way:** on people it has never heard, in simulated rooms, and on 100 minutes of real meetings

## 📊 Results

Every number comes from **people who were never in the training data**.

### One-second windows

| | Random Forest | SVM | **CNN** |
|---|:---:|:---:|:---:|
| Coughs caught | 67% | 69% | **88%** |
| False alarms (other sounds called a cough) | 3.3% | 4.0% | **1.1%** |
| Coughs caught, simulated cheap mic in a room | 44% | 62% | **83%** |
| False alarms, simulated cheap mic in a room | 1.9% | 5.5% | **1.4%** |
| Macro F1 | 0.83 | 0.82 | **0.93** |

### Coughs caught as the background gets louder

| Background noise | Random Forest | SVM | **CNN** |
|---|:---:|:---:|:---:|
| Light (20 dB below the cough) | 59% | 56% | **85%** |
| Moderate (10 dB) | 36% | 49% | **81%** |
| Strong (5 dB) | 27% | 37% | **67%** |
| As loud as the cough (0 dB) | 20% | 25% | **47%** |

### Whole recordings

<!-- RECORDINGS:START -->
Complete recordings played through the same event rule the dashboard uses. This is the test that matters most.

| False alarms | First CNN | **Current CNN** |
|---|:---:|:---:|
| Real conversation (100 minutes of meetings) | 76 per hour | **2 per hour** |
| Counting aloud | 151 per hour | **6 per hour** |
| Breathing into the phone | 186 per hour | **16 per hour** |
| Everyday noise | 85 per hour | **7 per hour** |

| Coughs found | First CNN | **Current CNN** |
|---|:---:|:---:|
| Cough recordings | 111 of 112 | **110 of 112** |
| Cough recordings, simulated cheap mic in a room | 110 of 112 | **108 of 112** |
| One short cough dropped into a conversation | 103 of 112 | **78 of 112** |
| Coughs across a real meeting room | 12 of 61 | **4 of 61** |

The current model trades some single coughs for far fewer false alarms. Coughs across a room are mostly missed; some of them may be barely audible, because the annotators listened through headset microphones. Apart from conversation and everyday noise, the false-alarm rates rest on only 11 minutes of audio each, so treat them as rough.
<!-- RECORDINGS:END -->

<details>
<summary><b>What we learned along the way</b></summary>

- **Clean test scores can lie.** The first SVM caught 81% of coughs in clean clips but only 46% with *light* background noise. Training on noisy copies fixed most of that.
- **Window scores can lie too.** An early CNN had 2.8% false alarms on loud windows, yet raised 76 false alarms per hour in real conversation. It had never been trained on pauses and word endings.
- **MFCCs beat simple spectral features** for both classic models. Cough average precision on validation people: 0.59 against 0.37 for Random Forest, and 0.49 against 0.35 for the SVM. Using both together was slightly better still.

</details>

## 🚀 Quick start

No hardware needed: try it with your laptop's microphone. Tested on Windows with Python 3.13.

```powershell
git clone https://github.com/ShrijibMaiti/cough_recognition.git
cd cough_recognition
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\streamlit run app.py
```

Pick **Laptop microphone** in the sidebar, press **Start**, and cough. Microphone audio is analysed live and never saved; only the time and confidence of each cough go into `recordings/events.csv`.

Check that everything works, without hardware or a trained model:

```powershell
.venv\Scripts\python test_live.py
```

## 🔌 Hardware

An ESP32 DevKit V1, an INMP441 I²S microphone, jumper wires and a USB **data** cable.

| INMP441 | ESP32 | Purpose |
|---|---|---|
| VDD | **3V3** | Power. **Never 5 V** |
| GND | GND | Ground |
| L/R | GND | Selects the left channel |
| SCK | GPIO 26 | Bit clock |
| WS | GPIO 25 | Word select |
| SD | GPIO 33 | Audio data |

These pins are for the classic ESP32. An S3 or C3 needs different ones.

**Flash it**

1. In Arduino IDE, install **esp32 by Espressif** in the Boards Manager (the firmware is compiled against 4.0.0).
2. Open `esp32/microphone_acquisition/microphone_acquisition.ino`, choose **ESP32 Dev Module**, and upload.
3. Close the Serial Monitor, start the dashboard, choose **ESP32 over USB** and your port.

<details>
<summary><b>Something not working?</b></summary>

| Symptom | Try |
|---|---|
| The port is missing | Use a USB cable that carries data, and install the CP210x or CH340 driver |
| "Could not open port" | Close the Serial Monitor; only one program can use the port |
| The waveform is completely flat | Check the wiring, then change `I2S_STD_SLOT_LEFT` to `RIGHT` in the firmware |
| Too quiet, or clipped | Change `SHIFT` in the firmware: each step down doubles the volume |
| "Packets lost" keeps rising | Use a shorter cable or a different USB port |

</details>

### Record your own clips

```powershell
.venv\Scripts\python record.py cough --person p01 --note "50cm office" --count 10 --port COM7
```

Labels are `cough`, `speech` and `noise`. The tool warns about lost packets, clipping and silence. Ask people for consent, use codes instead of names, and avoid private conversations. `recordings/` is ignored by Git so voices are never published by accident.

## 🧠 How it works

```mermaid
flowchart LR
    M["🎤 INMP441"] -- "I²S, 16 kHz" --> E["ESP32"]
    E -- "USB serial<br/>921,600 baud" --> P["Packet parser<br/>checksum + sequence"]
    L["💻 Laptop mic<br/>or WAV file"] --> W
    P --> W["Latest 1 s window"]
    W --> S["80 Hz high-pass<br/>log-Mel spectrogram"]
    S --> C["CNN"]
    C --> R{"Do neighbouring<br/>windows agree?"}
    R -- yes --> V["🔔 Cough event"]
    V --> D["Dashboard + CSV log"]
```

1. **Capture.** The ESP32 reads 24-bit samples, converts them to 16-bit and sends numbered, checksummed packets, so lost audio is counted instead of silently ignored.
2. **Prepare.** Each window is filtered and scaled to the same peak, so loudness alone cannot decide the answer.
3. **Classify.** A four-layer CNN reads the spectrogram as a picture: 64 Mel bands over one second.
4. **Decide.** An event rule turns window scores into coughs. `evaluate.py` compares ten rules on validation people and saves the best to `cough_rule.json`. The same rule runs live.

<details>
<summary><b>Packet format</b> (524 bytes, little-endian)</summary>

| Bytes | Field |
|---|---|
| 4 | `COUG` marker |
| 4 | Sequence number |
| 512 | 256 signed 16-bit samples (16 ms) |
| 4 | CRC-32 of the sequence number and samples |

</details>

## 🔬 Train it yourself

```powershell
.venv\Scripts\python dataset\download.py   # several GB, can take a while
.venv\Scripts\python train.py              # Random Forest and SVM
.venv\Scripts\python train_cnn.py          # CNN, best on a GPU such as Google Colab
.venv\Scripts\python evaluate.py           # whole-recording test, sets the event rule
```

| Dataset | Used for | Licence |
|---|---|---|
| [Coswara](https://github.com/iiscleap/Coswara-Data) | Coughs, counting and breathing from the same phones | CC BY 4.0 |
| [ESC-50](https://github.com/karolpiczak/ESC-50) | Everyday noise, some coughs | CC BY-NC 3.0 |
| [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) | 5.8 h of real conversation on a table microphone, with marked coughs and laughs | CC BY 4.0 |

**What keeps the scores honest**

- **Split by person.** Nobody is in more than one of training, validation and test. The split is fixed in `dataset/split.json`.
- **No dataset giveaway.** Coswara supplies all three classes from the same phones, so the model cannot win by recognising the recording device.
- **Hard negatives.** Laughter, breathing, pauses and word endings are all labelled "not a cough".
- **Room simulation.** Training copies get echo, hiss, uneven tone, clipping and random levels.
- **Choices use validation people only.** Test people are for the final numbers.

## 📁 Project layout

```
app.py                  Streamlit dashboard
live.py                 Audio sources, packet parser, event rule, event log
audio.py                Filtering and features, shared by training and live use
augment.py              Echo, hiss and cheap-microphone simulation
data.py                 Labelled windows and the fixed people split
train.py                Random Forest and SVM baselines
train_cnn.py            CNN training
evaluate.py             Whole-recording test and event-rule selection
record.py               Labelled clip recorder for the ESP32
test_live.py            Self-check, no hardware needed
dataset/                Downloader and people split
esp32/                  Firmware
results/                Measured scores
```

## ⚠️ Limitations

- **Not yet tested on the real microphone.** The firmware compiles and its packets decode correctly in simulation, but every score here comes from public recordings.
- **It needs to be close.** In real meetings it found only 4 of 61 coughs from across the room, and coughs as loud as the background are often missed too.
- **It misses some single coughs.** About 3 in 10 short coughs during conversation go unnoticed.
- **It counts events, not people.** It cannot tell who coughed, and coughs less than a second apart count as one.
- **Speech variety is limited.** The training speech is mostly English meetings and people counting.

## 🗺️ Next steps

- [ ] Test and calibrate on real INMP441 recordings
- [ ] Measure the effect of distance and room
- [ ] Wi-Fi streaming

## 🙏 Credits

Built by [Shrijib Maiti](https://github.com/ShrijibMaiti) as an internship project in biomedical signal processing.

Thanks to the teams behind Coswara (Indian Institute of Science, Bangalore), ESC-50 (Karol J. Piczak) and the AMI Meeting Corpus. ESC-50 is licensed for **non-commercial use**, so check its terms before using the trained model commercially.
