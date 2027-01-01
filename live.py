"""Live detection: audio blocks from the ESP32 (or the laptop mic, or a replayed WAV) -> class probabilities and cough events.

Packet sent by the ESP32, little-endian:
  b"COUG" | uint32 sequence | 256 x int16 samples | uint32 CRC-32 of sequence + samples
"""
import csv
import json
import struct
import threading
import time
import zlib
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

from audio import LABELS, SR, WIN, load, logmel

MAGIC = b"COUG"
BLOCK = 256
PACKET = 4 + 4 + BLOCK * 2 + 4
BAUD = 921600       # 16 kHz x 16 bit needs 320,000 baud before packet overhead
# shortcut: guessed level, calibrate on real INMP441 recordings
QUIET_RMS = 0.002
EVENT_LOG = Path("recordings/events.csv")


class PacketParser:
    """Turns a raw byte stream into sample blocks; resyncs after corruption and counts lost packets."""

    def __init__(self):
        self.buf, self.next_seq, self.lost = bytearray(), None, 0

    def feed(self, data):
        self.buf += data
        blocks = []
        while True:
            start = self.buf.find(MAGIC)
            if start < 0:
                del self.buf[:-3]   # the tail may hold the first bytes of the next marker
                return blocks
            del self.buf[:start]
            if len(self.buf) < PACKET:
                return blocks
            body = bytes(self.buf[4:PACKET - 4])
            if zlib.crc32(body) != struct.unpack_from("<I", self.buf, PACKET - 4)[0]:
                del self.buf[:4]
                continue
            del self.buf[:PACKET]
            seq = struct.unpack_from("<I", body)[0]
            # a lower number means the board restarted, not that packets were lost
            if self.next_seq is not None and seq > self.next_seq:
                self.lost += seq - self.next_seq
            self.next_seq = (seq + 1) & 0xFFFFFFFF
            blocks.append(np.frombuffer(body, "<i2", offset=4).astype("float32") / 32768)


def serial_blocks(port, parser):
    import serial
    with serial.Serial(port, BAUD, timeout=0.2) as s:
        while True:
            yield from parser.feed(s.read(max(s.in_waiting, 1)))
            yield None      # lets the caller stop even when the board is silent


def mic_blocks():
    """The laptop's default microphone; nothing is recorded to disk."""
    import sounddevice as sd
    with sd.InputStream(samplerate=SR, channels=1, blocksize=BLOCK, dtype="float32", latency="high") as s:
        while True:
            yield s.read(BLOCK)[0][:, 0].copy()


def wav_blocks(file, realtime=True):
    x = load(file)
    start = time.monotonic()
    for i in range(0, len(x) - BLOCK + 1, BLOCK):
        if realtime:
            time.sleep(max(0, start + i / SR - time.monotonic()))
        yield x[i:i + BLOCK]


class Cnn:
    """The trained network with the event rule that evaluate.py chose on validation people."""
    classes = sorted(LABELS)

    def __init__(self, model="cough_cnn.keras", rule="cough_rule.json"):
        import keras
        self.net = keras.models.load_model(model)
        self.rule = json.loads(Path(rule).read_text())
        self.probabilities(np.zeros(WIN, "float32"))     # the first call is slow; do it before audio arrives

    def probabilities(self, w):
        return dict(zip(self.classes, map(float, np.asarray(self.net(logmel(w)[None], training=False))[0])))


class EventRule:
    """A cough counts when the last `agree` windows, `hop` seconds apart, pass the threshold together.

    combine: "min" means every one of them must pass, "mean" means their average must.
    Alarms within MERGE seconds of each other are one event.
    """
    MERGE = 1.0

    def __init__(self, threshold, hop, agree, combine):
        self.threshold, self.hop, self.combine = threshold, hop, {"min": min, "mean": lambda r: sum(r) / len(r)}[combine]
        self.recent, self.last = deque(maxlen=agree), None

    def push(self, t, p):
        """Returns "new" when an event starts, "same" while it continues, otherwise None."""
        self.recent.append(p)
        if len(self.recent) < self.recent.maxlen or self.combine(self.recent) < self.threshold:
            return None
        new = self.last is None or t - self.last > self.MERGE
        self.last = t
        return "new" if new else "same"


class Detector:
    """Classifies the latest second several times a second and turns agreeing cough windows into events."""

    def __init__(self, model):
        self.model, self.rule = model, EventRule(**model.rule)
        self.hop = round(self.rule.hop * SR)
        self.audio = deque(maxlen=SR * 4)
        self.samples = 0
        self.label, self.probs = "waiting", dict.fromkeys(LABELS, 0.0)
        self.events = []
        self.counts = dict.fromkeys([*LABELS, "quiet"], 0)

    def push(self, block):
        before = self.samples
        self.audio.extend(block)
        self.samples += len(block)
        if self.samples >= WIN and before // self.hop != self.samples // self.hop:
            self.classify()

    def classify(self):
        w = np.array(self.audio, dtype="float32")[-WIN:]
        quiet = np.std(w) < QUIET_RMS
        self.probs = dict.fromkeys(LABELS, 0.0) if quiet else self.model.probabilities(w)
        t, p = self.samples / SR, self.probs["cough"]
        alarm = self.rule.push(t, p)
        self.label = ("cough" if alarm else "quiet" if quiet else max(("speech", "noise"), key=self.probs.get))
        self.counts[self.label] += 1
        if alarm == "new":
            self.events.append({"time": datetime.now().isoformat(timespec="seconds"),
                                "at_second": round(t, 1), "confidence": round(p, 3)})
        elif alarm:
            self.events[-1]["confidence"] = max(self.events[-1]["confidence"], round(p, 3))


class Session(threading.Thread):
    """Runs one source through a Detector in the background, and logs each event as it starts."""

    def __init__(self, blocks, model, parser=None):
        super().__init__(daemon=True)
        self.blocks, self.parser = blocks, parser
        self.detector = Detector(model)
        self.last_block, self.error = None, None
        self.saved, self.log_error = 0, None
        self.stopping = threading.Event()

    def run(self):
        try:
            for b in self.blocks:
                if self.stopping.is_set():
                    break
                if b is not None:
                    self.last_block = time.monotonic()
                    before = len(self.detector.events)
                    self.detector.push(b)
                    if len(self.detector.events) > before:
                        self.save()
        except Exception as e:      # shown on the dashboard, for example when the USB cable is pulled
            self.error = str(e)
        finally:
            self.blocks.close()
            self.save()

    def save(self):
        """Appends events not yet in the log. If the file is locked, they stay pending for the next call."""
        rows = self.detector.events[self.saved:]
        if not rows:
            return
        try:
            EVENT_LOG.parent.mkdir(exist_ok=True)
            with EVENT_LOG.open("a", newline="") as f:
                out = csv.DictWriter(f, rows[0].keys())
                if f.tell() == 0:
                    out.writeheader()
                out.writerows(rows)
        except OSError as e:    # typically open in Excel; detection must go on
            self.log_error = str(e)
        else:
            self.saved += len(rows)
            self.log_error = None
