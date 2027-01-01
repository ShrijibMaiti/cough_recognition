"""Record labelled INMP441 clips through the ESP32.

python record.py cough --person p01 --note "50cm office" --count 10
-> recordings/inmp441/cough/p01__50cm-office-20270101-120000.wav  (16 kHz, 16-bit)

Ask each person for consent first, use a code such as p01 instead of their name, and avoid private conversations.
"""
import argparse
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
from serial.tools import list_ports

from audio import LABELS, SR
from live import QUIET_RMS, PacketParser, serial_blocks

OUT = Path("recordings/inmp441")
WARMUP = 0.5    # seconds dropped while the microphone settles


def capture(blocks, parser, seconds, started=lambda: None, patience=5):
    """(audio, packets lost while recording). Fails if the board stays silent."""
    need, skip, got, lost_before = int(seconds * SR), int(WARMUP * SR), [], None
    heard = time.monotonic()
    for b in blocks:
        if b is None:
            if time.monotonic() - heard > patience:
                raise TimeoutError("no audio from the ESP32: check the port, the firmware and that Serial Monitor is closed")
            continue
        heard = time.monotonic()
        if skip > 0:
            skip -= len(b)
            continue
        if lost_before is None:
            lost_before = parser.lost
            started()
        got.append(b)
        if sum(map(len, got)) >= need:
            break
    return np.concatenate(got)[:need], parser.lost - lost_before


def problems(x, lost):
    out = []
    if lost:
        out.append(f"{lost} packets lost")
    if np.abs(x).max() >= 0.999:
        out.append("clipped: move back, or raise SHIFT in the firmware")
    if x.std() < QUIET_RMS:
        out.append("almost silent: check the wiring or move closer")
    return out


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("label", choices=LABELS)
    a.add_argument("--person", required=True, help="a code, not a name; for noise use the place")
    a.add_argument("--note", default="", help="distance and room, for example '50cm office'")
    a.add_argument("--seconds", type=float, default=5)
    a.add_argument("--count", type=int, default=1)
    a.add_argument("--port", help="for example COM5; found automatically when there is only one")
    a = a.parse_args()
    ports = [p.device for p in list_ports.comports()]
    port = a.port or (ports[0] if len(ports) == 1 else None)
    if not port or a.seconds <= 0 or not slug(a.person):
        found = "\n  ".join(f"{p.device}  {p.description}" for p in list_ports.comports()) or "none"
        raise SystemExit(f"Need --port, a positive --seconds and a --person code. The ESP32 is usually the "
                         f"CP210x or CH340 port. Ports found:\n  {found}")

    folder = OUT / a.label
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(a.count):
        input(f"[{i + 1}/{a.count}] Enter to record {a.seconds:g} s of {a.label} (Ctrl+C to stop) ")
        parser = PacketParser()
        blocks = serial_blocks(port, parser)    # reopened each time, so no stale audio is waiting in the buffer
        try:
            x, lost = capture(blocks, parser, a.seconds, lambda: print("  RECORDING", flush=True))
        finally:
            blocks.close()
        name = "-".join(filter(None, [slug(a.note), datetime.now().strftime("%Y%m%d-%H%M%S")]))
        path = folder / f"{slug(a.person)}__{name}.wav"
        sf.write(path, x, SR, subtype="PCM_16")
        bad = problems(x, lost)
        print(f"  saved {path}" + (f"  WARNING: {'; '.join(bad)}. Consider deleting it and recording again." if bad else "  ok"))


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.")
    except (TimeoutError, OSError) as e:    # serial errors are OSErrors
        raise SystemExit(f"Recording failed: {e}")
