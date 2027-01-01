"""Build the training audio (16 kHz mono).

dataset/raw/{cough,speech,noise}/<person>__<clip>.wav   Coswara + ESC-50, one label per file
dataset/conversation/<group>__<meeting>.wav + .csv      AMI meetings, with timed words, laughs and coughs

Run from the project root: python dataset/download.py
Licences: Coswara CC BY 4.0, ESC-50 CC BY-NC 3.0 (non-commercial), AMI CC BY 4.0.
"""
import csv, io, re, struct, sys, tarfile, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from audio import SR, load  # noqa: E402

RAW = ROOT / "dataset" / "raw"
ESC_ZIP = ROOT / "downloads" / "esc50" / "esc50.zip"
ESC_URL = "https://github.com/karolpiczak/ESC-50/archive/master.zip"
COSWARA = "https://raw.githubusercontent.com/iiscleap/Coswara-Data/master"
# shortcut: 8 of 43 date folders (~0.9 GB streamed); add more dates if the model needs more people
DATES = ["20200803", "20200901", "20200911", "20200919", "20200930", "20201221", "20210523", "20210914"]
# Breathing counts as "noise" so that class also has recordings from the same phones as cough and speech.
CLIPS = {"cough-heavy": "cough", "cough-shallow": "cough", "counting-normal": "speech", "breathing-deep": "noise"}


def save(data, label, name):
    out = RAW / label / f"{name}.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        x = load(io.BytesIO(data))
    except sf.LibsndfileError:
        return 0  # a few crowdsourced uploads are empty or corrupt
    if len(x) < SR // 2:
        return 0
    sf.write(out, x, SR, subtype="PCM_16")
    return 1


def good_clips():
    good = set()
    for clip in CLIPS:
        text = urllib.request.urlopen(f"{COSWARA}/annotations/{clip}_labels.csv", timeout=60).read().decode()
        good |= {name for name, quality in list(csv.reader(text.splitlines()))[1:] if quality.strip() in "12"}
    return good


class Parts(io.RawIOBase):
    """The .tar.gz.aa, .ab, ... pieces read as one stream."""

    def __init__(self, date):
        self.date, self.i, self.cur = date, 0, None

    def readable(self):
        return True

    def readinto(self, buf):
        while True:
            if self.cur is None:
                url = f"{COSWARA}/{self.date}/{self.date}.tar.gz.a{chr(97 + self.i)}"
                try:
                    self.cur = urllib.request.urlopen(url, timeout=60)
                except urllib.error.HTTPError as e:
                    if e.code == 404 and self.i:
                        return 0
                    raise
            n = self.cur.readinto(buf)
            if n:
                return n
            self.cur, self.i = None, self.i + 1


def coswara(date, good):
    n = 0
    with tarfile.open(fileobj=io.BufferedReader(Parts(date), 1 << 20), mode="r|gz") as tar:
        for m in tar:
            p = Path(m.name)
            if m.isfile() and p.stem in CLIPS and f"{p.parent.name}_{p.stem}" in good:
                n += save(tar.extractfile(m).read(), CLIPS[p.stem], f"{p.parent.name}__{p.stem}")
    print(f"Coswara {date}: {n} clips", flush=True)


def esc50():
    if not ESC_ZIP.exists():
        ESC_ZIP.parent.mkdir(parents=True, exist_ok=True)
        part = ESC_ZIP.with_suffix(".part")
        urllib.request.urlretrieve(ESC_URL, part)
        part.rename(ESC_ZIP)
    n = 0
    with zipfile.ZipFile(ESC_ZIP) as z:
        root = z.namelist()[0]
        for r in csv.DictReader(io.StringIO(z.read(f"{root}meta/esc50.csv").decode())):
            label = "cough" if r["category"] == "coughing" else "noise"
            # clips cut from one source recording share src_file, so it plays the role of the person
            n += save(z.read(f"{root}audio/{r['filename']}"), label, f"esc{r['src_file']}__{r['category']}-{r['take']}")
    print(f"ESC-50: {n} clips", flush=True)


AMI = "https://groups.inf.ed.ac.uk/ami"
AMI_ZIP = ROOT / "downloads" / "ami" / "annotations.zip"
CONVERSATION = ROOT / "dataset" / "conversation"
MINUTES = 10
UNAVAILABLE = {"ES2012b", "IS1007d"}      # the server refuses these to some clients; skip them for everyone


def ami_excerpts():
    """For each group of participants, its meetings with their most coughed-in 10 minutes, best first."""
    if not AMI_ZIP.exists():
        AMI_ZIP.parent.mkdir(parents=True, exist_ok=True)
        part = AMI_ZIP.with_suffix(".part")
        urllib.request.urlretrieve(f"{AMI}/AMICorpusAnnotations/ami_public_manual_1.6.2.zip", part)
        part.rename(AMI_ZIP)
    marks = {}
    with zipfile.ZipFile(AMI_ZIP) as z:
        for name in sorted(z.namelist()):
            # scenario meetings only: their four participants never appear in another group
            m = re.fullmatch(r"words/((?:ES|IS|TS)\d{4})(\w)\.\w\.words\.xml", name)
            if not m:
                continue
            for tag in re.findall(r"<(?:w|vocalsound) [^>]*>", z.read(name).decode("latin1")):
                a = dict(re.findall(r'(\w+)="([^"]*)"', tag))
                if "starttime" in a and "endtime" in a and "punc" not in a:
                    marks.setdefault(m[1], {}).setdefault(m[1] + m[2], []).append(
                        (float(a["starttime"]), float(a["endtime"]), a.get("type", "word")))
    for group, meetings in sorted(marks.items()):
        ranked = sorted(((sum(k == "cough" and t <= s < t + MINUTES * 60 for s, _, k in ev), -t, name)
                    for name, ev in meetings.items()
                    for t in range(60, max(61, int(max(e for _, e, _ in ev)) - MINUTES * 60), 60)), reverse=True)
        choices = {}
        for _, t, name in ranked:
            choices.setdefault(name, -t)
        yield group, [(name, start, sorted((s - start, e - start, k) for s, e, k in meetings[name]
                                           if e > start and s < start + MINUTES * 60))
                      for name, start in choices.items()]


def fetch(url, a, b):
    """One byte range. The AMI server answers 503 when it is busy, so wait and try again."""
    for wait in (5, 15, 30, 60, 120, None):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"}),
                                          timeout=120).read()
        except urllib.error.HTTPError as e:
            if e.code != 503 or wait is None:
                raise
            time.sleep(wait)


def ami():
    for group, choices in ami_excerpts():      # one file at a time, to go easy on the server
        if not list(CONVERSATION.glob(f"{group}__*.wav")):
            ami_meeting(group, *next(c for c in choices if c[0] not in UNAVAILABLE))


def ami_meeting(group, name, start, marks):
    out = CONVERSATION / f"{group}__{name}.wav"
    url = f"{AMI}/AMICorpusMirror/amicorpus/{name}/audio/{name}.Array1-01.wav"      # one mic on the table
    head = fetch(url, 0, 43)
    channels, rate, bits = struct.unpack_from("<HIxxxxxxH", head, 22)      # a few meetings are stereo
    assert head[36:40] == b"data" and (rate, bits) == (SR, 16), name
    size = channels * 2
    first = 44 + start * SR * size
    pcm = np.frombuffer(fetch(url, first, first + MINUTES * 60 * SR * size - 1), "<i2")
    pcm = pcm.reshape(-1, channels).mean(axis=1).astype("int16")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        csv.writer(f).writerows([("start", "end", "kind"), *((round(s, 2), round(e, 2), k) for s, e, k in marks)])
    sf.write(out, pcm, SR, subtype="PCM_16")
    print(f"AMI {name}: {len(pcm) / SR / 60:.1f} min, {sum(k == 'cough' for *_, k in marks)} coughs", flush=True)


if __name__ == "__main__":
    good = good_clips()
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(ami), pool.submit(esc50)] + [pool.submit(coswara, d, good) for d in DATES]
        for j in jobs:
            j.result()
    for label in ("cough", "speech", "noise"):
        print(label, len(list((RAW / label).glob("*.wav"))))
