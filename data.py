"""Labelled 1 s windows, the fixed train/val/test people, and the noisy copies. Shared by every model."""
import csv
import json
from pathlib import Path

import joblib
import numpy as np

from audio import HOP, LABELS, SR, WIN, load, windows
from augment import add_noise, echo, mic

RAW = Path("dataset/raw")
CONVERSATION = Path("dataset/conversation")
SPLIT = Path("dataset/split.json")      # person -> train/val/test, committed so results stay comparable
SEED = 0
CLASSES = np.array(sorted(LABELS))


def files():
    # explicit order: Windows and Linux sort mixed-case names differently
    return sorted([*RAW.glob("*/*.wav"), *CONVERSATION.glob("*.wav")], key=lambda f: f.as_posix().lower())


def person_of(path):
    return path.stem.split("__")[0]


def marks(path):
    """Timed annotations of a conversation: kind -> array of (start, end)."""
    out = {"word": [], "cough": [], "laugh": []}
    with open(path.with_suffix(".csv")) as f:
        for r in csv.DictReader(f):
            if r["kind"] in out:
                out[r["kind"]].append((float(r["start"]), float(r["end"])))
    return {k: np.array(v).reshape(-1, 2) for k, v in out.items()}


def overlap(spans, t):
    """Seconds of annotated sound inside the window starting at t."""
    return np.clip(np.minimum(spans[:, 1], t + WIN / SR) - np.maximum(spans[:, 0], t), 0, None).sum()


def label_clip(path, level):
    """One label per window of a single-label file; None where the truth is unclear."""
    kind, rel = path.parent.name, level / level.max()
    if kind == "noise":
        return np.where(level > 1e-4, "noise", None)
    # A file called "cough" or "speech" also holds pauses. Near-silence is noise, the in-between part is ambiguous.
    out = np.where(rel >= 0.25, kind, None)
    if kind == "speech":
        out[(rel >= 0.1) & (rel < 0.25)] = "speech"     # word endings: still clearly not a cough
    out[(rel < (0.05 if kind == "cough" else 0.1)) & (level > 1e-4)] = "noise"
    return out


def label_conversation(path, level):
    m, floor = marks(path), np.percentile(level, 10)
    out = np.full(len(level), None, object)
    for i in range(len(level)):
        t = i * HOP / SR
        words = overlap(m["word"], t)
        if len(m["cough"]) and np.any((m["cough"][:, 0] < t + 2) & (m["cough"][:, 1] > t - 1)):
            # annotators used headset mics, so keep only coughs that stand out on the table mic with nobody talking
            if overlap(m["cough"], t) > 0.25 and words < 0.1 and level[i] > 3 * floor:
                out[i] = "cough"
        elif words > 0.4:
            out[i] = "speech"
        elif words == 0:
            out[i] = "noise"
    return out


def read(path):
    """A file's usable windows as 16-bit audio, with labels."""
    w = windows(load(path))
    level = w.std(axis=1)
    rng = np.random.default_rng([SEED, *path.stem.encode()])
    if path.parent == CONVERSATION:
        lab = label_conversation(path, level)
        laugh = marks(path)["laugh"]
        funny = np.array([overlap(laugh, i * HOP / SR) > 0.3 for i in range(len(w))])
        groups = [(lab == "cough", 99), ((lab == "noise") & funny, 30), ((lab == "noise") & ~funny, 50),
                  (lab == "speech", 120)]
    else:
        lab = label_clip(path, level) if level.max() > 1e-4 else np.full(len(w), None, object)
        if path.stem.startswith("esc"):
            groups = [(lab == path.parent.name, 3)]
        else:
            loud = level >= 0.25 * level.max()
            groups = [(loud & (lab != None), 4), (~loud & (lab != None), 4)]       # noqa: E711
    keep = np.concatenate([rng.permutation(np.flatnonzero(g))[:n] for g, n in groups]).astype(int)
    pcm = np.clip(np.round(w[keep] * 32768), -32768, 32767).astype("int16")
    return pcm, lab[keep].astype(str), [person_of(path)] * len(keep), [source(path)] * len(keep)


def source(path):
    if path.parent == CONVERSATION:
        return "ami"
    return "esc" if path.stem.startswith("esc") else "coswara"


class Data:
    def __init__(self):
        parts = joblib.Parallel(n_jobs=-2)(joblib.delayed(read)(f) for f in files())
        self.W = np.concatenate([p[0] for p in parts])
        self.y, self.person, self.source = (np.concatenate([np.array(p[k], dtype=str) for p in parts]) for k in (1, 2, 3))
        split = json.loads(SPLIT.read_text())
        part = np.array([split[p] for p in self.person])
        self.train, self.val, self.test = (np.flatnonzero(part == s) for s in ("train", "val", "test"))

    def mixers(self, part):
        talk = part[(self.source[part] == "ami") & (self.y[part] == "speech")]
        return part[(self.source[part] == "esc") & (self.y[part] == "noise")], talk

    def noisy_copies(self, part, copies, seed):
        """Recipes for room-and-mic versions. Backgrounds come from the same split, so test noise stays unseen."""
        rng = np.random.default_rng(seed)
        noise, talk = self.mixers(part)
        out = []
        for i in part:
            plain = self.source[i] == "esc" and self.y[i] == "noise"
            for _ in range(1 if plain else copies):
                bg = None if plain else rng.choice(talk if self.y[i] == "cough" and rng.random() < 0.4 else noise)
                out.append((i, bg, rng.uniform(0, 25), int(rng.integers(1 << 31))))
        return out

    def test_sets(self, part):
        """name -> recipes: untouched, room and mic imitation, and fixed amounts of background noise."""
        voiced = part[self.y[part] != "noise"]
        bg = np.random.default_rng(SEED + 1).choice(self.mixers(part)[0], len(voiced))
        return {"untouched": [(i, None, 0, None) for i in part], "room_mic": self.noisy_copies(part, 1, SEED + 2),
                **{f"{snr}dB": [(i, b, snr, None) for i, b in zip(voiced, bg)] for snr in (20, 10, 5, 0)}}

    def extract(self, recipes, feature):
        """Features for each recipe (window, background or None, SNR in dB, room seed or None)."""
        return np.array(joblib.Parallel(n_jobs=-2, batch_size=32)(
            joblib.delayed(cook)(self.W[i], None if b is None else self.W[b], snr, seed, feature)
            for i, b, snr, seed in recipes))

    def labels(self, recipes):
        return self.y[[r[0] for r in recipes]]


def cook(w, background, snr, seed, feature):
    w = w / 32768
    rng = None if seed is None else np.random.default_rng(seed)
    if rng is not None and rng.random() < 0.7:
        w = echo(w, rng)
    if background is not None:
        w = add_noise(w, background / 32768, snr)
    if rng is not None:
        w = mic(w, rng)
    return feature(w.astype("float32"))
