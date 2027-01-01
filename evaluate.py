"""Whole-recording test: play complete recordings of unseen people through the live event rule.

python evaluate.py -> results/recordings.json and cough_rule.json (the rule live.py uses)
Window scores hide what happens in pauses and between words; this counts alarms the way a user would see them.
"""
import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import soundfile as sf

from audio import SR, WIN, features, load, logmel
from augment import add_noise, echo, mic, rms
from data import CONVERSATION, SEED, SPLIT, files, marks, person_of
from live import QUIET_RMS, EventRule

SCORES = Path("results/scores")      # window scores of every model, rebuilt on each full run
STEP = 0.25     # finest window spacing tried; coarser rules skip windows
RULES = [(0.5, 1, "min"), (0.5, 2, "min"), (0.5, 2, "mean"), (0.25, 1, "min"), (0.25, 2, "min"), (0.25, 3, "min"),
         (0.25, 4, "min"), (0.25, 2, "mean"), (0.25, 3, "mean"), (0.25, 4, "mean")]
THRESHOLDS = np.concatenate([np.arange(0.05, 0.95, 0.05), [0.95, 0.97, 0.98, 0.99, 0.995, 0.999]])
FALSE_KINDS = ["conversation", "counting", "breathing", "everyday noise"]
COUGH_KINDS = ["cough recording", "cough recording, room mic", "one cough in conversation"]
MAX_FALSE_PER_HOUR = 20     # averaged over FALSE_KINDS on validation people


def one_cough(x):
    """The 0.6 s around the loudest moment of a cough recording, faded at the edges."""
    k = int(np.argmax(np.convolve(x ** 2, np.ones(800), "same")))
    c = x[max(0, k - SR // 5):max(0, k - SR // 5) + int(0.6 * SR)].copy()
    fade = min(400, len(c) // 2)
    c[:fade] *= np.linspace(0, 1, fade)
    c[-fade:] *= np.linspace(1, 0, fade)
    return c


def recordings(part):
    """Yields (kind, audio, cough spans in seconds or None) for everyone in one split, one recording at a time."""
    split = json.loads(SPLIT.read_text())
    rng = np.random.default_rng(SEED + 7)
    coughs, talks = [], []
    for f in files():
        if split[person_of(f)] != part:
            continue
        x = load(f)
        if f.parent == CONVERSATION:
            spans = marks(f)["cough"]
            talks.append((f, len(x), spans))
            yield "conversation", pcm16(x), spans[np.argsort(spans[:, 0])]
            continue
        if x.std() < 1e-4:
            continue
        clip = f.stem.split("__")[1]
        kind = ("cough recording" if f.parent.name == "cough" else "counting" if f.parent.name == "speech"
                else "breathing" if clip.startswith("breathing-deep") else "everyday noise")
        yield kind, pcm16(x), None
        if kind != "everyday noise":
            yield f"{kind}, room mic", pcm16(mic(echo(x, rng), rng)), None
        if kind == "cough recording":
            coughs.append(one_cough(x))
    for c in coughs:        # a single short cough, 5-20 dB above somebody else's conversation
        while True:
            f, n, spans = talks[rng.integers(len(talks))]
            s = int(rng.integers(0, n - 8 * SR))
            if not np.any((spans[:, 0] < s / SR + 8) & (spans[:, 1] > s / SR)):
                break
        x, at = sf.read(f, start=s, frames=8 * SR, dtype="float32")[0], 4 * SR
        c = echo(c, rng)
        x[at:at + len(c)] += c / rms(c) * rms(x) * 10 ** (rng.uniform(5, 20) / 20)
        yield "one cough in conversation", pcm16(x), np.array([[4, 4 + len(c) / SR]])


def pcm16(x):
    """Half the memory of float32, and what the ESP32 sends anyway."""
    return np.clip(np.round(x * 32768), -32768, 32767).astype("int16")


def score_all(recs, feature, scorers):
    """(model name -> one array of cough scores per recording, the recordings without their audio)."""
    out, infos = {name: [] for name in scorers}, []
    for kind, x, spans in recs:
        infos.append((kind, len(x), spans))
        x = np.pad(x, (0, max(0, WIN - len(x))))
        starts, parts = range(0, len(x) - WIN + 1, int(STEP * SR)), {name: [] for name in scorers}
        for i in range(0, len(starts), 128):        # small batches: a long meeting never has all its features in memory
            w = [x[j:j + WIN].astype("float32") / 32768 for j in starts[i:i + 128]]
            X, quiet = np.array([feature(v) for v in w]), np.array([v.std() < QUIET_RMS for v in w])
            for name, score in scorers.items():
                parts[name].append(np.where(quiet, -1e9, score(X)))     # the live detector skips quiet windows
        for name in scorers:
            out[name].append(np.concatenate(parts[name]))
    return out, infos


def alarms(s, hop, agree, combine, threshold):
    """Alarm times and event start times; the fast equivalent of live.EventRule (test_live.py checks they agree)."""
    k = round(hop / STEP)
    s = s[::k]
    if len(s) < agree:
        return np.array([]), np.array([])
    v = np.lib.stride_tricks.sliding_window_view(s, agree)
    v = v.min(axis=1) if combine == "min" else v.mean(axis=1)
    t = (np.flatnonzero(v >= threshold) + agree - 1) * hop + WIN / SR
    return t, t[np.diff(t, prepend=-1e9) > EventRule.MERGE]


def measure(recs, scores, rule):
    """Per kind: share of recordings or coughs that raised an event, and false events per hour."""
    late = 1.1 + (rule[1] - 1) * rule[0]        # the last window touching a cough ends about 1 s after it
    n = {}
    for (kind, samples, spans), s in zip(recs, scores):
        t, starts = alarms(s, *rule)
        r = n.setdefault(kind, {"recordings": 0, "hours": 0.0, "with_event": 0, "false_events": 0, "coughs": 0, "found": 0})
        r["recordings"] += 1
        r["hours"] += samples / SR / 3600
        r["with_event"] += len(starts) > 0
        if spans is None:
            r["false_events"] += len(starts)
            continue
        found = [bool(np.any((t >= a) & (t <= b + late))) for a, b in spans]
        r["coughs"] += len(found)
        r["found"] += sum(found)
        r["false_events"] += sum(not any(a - 0.3 <= e <= b + late for a, b in spans) for e in starts)
    for kind, r in n.items():
        if r["coughs"]:
            r["coughs_found"] = r["found"] / r["coughs"]
        r["share_with_event"] = r["with_event"] / r["recordings"]
        r["false_per_hour"] = r["false_events"] / r["hours"]
    return n


def summary(m):
    """(mean cough detection, mean false events per hour), every kind counting equally."""
    hit = [m[k].get("coughs_found", m[k]["share_with_event"]) for k in COUGH_KINDS]
    return float(np.mean(hit)), float(np.mean([m[k]["false_per_hour"] for k in FALSE_KINDS]))


def choose(recs, scores, thresholds):
    """Every rule at the threshold that finds most coughs within the false-alarm limit."""
    table = []
    for r in RULES:
        points = [(*summary(measure(recs, scores, (*r, t))), float(t)) for t in thresholds]
        ok = [p for p in points if p[1] <= MAX_FALSE_PER_HOUR] or [min(points, key=lambda p: p[1])]
        hit, false, t = max(ok)
        table.append({"hop": r[0], "agree": r[1], "combine": r[2], "threshold": t, "coughs_found": hit, "false_per_hour": false})
    inside = [r for r in table if r["false_per_hour"] <= MAX_FALSE_PER_HOUR] or table
    return max(inside, key=lambda r: r["coughs_found"]), table


def as_tuple(r):
    return r["hop"], r["agree"], r["combine"], r["threshold"]


def baseline_scorers():
    base = joblib.load("cough_classifier.pkl")
    return {"random_forest": lambda X: base["random_forest"].predict_proba(X)[:, 0],
            "svm": lambda X: base["svm"].decision_function(X)[:, 0]}


def cnn_scorers():
    import keras
    nets = {f"cnn_run{i}": keras.models.load_model(f"results/cnn_run{i}.keras") for i in range(3)}
    return {k: lambda X, n=n: np.asarray(n(X, training=False))[:, 0].astype(float) for k, n in nets.items()}


FAMILIES = {"baselines": (features, baseline_scorers), "cnn": (logmel, cnn_scorers)}


def score_to_file(family, part):
    feature, load_scorers = FAMILIES[family]
    SCORES.mkdir(parents=True, exist_ok=True)
    joblib.dump(score_all(recordings(part), feature, load_scorers()), SCORES / f"{family}_{part}.pkl")
    print(family, part, "scored", flush=True)


def main():
    """python evaluate.py does everything; "score FAMILY PART" and "choose" run single steps, for example in parallel."""
    if sys.argv[1:2] == ["score"]:
        return score_to_file(*sys.argv[2:])
    if sys.argv[1:] != ["choose"]:
        for family in FAMILIES:
            for part in ("val", "test"):        # separate processes, so each gives its memory back
                subprocess.run([sys.executable, __file__, "score", family, part], check=True)
    kept = json.loads(Path("results/cnn_metrics.json").read_text())["kept_run"]
    results = {"kept": f"cnn_run{kept}", "models": {}}
    on_val, on_test, infos = {}, {}, {}
    for family in FAMILIES:
        for part, scores in (("val", on_val), ("test", on_test)):
            got, infos[part] = joblib.load(SCORES / f"{family}_{part}.pkl")
            scores.update(got)
    val, test = infos["val"], infos["test"]
    for name, sv in on_val.items():
        st = on_test[name]
        usable = np.concatenate(sv)
        usable = usable[usable > -1e8]
        thresholds = THRESHOLDS if name != "svm" else np.quantile(usable, np.linspace(0.5, 0.999, 30))
        rule, table = choose(val, sv, thresholds)
        m = measure(test, st, as_tuple(rule))
        results["models"][name] = {"rule": rule, "validation_rules": table, "test": m, "test_summary": summary(m)}
        print(name, rule, "TEST", summary(m), flush=True)
        if name == f"cnn_run{kept}":
            Path("cough_rule.json").write_text(json.dumps({k: rule[k] for k in ("threshold", "hop", "agree", "combine")}))
    Path("results/recordings.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
