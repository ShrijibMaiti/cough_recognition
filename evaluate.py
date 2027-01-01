"""Whole-recording test: play complete recordings of unseen people through the live event rule.

python evaluate.py -> results/recordings.json and cough_rule.json (the rule live.py uses)
Window scores hide what happens in pauses and between words; this counts alarms the way a user would see them.
"""
import json
from pathlib import Path

import joblib
import numpy as np

from audio import SR, WIN, features, load, logmel
from augment import add_noise, echo, mic, rms
from data import CONVERSATION, SEED, SPLIT, files, marks, person_of
from live import QUIET_RMS, EventRule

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
    """(kind, audio, cough spans in seconds or None) for everyone in one split."""
    split = json.loads(SPLIT.read_text())
    mine = [f for f in files() if split[person_of(f)] == part]
    rng = np.random.default_rng(SEED + 7)
    out, coughs, talks = [], [], []
    for f in mine:
        x = load(f)
        if f.parent == CONVERSATION:
            spans = marks(f)["cough"]
            out.append(("conversation", x, spans[np.argsort(spans[:, 0])]))
            talks.append((x, spans))
            continue
        if x.std() < 1e-4:
            continue
        clip = f.stem.split("__")[1]
        kind = ("cough recording" if f.parent.name == "cough" else "counting" if f.parent.name == "speech"
                else "breathing" if clip.startswith("breathing-deep") else "everyday noise")
        out.append((kind, x, None))
        if kind != "everyday noise":
            out.append((f"{kind}, room mic", mic(echo(x, rng), rng).astype("float32"), None))
        if kind == "cough recording":
            coughs.append(one_cough(x))
    for c in coughs:        # a single short cough, 5-20 dB above somebody else's conversation
        while True:
            x, spans = talks[rng.integers(len(talks))]
            s = int(rng.integers(0, len(x) - 8 * SR))
            if not np.any((spans[:, 0] < s / SR + 8) & (spans[:, 1] > s / SR)):
                break
        x, at = x[s:s + 8 * SR].copy(), 4 * SR
        c = echo(c, rng)
        x[at:at + len(c)] += c / rms(c) * rms(x) * 10 ** (rng.uniform(5, 20) / 20)
        out.append(("one cough in conversation", np.clip(x, -1, 1), np.array([[4, 4 + len(c) / SR]])))
    return out


def extract(x, feature):
    """Features of every window, and whether the live detector would treat it as quiet."""
    x = np.pad(x, (0, max(0, WIN - len(x))))
    starts = range(0, len(x) - WIN + 1, int(STEP * SR))
    return np.array([feature(x[i:i + WIN]) for i in starts]), np.array([x[i:i + WIN].std() < QUIET_RMS for i in starts])


def score_all(recs, feature, scorers):
    """Cough score of every window: model name -> one array per recording."""
    out = {name: [] for name in scorers}
    # a generator, so the features of hours of audio are never all in memory
    for X, quiet in joblib.Parallel(n_jobs=3, return_as="generator", pre_dispatch="n_jobs")(
            joblib.delayed(extract)(x, feature) for _, x, _ in recs):
        for name, score in scorers.items():
            out[name].append(np.where(quiet, -1e9, score(X)))
    return out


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
    for (kind, x, spans), s in zip(recs, scores):
        t, starts = alarms(s, *rule)
        r = n.setdefault(kind, {"recordings": 0, "hours": 0.0, "with_event": 0, "false_events": 0, "coughs": 0, "found": 0})
        r["recordings"] += 1
        r["hours"] += len(x) / SR / 3600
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


def main():
    import keras
    val, test = recordings("val"), recordings("test")
    base = joblib.load("cough_classifier.pkl")
    kept = json.loads(Path("results/cnn_metrics.json").read_text())["kept_run"]
    nets = {f"cnn_run{i}": keras.models.load_model(f"results/cnn_run{i}.keras") for i in range(3)}
    groups = [(features, {"random_forest": lambda X: base["random_forest"].predict_proba(X)[:, 0],
                          "svm": lambda X: base["svm"].decision_function(X)[:, 0]}),
              (logmel, {k: lambda X, n=n: n.predict(X, batch_size=256, verbose=0)[:, 0].astype(float) for k, n in nets.items()})]
    results = {"kept": f"cnn_run{kept}", "models": {}}
    on_val, on_test = {}, {}
    for feature, scorers in groups:
        on_val.update(score_all(val, feature, scorers))
        on_test.update(score_all(test, feature, scorers))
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
