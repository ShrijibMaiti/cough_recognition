"""Self-check without hardware or a trained model: python test_live.py"""
import struct
import tempfile
import zlib
from pathlib import Path

import numpy as np

from audio import FEATURE_NAMES, SR, WIN, features, logmel, windows
from augment import add_noise, echo, mic, rms
from evaluate import RULES, alarms, measure
import live
from live import BLOCK, MAGIC, Detector, EventRule, PacketParser, Session
from record import capture, problems


def packet(seq, samples):
    body = struct.pack("<I", seq) + samples.astype("<i2").tobytes()
    return MAGIC + body + struct.pack("<I", zlib.crc32(body))


def test_parser():
    blocks = [np.full(BLOCK, i * 1000) for i in range(4)]
    bad = bytearray(packet(1, blocks[1]))
    bad[50] ^= 0xFF
    stream = b"boot text COU" + packet(0, blocks[0]) + bytes(bad) + packet(2, blocks[2])[:-7] + packet(3, blocks[3])
    for size in (1, 7, 5000):       # however the bytes are chopped up
        p = PacketParser()
        got = [b for i in range(0, len(stream), size) for b in p.feed(stream[i:i + size])]
        assert [round(b[0] * 32768) for b in got] == [0, 3000], size
        assert p.lost == 2
    p.feed(packet(0, blocks[0]))    # board restarted
    assert p.lost == 2


def test_features():
    w = np.random.default_rng(0).normal(0, 0.1, WIN).astype("float32")
    f = features(w)
    assert f.shape == (len(FEATURE_NAMES),) and np.isfinite(f).all()
    assert np.allclose(f, features(w * 0.1), rtol=1e-2, atol=1e-2)      # mic gain must not matter
    assert np.isfinite(features(np.zeros(WIN, "float32"))).all()
    assert logmel(w).shape == (64, 63, 1)      # the input size the CNN was trained on
    assert windows(np.zeros(100)).shape == (1, WIN) and len(windows(np.zeros(SR * 2))) == 3


class FakeModel:
    """Calls anything loud a cough."""
    rule = {"threshold": 0.5, "hop": 0.25, "agree": 2, "combine": "min"}

    def probabilities(self, w):
        return {"cough": 0.9, "noise": 0.05, "speech": 0.05}


def test_events():
    rng = np.random.default_rng(0)
    d = Detector(FakeModel())
    burst = rng.normal(0, 0.2, SR // 4)
    x = np.concatenate([np.zeros(SR * 2), burst, np.zeros(SR * 4), burst, np.zeros(SR * 2)])
    for i in range(0, len(x), BLOCK):
        d.push(x[i:i + BLOCK])
    assert len(d.events) == 2, d.events     # one cough spans several windows but counts once
    assert d.counts["quiet"] > 0


def test_rule_matches_evaluation():
    """evaluate.py counts events in bulk; it must agree with the rule that runs live."""
    rng = np.random.default_rng(0)
    for hop, agree, combine in RULES:
        for threshold in (0.3, 0.7, 0.9):
            s = rng.random(400)
            live, every = EventRule(threshold, hop, agree, combine), round(hop / 0.25)
            got = [(1 + i * 0.25, live.push(1 + i * 0.25, s[i])) for i in range(0, 400, every)]
            t, starts = alarms(s, hop, agree, combine, threshold)
            assert np.allclose([a for a, r in got if r], t) and np.allclose([a for a, r in got if r == "new"], starts)


def test_measure():
    """One cough at 4.0-4.6 s: an alarm beside it is a hit, an alarm elsewhere is false."""
    x, span, rule = np.zeros(SR * 10), np.array([[4.0, 4.6]]), (0.25, 1, "min", 0.5)
    for hot, found, false in ((4.5, 1, 0), (8.0, 0, 1), (None, 0, 0)):
        s = np.zeros(37)        # windows end at 1.00, 1.25, ... 10.00 s
        if hot:
            s[round((hot - 1) / 0.25)] = 1
        m = measure([("k", x, span)], [s], rule)["k"]
        assert (m["found"], m["false_events"]) == (found, false), (hot, m)


def test_augment():
    rng = np.random.default_rng(0)
    w, n = rng.normal(0, 0.1, WIN), rng.normal(0, 0.3, WIN)
    assert abs(20 * np.log10(rms(w) / rms(add_noise(w, n, 10) - w)) - 10) < 0.1
    for f in (echo, mic):
        assert f(w, rng).shape == w.shape and np.isfinite(f(w, rng)).all()
        assert np.isfinite(f(np.zeros(WIN), rng)).all()


def test_record():
    """Real packets with one missing: right length, warm-up dropped, loss noticed, silence reported."""
    p, started = PacketParser(), []
    packets = [packet(i, np.full(BLOCK, i)) for i in range(200) if i != 60]
    x, lost = capture((b for raw in packets for b in p.feed(raw)), p, 1, lambda: started.append(1))
    assert len(x) == SR and lost == 1 and started == [1]
    assert round(x[0] * 32768) == 32        # 0.5 s of warm-up is 32 blocks, rounded up
    assert len(problems(x, lost)) == 2 and problems(np.sin(np.arange(SR)) * 0.5, 0) == []
    try:
        capture(iter([None] * 3), PacketParser(), 1, patience=-1)
        raise AssertionError("a silent board must be reported")
    except TimeoutError:
        pass


def test_event_log():
    """Events reach the file while the session is still running, and survive the file being locked."""
    burst, gap = np.random.default_rng(0).normal(0, 0.2, SR // 4), np.zeros(SR * 3)
    x, rows, old = np.concatenate([gap, burst, gap, burst, gap]), [], live.EVENT_LOG
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "recordings" / "events.csv"

        def blocks():
            for i in range(0, len(x), BLOCK):
                rows.append(len(log.read_text().splitlines()) if log.is_file() else 0)
                if locked and i > SR * 5:
                    live.EVENT_LOG = log            # unlocked after the first event
                yield x[i:i + BLOCK]

        try:
            for locked in (False, True):
                log.unlink(missing_ok=True)
                rows.clear()
                live.EVENT_LOG = Path(tmp) if locked else log       # a folder cannot be opened for writing
                s = Session(blocks(), FakeModel())
                s.run()
                assert s.error is None and s.saved == 2 and s.log_error is None
                assert len(log.read_text().splitlines()) == 3       # header and both events, once each
                assert locked or 2 in rows      # the first event was on disk before the second happened
        finally:
            live.EVENT_LOG = old


if __name__ == "__main__":
    test_parser(); test_features(); test_events(); test_rule_matches_evaluation(); test_measure(); test_augment(); test_record(); test_event_log()
    print("ok")
