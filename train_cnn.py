"""Train the CNN used by the dashboard, on the same windows as train.py. Meant for a Colab GPU.

python train_cnn.py -> cough_cnn.keras, results/cnn_run{0,1,2}.keras and results/cnn_metrics.json
Afterwards run evaluate.py, which sets the event rule.
"""
import json

import keras
import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.utils.class_weight import compute_class_weight

from audio import logmel
from data import CLASSES, SEED, Data
from train import OUT, report_sets


def build(shape):
    L = keras.layers
    x = inp = keras.Input(shape)
    for n in (16, 32, 64, 128):
        x = L.Conv2D(n, 3, padding="same", use_bias=False)(x)
        x = L.Activation("relu")(L.BatchNormalization()(x))
        x = L.MaxPooling2D()(x)
    x = L.Dropout(0.4)(L.GlobalAveragePooling2D()(x))
    model = keras.Model(inp, L.Dense(3, activation="softmax")(x))
    model.compile(keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy")
    return model


def main():
    OUT.mkdir(exist_ok=True)
    d = Data()
    print({p: len(getattr(d, p)) for p in ("train", "val", "test")}, flush=True)
    fit = [(i, None, 0, None) for i in d.train] + d.noisy_copies(d.train, 3, SEED)
    check = [(i, None, 0, None) for i in d.val] + d.noisy_copies(d.val, 1, SEED + 3)
    X, Xv = d.extract(fit, logmel), d.extract(check, logmel)
    t, tv = np.searchsorted(CLASSES, d.labels(fit)), np.searchsorted(CLASSES, d.labels(check))
    weight = dict(enumerate(compute_class_weight("balanced", classes=np.arange(3), y=t)))
    sets = d.test_sets(d.test)
    runs, best = [], -1
    for seed in range(3):       # a CNN's score varies from run to run, so report all three
        keras.utils.set_random_seed(seed)
        model = build(X.shape[1:])
        model.fit(X, t, validation_data=(Xv, tv), epochs=60, batch_size=64, class_weight=weight, verbose=2,
                  callbacks=[keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True),
                             keras.callbacks.ReduceLROnPlateau(patience=3)])
        score = float(average_precision_score(tv == 0, model.predict(Xv, verbose=0)[:, 0]))
        runs.append({"validation_cough_average_precision": score,
                     "test": report_sets(d, sets, lambda x: model.predict(x, verbose=0), logmel)})
        print("RUN", seed, score, {k: (round(v["macro_f1"], 3), round(v["cough_recall"], 3),
                                       round(v["cough_false_positive_rate"], 3)) for k, v in runs[-1]["test"].items()}, flush=True)
        model.save(OUT / f"cnn_run{seed}.keras")
        if score > best:        # chosen on validation people, never on the test set
            best, kept = score, seed
            model.save("cough_cnn.keras")
    (OUT / "cnn_metrics.json").write_text(json.dumps({"kept_run": kept, "runs": runs}, indent=2))
    print("DONE")


if __name__ == "__main__":
    main()
