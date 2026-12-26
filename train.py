"""Ön işleme, 3 modelin eğitimi, değerlendirme ve en iyi modelin kaydı."""
import json, math, time
import joblib, numpy as np, pandas as pd, tensorflow as tf
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay)
from common import FEATURES, recon_error

SEED = 42
tf.keras.utils.set_random_seed(SEED)
tf.config.experimental.enable_op_determinism()

df = pd.read_csv("factory_dataset.csv")
normal, anomaly = df[df.Is_Anomaly == 0], df[df.Is_Anomaly == 1]
train, rest = train_test_split(normal, train_size=1050, random_state=SEED)
val, test_n = train_test_split(rest, train_size=150, random_state=SEED)
test = pd.concat([test_n, anomaly])

scaler = StandardScaler().fit(train[FEATURES].values)   # yalnızca eğitim verisi
X_train, X_val, X_test = [scaler.transform(d[FEATURES].values) for d in (train, val, test)]
y_test = test.Is_Anomaly.values
print("Eğitim girdi/hedef:", X_train.shape, X_train.shape)
print("Doğrulama girdi/hedef:", X_val.shape, X_val.shape)
print("Test:", X_test.shape, "anomali:", y_test.sum())

def build():
    L = tf.keras.layers
    return tf.keras.Sequential(
        [tf.keras.Input((len(FEATURES),))]
        + [L.Dense(n, activation="relu") for n in (64, 32, 16)]
        + [L.Dense(3, activation="linear", name="bottleneck")]
        + [L.Dense(n, activation="relu") for n in (16, 32, 64)]
        + [L.Dense(len(FEATURES), activation="linear", name="output")])

base = build(); base.summary()
init = base.get_weights()
manual = sum(i * o + o for i, o in zip((6, 64, 32, 16, 3, 16, 32, 64), (64, 32, 16, 3, 16, 32, 64, 6)))
assert manual == base.count_params(); print("Parametre (elle):", manual)

losses = {"A_MSE": "mse", "B_MAE": "mae", "C_Huber": tf.keras.losses.Huber(delta=1.0)}
models, hist, rows, errs = {}, {}, [], {}
for name, loss in losses.items():
    tf.keras.utils.set_random_seed(SEED)                 # aynı karıştırma sırası
    m = build(); m.set_weights(init)                     # aynı başlangıç ağırlıkları
    m.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss=loss)
    t = time.perf_counter()
    h = m.fit(X_train, X_train, validation_data=(X_val, X_val), epochs=20, batch_size=32, verbose=0)
    secs = time.perf_counter() - t
    thr = float(np.percentile(recon_error(m, X_val), 95))
    e = recon_error(m, X_test); pred = (e > thr).astype(int)
    out = m.predict(X_test, verbose=0)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    row = dict(Model=name, Accuracy=accuracy_score(y_test, pred),
               Precision=precision_score(y_test, pred), Recall=recall_score(y_test, pred),
               F1=f1_score(y_test, pred), Test_MSE=np.mean((X_test - out) ** 2),
               Test_MAE=np.mean(np.abs(X_test - out)),
               Val_MSE=recon_error(m, X_val).mean(), Train_Loss=h.history["loss"][-1],
               Val_Loss=h.history["val_loss"][-1], Time_s=secs, Threshold=thr,
               TN=tn, FP=fp, FN=fn, TP=tp, Iterations=math.ceil(len(X_train) / 32) * 20)
    rows.append(row); models[name], hist[name], errs[name] = m, h.history, e
    for kind in anomaly.Fault_Scenario.unique():
        mask = test.Fault_Scenario.values == kind
        print(name, kind, f"recall={pred[mask].mean():.3f}")

res = pd.DataFrame(rows); res.to_csv("results.csv", index=False)
print(res.T.to_string())

best = res.loc[res.Val_MSE.idxmin(), "Model"]            # seçim doğrulama kümesiyle
thr = float(res.set_index("Model").loc[best, "Threshold"])
model = models[best]
model.save("anomaly_model.keras"); joblib.dump(scaler, "scaler.joblib")
json.dump({"model": best, "threshold": thr, "percentile": 95, "features": FEATURES,
           "huber_delta": 1.0, "seed": SEED}, open("config.json", "w"), indent=2)

before = recon_error(model, X_test)
after = recon_error(tf.keras.models.load_model("anomaly_model.keras"),
                    joblib.load("scaler.joblib").transform(test[FEATURES].values))
assert np.allclose(before, after, atol=1e-7) and np.array_equal(before > thr, after > thr)
print("Seçilen:", best, "| yeniden yükleme eşleşti, maks. fark:", np.abs(before - after).max())

print("Eşik duyarlılığı (yalnızca raporlama):")
for p in (90, 95, 99):
    t = np.percentile(recon_error(model, X_val), p); pr = before > t
    print(p, round(float(t), 4), "precision", round(precision_score(y_test, pr), 3),
          "recall", round(recall_score(y_test, pr), 3),
          "FP", int((pr & (y_test == 0)).sum()), "FN", int((~pr & (y_test == 1)).sum()))

import os; os.makedirs("graphs", exist_ok=True)
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for a, (n, h) in zip(ax, hist.items()):
    a.plot(h["loss"], label="eğitim"); a.plot(h["val_loss"], label="doğrulama")
    a.set_title(n); a.set_xlabel("epoch"); a.set_ylabel("kayıp"); a.legend()
fig.tight_layout(); fig.savefig("graphs/loss_curves.png", dpi=130)
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for a, r in zip(ax, rows):
    ConfusionMatrixDisplay(np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]]),
                           display_labels=["Normal", "Anomali"]).plot(ax=a, colorbar=False)
    a.set_title(r["Model"])
fig.tight_layout(); fig.savefig("graphs/confusion_matrices.png", dpi=130)
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for a, r in zip(ax, rows):
    e = errs[r["Model"]]; bins = np.logspace(np.log10(e.min()), np.log10(e.max()), 40)
    a.hist(e[y_test == 0], bins, alpha=.6, label="normal"); a.hist(e[y_test == 1], bins, alpha=.6, label="anomali")
    a.axvline(r["Threshold"], color="k", ls="--", label="eşik"); a.set_xscale("log")
    a.set_title(r["Model"]); a.set_xlabel("yeniden oluşturma hatası"); a.legend()
fig.tight_layout(); fig.savefig("graphs/error_distributions.png", dpi=130)
