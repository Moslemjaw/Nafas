"""Run the Nafas cough and lung models on a Raspberry Pi (or any computer).

  python pi/nafas_pi.py download          # get the lung model from GitHub Releases (cough model is in the repo)
  python pi/nafas_pi.py test              # load both models and run a quick check
  python pi/nafas_pi.py file sound.wav    # coughs (1 s windows) and lung sounds (4 s windows) in a recording
  python pi/nafas_pi.py mic               # live from a USB microphone (Ctrl + C to stop)

Both .pkl files are checked against their SHA-256 before loading, so a changed file is refused.
"""
import argparse
import hashlib
import pickle
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODELS = {
    "cough": {
        "path": ROOT / "pickles" / "nafas_cough_model.pkl",
        "sha256": "3cff20b323d22136f2a95a0984502dcfee2306267b06e1d37a40c329fe200cb7",
        "url": "https://github.com/Moslemjaw/Nafas/raw/main/pickles/nafas_cough_model.pkl",
    },
    "lung": {
        "path": ROOT / "pickles" / "nafas_lung_model.pkl",
        "sha256": "9b4fb9fb07fef5273ec3662ec95caea7fa6bf9a3cb7c977059fdfdbdfbc42e1c",
        "url": "https://github.com/Moslemjaw/Nafas/releases/download/v1.0/nafas_lung_model.pkl",
    },
}
SR = 16000


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download():
    for name, m in MODELS.items():
        if m["path"].exists() and sha256(m["path"]) == m["sha256"]:
            print(f"{name}: already here")
            continue
        print(f"{name}: downloading {m['url']}")
        tmp = m["path"].with_suffix(".part")
        urllib.request.urlretrieve(m["url"], tmp)
        if sha256(tmp) != m["sha256"]:
            tmp.unlink()
            sys.exit(f"{name}: downloaded file does not match its SHA-256, refused")
        tmp.replace(m["path"])
        print(f"{name}: ok")


def load(name):
    import torch  # noqa: F401  (the pickles hold torch modules)
    m = MODELS[name]
    if not m["path"].exists():
        sys.exit(f"{m['path'].name} is missing: run  python pi/nafas_pi.py download")
    if sha256(m["path"]) != m["sha256"]:
        sys.exit(f"{m['path'].name} does not match its SHA-256, refused to load")
    with open(m["path"], "rb") as f:
        d = pickle.load(f)
    d["model"].eval()
    return d


def logmel(y, f):
    import librosa
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=f["n_fft"], hop_length=f["hop"],
                                         n_mels=f["n_mels"], fmin=f["fmin"], fmax=f["fmax"])
    return np.log(mel + f["log_eps"]).astype(np.float32)


def fit(y, n):
    """Repeat a short clip to n samples, or take the middle of a long one (as in training)."""
    if len(y) == 0:
        return np.zeros(n, np.float32)
    if len(y) < n:
        return np.tile(y, n // len(y) + 1)[:n]
    s = (len(y) - n) // 2
    return y[s:s + n]


class Nafas:
    def __init__(self):
        import torch
        torch.set_num_threads(4)
        self.torch = torch
        self.cough = load("cough")
        self.lung = load("lung")
        self.lung_mean = None  # running per-band mean for recording normalization

    def cough_prob(self, y):
        """y: 1 s of 16 kHz mono audio -> probability of a cough."""
        c = self.cough
        x = logmel(fit(y, SR), c["features"])
        x = (x - c["mean"].numpy().reshape(-1, 1)) / c["std"].numpy().reshape(-1, 1)
        with self.torch.no_grad():
            logit = c["model"](self.torch.from_numpy(x)[None, None].float())
        return float(self.torch.sigmoid(logit).item())

    def lung_feats(self, y):
        return logmel(fit(y, SR * self.lung["features"]["seconds"]), self.lung["features"])

    def lung_class(self, x, rec_mean=None):
        """x: log-mel of one 4 s window -> (label, probabilities)."""
        L = self.lung
        if L.get("recording_norm"):
            if rec_mean is None:
                rec_mean = x.mean(axis=1, keepdims=True)
            x = x - rec_mean
        x = (x - L["mean"].numpy().reshape(-1, 1)) / L["std"].numpy().reshape(-1, 1)
        with self.torch.no_grad():
            p = self.torch.softmax(L["model"](self.torch.from_numpy(x)[None, None].float()), 1)[0].numpy()
        return L["labels"][int(p.argmax())], p


def run_file(path):
    import librosa
    nf = Nafas()
    y, _ = librosa.load(path, sr=SR, mono=True)
    print(f"{path}: {len(y) / SR:.1f} s")
    thr = nf.cough["threshold"]
    coughs = []
    for start in range(0, max(1, len(y) - SR + 1), SR // 2):        # 1 s windows, 0.5 s apart
        p = nf.cough_prob(y[start:start + SR])
        if p >= thr:
            coughs.append((start / SR, p))
    print(f"coughs (threshold {thr:.2f}): {len(coughs)}")
    for t, p in coughs:
        print(f"  {t:6.1f} s   p={p:.2f}")
    win = SR * nf.lung["features"]["seconds"]
    chunks = [y[s:s + win] for s in range(0, max(1, len(y) - win + 1), win)]
    feats = [nf.lung_feats(c) for c in chunks]
    rec_mean = np.mean([f.mean(axis=1) for f in feats], axis=0).reshape(-1, 1)  # whole-recording mean
    print("lung sounds (4 s windows):")
    for i, f in enumerate(feats):
        label, p = nf.lung_class(f, rec_mean)
        print(f"  {i * 4:6d} s   {label:8s} " + " ".join(f"{l}={q:.2f}" for l, q in zip(nf.lung["labels"], p)))


def run_mic():
    import sounddevice as sd
    nf = Nafas()
    thr = nf.cough["threshold"]
    buf, feats = [], []
    print("listening (Ctrl + C to stop)")
    with sd.InputStream(samplerate=SR, channels=1, dtype="float32") as stream:
        while True:
            y, _ = stream.read(SR)
            y = y[:, 0]
            p = nf.cough_prob(y)
            print(f"{time.strftime('%H:%M:%S')}  cough p={p:.2f}" + ("   <-- COUGH" if p >= thr else ""))
            buf.append(y)
            if len(buf) == nf.lung["features"]["seconds"]:
                f = nf.lung_feats(np.concatenate(buf))
                buf = []
                feats = (feats + [f.mean(axis=1)])[-30:]               # running mean over the last ~2 min
                label, _ = nf.lung_class(f, np.mean(feats, axis=0).reshape(-1, 1))
                print(f"{time.strftime('%H:%M:%S')}  lung: {label}")


def self_test():
    t = time.time()
    nf = Nafas()
    print(f"models loaded in {time.time() - t:.1f} s")
    rng = np.random.default_rng(0)
    quiet = (rng.standard_normal(SR * 4) * 1e-3).astype(np.float32)
    t = time.time()
    p = nf.cough_prob(quiet[:SR])
    t1 = time.time() - t
    t = time.time()
    label, _ = nf.lung_class(nf.lung_feats(quiet))
    t2 = time.time() - t
    print(f"cough model: {nf.cough['name']}  (threshold {nf.cough['threshold']:.2f})")
    print(f"  quiet noise -> p={p:.2f}  ({t1 * 1000:.0f} ms)")
    print(f"lung model:  {nf.lung['name']}")
    print(f"  quiet noise -> {label}  ({t2 * 1000:.0f} ms)")
    print("OK" if p < nf.cough["threshold"] else "WARNING: quiet noise was called a cough")


def main():
    ap = argparse.ArgumentParser(description="Nafas models on the Raspberry Pi")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download")
    sub.add_parser("test")
    f = sub.add_parser("file")
    f.add_argument("wav")
    sub.add_parser("mic")
    a = ap.parse_args()
    {"download": download, "test": self_test, "mic": run_mic,
     "file": lambda: run_file(a.wav)}[a.cmd]()


if __name__ == "__main__":
    main()
