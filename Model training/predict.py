"""Speaker identification from audio.  Usage: python predict.py file.wav [more.wav | folder] [--top 3]

The processing repeats 2.Preprocessing.ipynb and 4.Feature_Extraction.ipynb, in order.
"""
import argparse, io, sys
from pathlib import Path

import joblib
import noisereduce as nr
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
import torchaudio.transforms as T

SR = 16000
MODEL_PATH = Path(__file__).with_name("speaker_model.joblib")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_mfcc = T.MFCC(sample_rate=SR, n_mfcc=13,
               melkwargs={"n_fft": 512, "n_mels": 40, "hop_length": 160}).to(DEVICE)
_centroid = T.SpectralCentroid(sample_rate=SR, n_fft=512, hop_length=160).to(DEVICE)


def preprocess(path):
    """Mono, 16 kHz, noise reduction, silence trim, RMS normalization (notebook 2)."""
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    if sr != SR:
        y = torchaudio.functional.resample(torch.from_numpy(y), sr, SR).numpy()
    if len(y) < SR:
        raise ValueError("audio is shorter than 1 second")
    if np.max(np.abs(y)) < 1e-4:
        raise ValueError("audio is silent")

    # Training ran on GPU, so use noisereduce's torch backend (it also runs on CPU).
    y = nr.reduce_noise(y=y, sr=SR, stationary=True, prop_decrease=0.9,
                        use_torch=True, device=str(DEVICE))

    t = torch.from_numpy(y)
    rms = torch.sqrt(torch.mean(t.unfold(0, 512, 128) ** 2, dim=1) + 1e-9)
    voiced = torch.where(rms >= rms.max() * 10 ** (-25 / 20.0))[0]
    if len(voiced):
        y = y[voiced[0].item() * 128: min(voiced[-1].item() * 128 + 512, len(y))]

    level = np.sqrt(np.mean(y ** 2))
    if level > 1e-6:
        y = np.clip(y * (0.05 / level), -1.0, 1.0)

    # Training features were read from saved 16-bit WAV files.
    buf = io.BytesIO()
    sf.write(buf, y, SR, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return sf.read(buf, dtype="float32")[0]


def extract_features(y):
    """The 60 features (notebook 4)."""
    w = torch.from_numpy(y).to(DEVICE)
    mag = torch.abs(w)
    idx = torch.where(mag >= mag.max() * 0.1)[0]
    if mag.max() == 0 or len(idx) == 0:
        raise ValueError("no usable audio after preprocessing")
    w = w[idx[0]:idx[-1] + 1]
    if w.numel() < 512:
        raise ValueError("not enough audio after trimming")

    with torch.no_grad():
        mfcc = _mfcc(w.unsqueeze(0)).squeeze(0)
        delta = torchaudio.functional.compute_deltas(mfcc)
        frames = w.unfold(0, 400, 160)
        signs = torch.sign(frames)
        zcr = (torch.abs(signs[:, 1:] - signs[:, :-1]) > 0).float().mean(dim=1)
        rms = torch.sqrt(torch.mean(frames ** 2, dim=1) + 1e-8)
        centroid = _centroid(w.unsqueeze(0)).squeeze(0)
        spec = torch.abs(torch.stft(w, n_fft=512, hop_length=160,
                                    window=torch.hann_window(512, device=DEVICE), return_complex=True))
        energy = torch.cumsum(spec, dim=0)
        rolloff = (energy >= 0.85 * energy[-1:, :]).int().argmax(dim=0).float() * (SR / 512.0)
        feats = torch.cat([
            mfcc.mean(dim=1), mfcc.std(dim=1), delta.mean(dim=1), delta.std(dim=1),
            *[v.unsqueeze(0) for x in (zcr, rms, centroid, rolloff) for v in (x.mean(), x.std())],
        ])
    return feats.cpu().numpy()


def load_model(path=MODEL_PATH):
    return joblib.load(path)  # only load model files you trust


def predict(path, model, top=3):
    """Return [(speaker, score), ...], best first."""
    row = pd.DataFrame([extract_features(preprocess(path))], columns=[f"f{i}" for i in range(60)])
    probs = model.predict_proba(row)[0]
    return [(str(model.classes_[i]), float(probs[i])) for i in np.argsort(probs)[::-1][:top]]


def main():
    ap = argparse.ArgumentParser(description="Identify the speaker in WAV files.")
    ap.add_argument("inputs", nargs="+", help="WAV files or folders")
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()

    files = []
    for item in map(Path, args.inputs):
        files += sorted(p for p in item.rglob("*") if p.suffix.lower() == ".wav") if item.is_dir() else [item]
    if not files:
        sys.exit("No WAV files found.")

    model, failed = load_model(), 0
    for f in files:
        try:
            result = predict(f, model, args.top)
        except Exception as e:
            print(f"{f}: ERROR: {e}")
            failed += 1
            continue
        print(f"\n{f}\n  Speaker: {result[0][0]}")
        for name, score in result:
            print(f"    {name:<14} {score:6.1%}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
