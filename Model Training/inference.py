"""Identify a speaker from an audio file using the trained checkpoint."""

import argparse
from pathlib import Path
import sys

import noisereduce as nr
import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch import nn


DEFAULT_CHECKPOINT = Path(__file__).resolve().with_name("best_model.pth")
SAMPLE_RATE = 16_000
N_FFT = 512
HOP_LENGTH = 160


class ResidualMLPBlock(nn.Module):
    def __init__(self, width: int, expansion: int, dropout: float):
        super().__init__()
        hidden = width * expansion
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, hidden)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, width)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x):
        hidden = self.drop1(self.act(self.fc1(self.norm(x))))
        return x + self.drop2(self.fc2(hidden))


class DeepSpeakerResMLP(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, width: int,
                 blocks: int, expansion: int, dropout: float):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, width)
        self.input_act = nn.GELU()
        self.input_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            ResidualMLPBlock(width, expansion, dropout) for _ in range(blocks)
        ])
        self.final_norm = nn.LayerNorm(width)
        self.classifier = nn.Linear(width, num_classes)

    def forward(self, x):
        x = self.input_drop(self.input_act(self.input_proj(x)))
        for block in self.blocks:
            x = block(x)
        return self.classifier(self.final_norm(x))


def preprocess_audio(path: str | Path) -> torch.Tensor:
    """Convert to mono at 16 kHz, denoise, trim and normalize RMS."""
    waveform, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    audio = torch.from_numpy(waveform.mean(axis=1))
    if sample_rate != SAMPLE_RATE:
        audio = torchaudio.functional.resample(audio, sample_rate, SAMPLE_RATE)
    if audio.numel() < N_FFT:
        raise ValueError("Audio must be at least 32 ms long")
    if not torch.isfinite(audio).all() or audio.abs().max() < 1e-6:
        raise ValueError("Audio is silent or contains non-finite samples")

    # The dataset preprocessing notebook used the PyTorch noise gate on CUDA.
    denoised = nr.reduce_noise(
        y=audio.numpy(), sr=SAMPLE_RATE, stationary=True, prop_decrease=0.9,
        use_torch=True, device="cpu",
    )
    audio = torch.as_tensor(denoised, dtype=torch.float32)
    frames = audio.unfold(0, 512, 128)
    frame_rms = (frames.square().mean(dim=1) + 1e-9).sqrt()
    voiced = torch.where(frame_rms >= frame_rms.max() * 10 ** (-25 / 20))[0]
    audio = audio[voiced[0] * 128:voiced[-1] * 128 + 512]
    rms = audio.square().mean().sqrt()
    if rms > 1e-6:
        audio = (audio * (0.05 / rms)).clamp(-1.0, 1.0)
    return audio


class SpeakerRecognizer:
    def __init__(self, checkpoint_path: str | Path = DEFAULT_CHECKPOINT):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.model = DeepSpeakerResMLP(**checkpoint["model_config"])
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        self.labels = {index: label for label, index in checkpoint["label_to_index"].items()}
        state = checkpoint["preprocessor"]
        self.medians = np.asarray(state["medians"], dtype=np.float64)
        self.indicator_indices = np.asarray(state["indicator_indices"], dtype=np.intp)
        self.mean = np.asarray(state["mean"], dtype=np.float64)
        self.std = np.asarray(state["std"], dtype=np.float64)
        self.mfcc = torchaudio.transforms.MFCC(
            sample_rate=SAMPLE_RATE, n_mfcc=13,
            melkwargs={"n_fft": N_FFT, "n_mels": 40, "hop_length": HOP_LENGTH},
        )
        self.centroid = torchaudio.transforms.SpectralCentroid(
            sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH,
        )
        self.window = torch.hann_window(N_FFT)

    @torch.inference_mode()
    def extract_features(self, path: str | Path) -> np.ndarray:
        """Extract f0 through f59 in the same order as the feature notebook."""
        audio = preprocess_audio(path)
        magnitude = audio.abs()
        peak = magnitude.max()
        if peak < 1e-6:
            raise ValueError("Audio has no usable signal after noise reduction")
        active = torch.where(magnitude >= peak * 0.1)[0]
        audio = audio[active[0]:active[-1] + 1]
        if audio.numel() < N_FFT:
            raise ValueError("Audio is too short after trimming silence")

        mfcc = self.mfcc(audio)
        delta = torchaudio.functional.compute_deltas(mfcc)
        frames = audio.unfold(0, 400, HOP_LENGTH)
        signs = frames.sign()
        zcr = (signs[:, 1:] != signs[:, :-1]).float().mean(dim=1)
        rms = (frames.square().mean(dim=1) + 1e-8).sqrt()
        centroid = self.centroid(audio)
        spectrum = torch.stft(
            audio, n_fft=N_FFT, hop_length=HOP_LENGTH, window=self.window,
            return_complex=True,
        ).abs()
        cumulative = spectrum.cumsum(dim=0)
        rolloff_bins = (cumulative >= 0.85 * cumulative[-1:]).int().argmax(dim=0)
        rolloff = rolloff_bins.float() * (SAMPLE_RATE / N_FFT)

        statistics = [mfcc.mean(dim=1), mfcc.std(dim=1), delta.mean(dim=1), delta.std(dim=1)]
        for values in (zcr, rms, centroid, rolloff):
            # Single-frame standard deviations are imputed by the checkpoint.
            std = values.std() if values.numel() > 1 else values.new_tensor(float("nan"))
            statistics.extend((values.mean().reshape(1), std.reshape(1)))
        return torch.cat(statistics).numpy()

    @torch.inference_mode()
    def predict_features(self, features: np.ndarray, top_k: int = 3) -> list[tuple[str, float]]:
        """Return ranked speaker labels and softmax scores for one feature vector."""
        if not 1 <= top_k <= len(self.labels):
            raise ValueError(f"top_k must be between 1 and {len(self.labels)}")
        features = np.asarray(features, dtype=np.float64)
        if features.shape != self.medians.shape or np.isinf(features).any():
            raise ValueError(f"Expected {self.medians.size} features with no infinite values")
        missing = np.isnan(features)
        imputed = np.where(missing, self.medians, features)
        augmented = np.concatenate((imputed, missing[self.indicator_indices]))
        standardized = ((augmented - self.mean) / self.std).astype(np.float32)
        logits = self.model(torch.from_numpy(standardized).unsqueeze(0))
        scores, indices = logits.softmax(dim=1).squeeze(0).topk(top_k)
        return [(self.labels[index], score) for index, score in zip(indices.tolist(), scores.tolist())]

    def predict(self, path: str | Path, top_k: int = 3) -> list[tuple[str, float]]:
        return self.predict_features(self.extract_features(path), top_k)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, nargs="+", help="Audio files to classify")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
                        help="Checkpoint path (defaults to best_model.pth next to this script)")
    parser.add_argument("--top-k", type=int, default=3, help="Number of speakers to show (default 3)")
    args = parser.parse_args()

    try:
        recognizer = SpeakerRecognizer(args.checkpoint)
    except (OSError, RuntimeError, KeyError) as error:
        parser.error(f"Cannot load checkpoint {args.checkpoint}: {error}")
    if not 1 <= args.top_k <= len(recognizer.labels):
        parser.error(f"--top-k must be between 1 and {len(recognizer.labels)}")

    status = 0
    for path in args.audio:
        try:
            predictions = recognizer.predict(path, args.top_k)
        except (OSError, ValueError, sf.LibsndfileError) as error:
            print(f"{path}: {error}", file=sys.stderr)
            status = 1
            continue
        print(path)
        for rank, (speaker, score) in enumerate(predictions, start=1):
            print(f"  {rank}. {speaker}  {score:.2%}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
