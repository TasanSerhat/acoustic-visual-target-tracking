"""Single-channel Log-Mel spectrogram + lightweight 2D CNN drone audio classifier (v1.4.3)."""

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .processor import AcousticCue, windows_overlap

try:
    import torchaudio  # type: ignore
except ImportError:  # CPU CI or environments without torchaudio use the matching pure-PyTorch STFT fallback.
    torchaudio = None


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    f_min: float = 50.0,
    f_max: float | None = None,
) -> torch.Tensor:
    """Create a standard triangular Mel filterbank matrix of shape (n_fft // 2 + 1, n_mels)."""
    f_max = sample_rate / 2.0 if f_max is None else min(float(f_max), sample_rate / 2.0)
    freqs = np.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1)
    mel_points = np.linspace(_hz_to_mel(np.array([f_min]))[0], _hz_to_mel(np.array([f_max]))[0], n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    fb = np.zeros((len(freqs), n_mels), dtype=np.float32)
    for m in range(n_mels):
        left, center, right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        rising = (freqs - left) / max(center - left, 1e-12)
        falling = (right - freqs) / max(right - center, 1e-12)
        fb[:, m] = np.maximum(0.0, np.minimum(rising, falling))
    return torch.from_numpy(fb)


class LogMelExtractor(nn.Module):
    """Extract 0.5 s 16 kHz Log-Mel features using torchaudio when available or pure PyTorch."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 512,
        hop_length: int = 160,
        n_mels: int = 64,
        f_min: float = 50.0,
        f_max: float = 7500.0,
        use_torchaudio: bool = True,
        normalize: bool = False,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.f_min = f_min
        self.f_max = f_max
        self.normalize = bool(normalize)
        self._mel_transform = None
        if use_torchaudio and torchaudio is not None:
            self._mel_transform = torchaudio.transforms.MelSpectrogram(
                sample_rate=sample_rate,
                n_fft=n_fft,
                hop_length=hop_length,
                n_mels=n_mels,
                f_min=f_min,
                f_max=f_max,
                power=2.0,
            )
        else:
            self.register_buffer("window", torch.hann_window(n_fft))
            self.register_buffer("mel_fb", build_mel_filterbank(sample_rate, n_fft, n_mels, f_min, f_max))

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Accept (batch, samples) or (samples,) float32 waveform and return (batch, 1, n_mels, frames)."""
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        waveform = waveform - waveform.mean(dim=-1, keepdim=True)
        if self.normalize:
            rms = waveform.pow(2).mean(dim=-1, keepdim=True).sqrt()
            waveform = torch.where(rms > 1e-5, waveform / rms.clamp_min(1e-5), waveform)
        if self._mel_transform is not None:
            mel = self._mel_transform(waveform)
        else:
            stft = torch.stft(
                waveform,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                window=self.window,
                return_complex=True,
            )
            power = stft.abs().pow(2.0)  # (batch, freq, frames)
            mel = torch.matmul(power.transpose(1, 2), self.mel_fb).transpose(1, 2)
        log_mel = torch.log(mel.clamp_min(1e-6))
        if self.normalize:
            mean = log_mel.mean(dim=(-2, -1), keepdim=True)
            std = log_mel.std(dim=(-2, -1), keepdim=True, unbiased=False)
            log_mel = (log_mel - mean) / std.clamp_min(1e-4)
        return log_mel.unsqueeze(1)


class DroneAudioCNN(nn.Module):
    """Compact 2D CNN binary classifier (drone vs ambient/background sound).

    Pools across time to 1 while preserving `freq_bins` coarse frequency bands
    so low-frequency rumbles (engines/trains) stay separable from drone harmonics.
    """

    def __init__(self, in_channels: int = 1, dropout: float = 0.25, freq_bins: int = 4) -> None:
        super().__init__()
        self.freq_bins = int(freq_bins)
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((self.freq_bins, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64 * self.freq_bins, 1),
        )

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        """Return raw logits of shape (batch,)."""
        return self.classifier(self.features(log_mel)).squeeze(-1)


@dataclass(frozen=True)
class AudioClassification:
    t_start: float
    t_end: float
    raw_prob: float
    drone_prob: float
    is_drone: bool


class AudioClassifier:
    """Inference wrapper for 0.5 s single-channel drone audio classification."""

    def __init__(
        self,
        weights_path: Path | None = None,
        *,
        sample_rate: int = 16000,
        window_seconds: float = 0.5,
        threshold: float = 0.70,
        smoothing_windows: int = 3,
        device: str = "cpu",
        model: DroneAudioCNN | None = None,
    ) -> None:
        if sample_rate < 1 or window_seconds <= 0:
            raise ValueError("sample_rate and window_seconds must be positive")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        if type(smoothing_windows) is not int or smoothing_windows < 1:
            raise ValueError("smoothing_windows must be a positive integer")
        self.sample_rate = sample_rate
        self.window_samples = int(round(sample_rate * window_seconds))
        self.threshold = float(threshold)
        self.smoothing_windows = smoothing_windows
        self.device = torch.device(device)
        self.metadata: dict = {}

        if model is not None:
            self.model = model.to(self.device)
            self.extractor = LogMelExtractor(sample_rate=sample_rate).to(self.device)
        else:
            if weights_path is None:
                raise ValueError("Provide a local weights_path or an initialized DroneAudioCNN")
            path = Path(weights_path).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(
                    f"Audio classifier weights not found: {path}. Train with scripts/train_audio.py first."
                )
            checkpoint = torch.load(path, map_location=self.device, weights_only=True)
            cfg = checkpoint.get("feature_config", {})
            self.extractor = LogMelExtractor(
                sample_rate=int(cfg.get("sample_rate", sample_rate)),
                n_fft=int(cfg.get("n_fft", 512)),
                hop_length=int(cfg.get("hop_length", 160)),
                n_mels=int(cfg.get("n_mels", 64)),
                f_min=float(cfg.get("f_min", 50.0)),
                f_max=float(cfg.get("f_max", 7500.0)),
                normalize=bool(cfg.get("normalize", False)),
            ).to(self.device)
            model_cfg = checkpoint.get("model_config", {})
            self.model = DroneAudioCNN(
                freq_bins=int(model_cfg.get("freq_bins", 1)),
            ).to(self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.metadata = checkpoint.get("metadata", {})
        self.model.eval()
        self.reset()

    def reset(self) -> None:
        self._prob_history: deque[float] = deque(maxlen=self.smoothing_windows)

    def predict_window(self, samples_1d: np.ndarray, *, t_start: float, t_end: float) -> AudioClassification:
        arr = np.asarray(samples_1d, dtype=np.float32)
        if arr.ndim != 1 or len(arr) != self.window_samples or not np.isfinite(arr).all():
            raise ValueError(f"Expected 1D finite float array of {self.window_samples} samples")
        if t_start < 0 or t_end <= t_start:
            raise ValueError("t_start must be nonnegative and strictly less than t_end")
        with torch.no_grad():
            waveform = torch.from_numpy(arr).to(self.device)
            features = self.extractor(waveform)
            logit = self.model(features)
            raw_prob = float(torch.sigmoid(logit).item())
        self._prob_history.append(raw_prob)
        smoothed = float(np.mean(self._prob_history))
        return AudioClassification(
            t_start=float(t_start),
            t_end=float(t_end),
            raw_prob=raw_prob,
            drone_prob=smoothed,
            is_drone=(smoothed >= self.threshold),
        )


def fuse_cue_with_classification(
    doa_cue: AcousticCue,
    classification: AudioClassification | None,
) -> AcousticCue:
    """Attach drone_prob to a DOA AcousticCue ONLY when their time intervals overlap.

    Non-overlapping classifier and DOA windows are never paired into a Mode B cue.
    """
    if classification is None or not windows_overlap(
        doa_cue.t_start, doa_cue.t_end, classification.t_start, classification.t_end
    ):
        return AcousticCue(
            t_start=doa_cue.t_start,
            t_end=doa_cue.t_end,
            drone_prob=None,
            azimuth_deg=doa_cue.azimuth_deg,
            valid_pairs=doa_cue.valid_pairs,
            rank=doa_cue.rank,
            condition=doa_cue.condition,
            residual_samples=doa_cue.residual_samples,
            valid=False,
        )
    return AcousticCue(
        t_start=max(doa_cue.t_start, classification.t_start),
        t_end=min(doa_cue.t_end, classification.t_end),
        drone_prob=classification.drone_prob,
        azimuth_deg=doa_cue.azimuth_deg,
        valid_pairs=doa_cue.valid_pairs,
        rank=doa_cue.rank,
        condition=doa_cue.condition,
        residual_samples=doa_cue.residual_samples,
        valid=doa_cue.valid,
    )
