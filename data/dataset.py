#!/usr/bin/env python3
"""
PyTorch Dataset for MagicData-RAMC Chinese conversational speech corpus.

Provides:
- Audio loading with librosa/torchaudio
- Mel-spectrogram feature extraction
- Text tokenization using character vocabulary
- Support for both training and inference
"""

import os
import re
import json
import random
from pathlib import Path
from typing import Tuple, Optional, List, Dict

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

# Try to import audio backends
try:
    import torchaudio
    import torchaudio.functional as F
    HAS_TORCHAUDIO = True
except ImportError:
    HAS_TORCHAUDIO = False

try:
    import librosa
    HAS_LIBROSA = True
except ImportError:
    HAS_LIBROSA = False


# ==============================================================================
# Audio Feature Extraction
# ==============================================================================

class MelSpectrogramExtractor:
    """
    Extract log-mel spectrogram features from raw audio.

    Configurable parameters for sample rate, window size, stride, and mel bins.
    Uses torchaudio if available, falls back to librosa.
    """

    def __init__(self,
                 sample_rate: int = 16000,
                 n_mels: int = 80,
                 n_fft: int = 512,       # 512 samples = 32ms at 16kHz
                 hop_length: int = 160,   # 160 samples = 10ms at 16kHz
                 win_length: int = 400,   # 400 samples = 25ms at 16kHz
                 f_min: float = 20.0,
                 f_max: float = 8000.0,
                 normalize: str = 'global',  # 'global', 'utterance', or 'none'
                 global_mean: Optional[float] = None,
                 global_std: Optional[float] = None):
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.f_min = f_min
        self.f_max = f_max
        self.normalize = normalize
        self.global_mean = global_mean
        self.global_std = global_std

        if HAS_TORCHAUDIO:
            self.mel_transform = torchaudio.transforms.MelSpectrogram(
                sample_rate=sample_rate,
                n_mels=n_mels,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                f_min=f_min,
                f_max=f_max,
                power=2.0,
                normalized=False,
            )
        elif not HAS_LIBROSA:
            raise ImportError("Either torchaudio or librosa is required")

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Extract log-mel spectrogram from waveform.

        Args:
            waveform: [1, num_samples] or [num_samples] tensor

        Returns:
            log-mel spectrogram [n_mels, time_frames] tensor
        """
        # Ensure waveform is [1, num_samples]
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)

        if HAS_TORCHAUDIO:
            # Torchaudio mel spectrogram
            mel_spec = self.mel_transform(waveform)  # [1, n_mels, time]

            # Convert to log scale (add small epsilon to avoid log(0))
            mel_spec = torch.log(mel_spec + 1e-6)

            # Remove batch dimension
            mel_spec = mel_spec.squeeze(0)  # [n_mels, time_frames]
        else:
            # Librosa fallback
            audio_np = waveform.squeeze(0).numpy()
            mel_spec = librosa.feature.melspectrogram(
                y=audio_np,
                sr=self.sample_rate,
                n_mels=self.n_mels,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                fmin=self.f_min,
                fmax=self.f_max,
                power=2.0,
            )
            mel_spec = np.log(mel_spec + 1e-6)
            mel_spec = torch.from_numpy(mel_spec).float()

        # Normalize
        if self.normalize == 'utterance':
            mean = mel_spec.mean()
            std = mel_spec.std() + 1e-9
            mel_spec = (mel_spec - mean) / std
        elif self.normalize == 'global' and self.global_mean is not None:
            mel_spec = (mel_spec - self.global_mean) / (self.global_std + 1e-9)

        return mel_spec

    def compute_global_stats(self, dataloader, max_samples: int = 5000):
        """
        Compute global mean and std for normalization from dataset samples.

        Args:
            dataloader: DataLoader yielding (mel_spec, ...)
            max_samples: Maximum number of samples to use
        """
        mel_sum = 0.0
        mel_sq_sum = 0.0
        total_frames = 0

        for i, batch in enumerate(dataloader):
            if i >= max_samples:
                break
            mel_spec = batch[0] if isinstance(batch, (tuple, list)) else batch
            # mel_spec shape: [n_mels, time] or [batch, n_mels, time]
            if mel_spec.dim() == 3:
                mel_spec = mel_spec.view(-1, mel_spec.size(-1))
            mel_sum += mel_spec.sum().item()
            mel_sq_sum += (mel_spec ** 2).sum().item()
            total_frames += mel_spec.numel()

        self.global_mean = mel_sum / total_frames
        self.global_std = np.sqrt(mel_sq_sum / total_frames - self.global_mean ** 2 + 1e-9)

        print(f"Global mean: {self.global_mean:.4f}, std: {self.global_std:.4f}")
        return self.global_mean, self.global_std


# ==============================================================================
# Text Processing
# ==============================================================================

def parse_transcription_text(txt_path: str) -> Tuple[str, List[Tuple[float, float, str]]]:
    """
    Parse a transcription file into clean text and timestamped segments.

    Returns:
        clean_text: Concatenated clean text (without non-verbal markers)
        segments: List of (start_time, end_time, text) tuples
    """
    segments = []
    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('\t')
            if len(parts) < 4:
                continue

            # Parse timestamps [start,end]
            time_str = parts[0].strip('[]')
            try:
                start, end = map(float, time_str.split(','))
            except ValueError:
                continue

            text = parts[3]
            # Remove non-verbal markers
            text = re.sub(r'\[.*?\]', '', text).strip()

            if text:
                segments.append((start, end, text))

    clean_text = ''.join([s[2] for s in segments])
    return clean_text, segments


def text_to_indices(text: str, char2idx: Dict[str, int]) -> List[int]:
    """
    Convert text string to list of character indices.

    Characters not in vocabulary are skipped (with warning on first occurrence).
    """
    indices = []
    for char in text:
        if char in char2idx:
            indices.append(char2idx[char])
    return indices


def indices_to_text(indices: List[int], idx2char: List[str]) -> str:
    """Convert list of character indices back to text string."""
    result = []
    for idx in indices:
        if 0 <= idx < len(idx2char):
            char = idx2char[idx]
            if char != '<blk>':
                result.append(char)
    return ''.join(result)


# ==============================================================================
# Dataset Class
# ==============================================================================

class ChineseASRDataset(Dataset):
    """
    PyTorch Dataset for Chinese conversational speech recognition.

    Each sample is a (mel_spectrogram, text_indices, input_length, target_length) tuple,
    suitable for CTC loss training.
    """

    def __init__(self,
                 audio_dir: str,
                 char2idx: Dict[str, int],
                 sample_rate: int = 16000,
                 n_mels: int = 80,
                 n_fft: int = 512,
                 hop_length: int = 160,
                 win_length: int = 400,
                 max_duration: Optional[float] = None,  # max audio duration in seconds
                 chunk_size: Optional[int] = None,       # fixed time frames for chunking
                 normalize: str = 'utterance',
                 augment: bool = False,
                 global_mean: Optional[float] = None,
                 global_std: Optional[float] = None):
        self.audio_dir = Path(audio_dir)
        self.char2idx = char2idx
        self.sample_rate = sample_rate
        self.max_duration = max_duration
        self.chunk_size = chunk_size
        self.augment = augment

        # Audio feature extractor
        self.feature_extractor = MelSpectrogramExtractor(
            sample_rate=sample_rate,
            n_mels=n_mels,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            normalize=normalize,
            global_mean=global_mean,
            global_std=global_std,
        )

        # Load audio-text pairs
        self.samples = self._load_samples()

        print(f"Loaded {len(self.samples)} audio-text pairs from {audio_dir}")

    def _load_samples(self) -> List[Tuple[str, str, str]]:
        """
        Scan audio directory for WAV/TXT pairs.
        Returns list of (wav_path, txt_path, sample_id) tuples.
        """
        samples = []
        wav_files = sorted(self.audio_dir.glob('*.wav'))

        for wav_path in wav_files:
            txt_path = wav_path.with_suffix('.txt')
            if txt_path.exists():
                sample_id = wav_path.stem
                samples.append((str(wav_path), str(txt_path), sample_id))

        return samples

    def __len__(self) -> int:
        """Return number of samples."""
        return len(self.samples)

    def load_audio(self, wav_path: str) -> torch.Tensor:
        """
        Load audio file and return waveform tensor.

        Returns:
            waveform: [1, num_samples] tensor at target sample rate
        """
        # Prefer librosa for cross-platform compatibility.
        # torchaudio >= 2.11 requires torchcodec which may not be available.
        if HAS_LIBROSA:
            audio, sr = librosa.load(
                wav_path, sr=self.sample_rate, mono=True)
            return torch.from_numpy(audio).unsqueeze(0).float()
        elif HAS_TORCHAUDIO:
            try:
                waveform, sr = torchaudio.load(wav_path)
                if sr != self.sample_rate:
                    waveform = torchaudio.functional.resample(
                        waveform, sr, self.sample_rate)
                return waveform
            except ImportError:
                pass
        raise ImportError("torchaudio or librosa required")

    def _augment_audio(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Apply audio augmentations for robust training.

        Augmentations:
        - Speed perturbation (0.9x - 1.1x)
        - Volume perturbation
        - (Optional) noise addition (when noise data available)
        """
        if not self.augment:
            return waveform

        # Speed perturbation (with probability 0.5)
        if random.random() < 0.5:
            speed_factor = random.uniform(0.9, 1.1)
            orig_length = waveform.size(1)
            try:
                if HAS_TORCHAUDIO:
                    # Resample to change speed
                    new_sr = int(self.sample_rate * speed_factor)
                    waveform = torchaudio.functional.resample(
                        waveform, self.sample_rate, new_sr)
                    # Resample back to original sample rate
                    waveform = torchaudio.functional.resample(
                        waveform, new_sr, self.sample_rate)
                elif HAS_LIBROSA:
                    audio_np = waveform.squeeze(0).numpy()
                    new_sr = int(self.sample_rate * speed_factor)
                    audio_np = librosa.resample(
                        audio_np, orig_sr=self.sample_rate, target_sr=new_sr)
                    audio_np = librosa.resample(
                        audio_np, orig_sr=new_sr, target_sr=self.sample_rate)
                    waveform = torch.from_numpy(audio_np).unsqueeze(0).float()
            except Exception:
                pass
            # Trim/pad to original length
            if waveform.size(1) > orig_length:
                waveform = waveform[:, :orig_length]
            elif waveform.size(1) < orig_length:
                waveform = torch.nn.functional.pad(
                    waveform, (0, orig_length - waveform.size(1)))

        # Volume perturbation (with probability 0.3)
        if random.random() < 0.3:
            vol_factor = 10 ** (random.uniform(-1.0, 0.5) / 20)  # dB scale
            waveform = waveform * vol_factor

        return waveform

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Returns a dictionary containing:
            - mel_spec: [n_mels, time_frames] mel spectrogram
            - text_indices: [target_length] character indices
            - input_length: scalar (time frames)
            - target_length: scalar (num characters)
            - sample_id: string identifier
        """
        wav_path, txt_path, sample_id = self.samples[idx]

        # Load and process audio
        waveform = self.load_audio(wav_path)

        # Apply augmentation (training only)
        waveform = self._augment_audio(waveform)

        # Extract mel spectrogram
        mel_spec = self.feature_extractor(waveform)  # [n_mels, time_frames]

        # Load transcription
        clean_text, _ = parse_transcription_text(txt_path)

        # Convert text to indices
        text_indices = text_to_indices(clean_text, self.char2idx)

        # Handle max_duration cutoff
        if self.max_duration is not None:
            max_frames = int(self.max_duration * self.sample_rate /
                             self.feature_extractor.hop_length)
            if mel_spec.size(1) > max_frames:
                mel_spec = mel_spec[:, :max_frames]
                # Also trim text proportionally (approximate)
                char_ratio = max_frames / mel_spec.size(1) if mel_spec.size(1) > 0 else 1.0
                max_chars = max(1, int(len(text_indices) * char_ratio))
                text_indices = text_indices[:max_chars]

        # Chunking (for fixed-input NPU training)
        if self.chunk_size is not None and mel_spec.size(1) > self.chunk_size:
            # Random start point for training
            if self.augment:
                start = random.randint(0, mel_spec.size(1) - self.chunk_size)
            else:
                start = 0
            mel_spec = mel_spec[:, start:start + self.chunk_size]

        return {
            'mel_spec': mel_spec,
            'text_indices': torch.tensor(text_indices, dtype=torch.long),
            'input_length': torch.tensor(mel_spec.size(1), dtype=torch.long),
            'target_length': torch.tensor(len(text_indices), dtype=torch.long),
            'sample_id': sample_id,
        }


# ==============================================================================
# Collate Function for DataLoader
# ==============================================================================

def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    Collate function for DataLoader. Pads mel spectrograms and text sequences
    to the same length within a batch.

    Handles CTC input requirements:
    - mel_spec: [batch, 1, max_time, n_mels] for NHWC compatibility
    - text_indices: concatenated targets [sum(target_lengths)]
    - input_lengths: [batch] time frames per sample
    - target_lengths: [batch] number of chars per sample
    """
    batch_size = len(batch)

    # Get max dimensions
    max_time = max(item['mel_spec'].size(1) for item in batch)
    n_mels = batch[0]['mel_spec'].size(0)
    max_target_len = max(item['text_indices'].size(0) for item in batch)

    # Padding
    mel_specs = torch.zeros(batch_size, 1, max_time, n_mels)  # NHWC format
    text_padded = torch.zeros(batch_size, max_target_len, dtype=torch.long)
    input_lengths = torch.zeros(batch_size, dtype=torch.long)
    target_lengths = torch.zeros(batch_size, dtype=torch.long)
    sample_ids = []

    for i, item in enumerate(batch):
        t = item['mel_spec'].size(1)
        # Input: [batch, channel=1, time, freq] (for Conv2D NCHW, or use NHWC)
        mel_specs[i, 0, :t, :] = item['mel_spec'].t()  # Transpose to [time, n_mels]
        input_lengths[i] = t

        tl = item['text_indices'].size(0)
        text_padded[i, :tl] = item['text_indices']
        target_lengths[i] = tl

        sample_ids.append(item['sample_id'])

    # Concatenate targets for CTC loss
    text_flat = torch.cat([item['text_indices'] for item in batch])

    return {
        'mel_spec': mel_specs,          # [B, 1, T, F]
        'text_indices': text_padded,    # [B, max_target_len]
        'text_flat': text_flat,         # [sum(target_lengths)]
        'input_lengths': input_lengths, # [B]
        'target_lengths': target_lengths,  # [B]
        'sample_ids': sample_ids,
    }


# ==============================================================================
# DataLoader Factory
# ==============================================================================

def create_dataloaders(data_dir: str,
                       char2idx: Dict[str, int],
                       batch_size: int = 16,
                       num_workers: int = 4,
                       val_split: float = 0.1,
                       max_duration: Optional[float] = 20.0,
                       chunk_size: Optional[int] = None,
                       augment: bool = True,
                       **feature_kwargs) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation DataLoaders.

    Args:
        data_dir: Directory containing WAV and TXT files
        char2idx: Character to index mapping
        batch_size: Batch size for training
        num_workers: Number of dataloader workers
        val_split: Fraction of data for validation
        max_duration: Maximum audio duration in seconds
        chunk_size: Fixed time frames for chunking (None = dynamic)
        augment: Enable audio augmentation for training
        **feature_kwargs: Passed to MelSpectrogramExtractor

    Returns:
        train_loader, val_loader
    """
    # Create full dataset first
    full_dataset = ChineseASRDataset(
        audio_dir=data_dir,
        char2idx=char2idx,
        max_duration=max_duration,
        chunk_size=chunk_size,
        augment=False,  # No augmentation for full dataset scan
        **feature_kwargs,
    )

    # Split indices
    n_total = len(full_dataset)
    n_val = max(1, int(n_total * val_split))
    n_train = n_total - n_val

    indices = list(range(n_total))
    random.seed(42)
    random.shuffle(indices)
    train_indices = indices[:n_train]
    val_indices = indices[n_train:]

    print(f"Train samples: {n_train}, Val samples: {n_val}")

    # Create train dataset (with augmentation)
    train_dataset = ChineseASRDataset(
        audio_dir=data_dir,
        char2idx=char2idx,
        max_duration=max_duration,
        chunk_size=chunk_size,
        augment=augment,
        **feature_kwargs,
    )
    # Override samples with training subset
    train_dataset.samples = [train_dataset.samples[i] for i in train_indices]

    # Create val dataset (no augmentation)
    val_dataset = ChineseASRDataset(
        audio_dir=data_dir,
        char2idx=char2idx,
        max_duration=max_duration,
        chunk_size=chunk_size,
        augment=False,
        **feature_kwargs,
    )
    val_dataset.samples = [val_dataset.samples[i] for i in val_indices]

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=False,
    )

    return train_loader, val_loader


# ==============================================================================
# Main: Quick Test
# ==============================================================================

if __name__ == '__main__':
    import sys

    data_dir = sys.argv[1] if len(sys.argv) > 1 else '../../A_CHINESE_CONVERSATIONAL_SPEECH_CORPUS'
    vocab_path = sys.argv[2] if len(sys.argv) > 2 else '../checkpoints/vocab.json'

    # Load vocabulary
    if os.path.exists(vocab_path):
        with open(vocab_path, 'r', encoding='utf-8') as f:
            vocab = json.load(f)
        char2idx = vocab['char2idx']
    else:
        # Build a simple vocabulary from the data
        from build_vocab import build_vocabulary
        vocab = build_vocabulary(data_dir, vocab_size=5000)
        char2idx = vocab['char2idx']

    # Create dataloaders
    train_loader, val_loader = create_dataloaders(
        data_dir=data_dir,
        char2idx=char2idx,
        batch_size=4,
        num_workers=0,
        val_split=0.2,
        max_duration=30.0,
        augment=True,
    )

    # Test loading
    print("\n--- Testing DataLoader ---")
    batch = next(iter(train_loader))
    print(f"mel_spec shape: {batch['mel_spec'].shape}")  # [B, 1, T, F]
    print(f"text_indices shape: {batch['text_indices'].shape}")
    print(f"input_lengths: {batch['input_lengths']}")
    print(f"target_lengths: {batch['target_lengths']}")
    print(f"Sample IDs: {batch['sample_ids'][:3]}")

    # Test feature extraction
    sample = train_loader.dataset[0]
    print(f"\nSample mel_spec shape: {sample['mel_spec'].shape}")
    print(f"Sample text length: {sample['target_length']}")
    print(f"Sample text (first 50 chars): {indices_to_text(sample['text_indices'].tolist()[:50], vocab['idx2char'])}")
