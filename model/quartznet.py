#!/usr/bin/env python3
"""
QuartzNet-style Fully Convolutional Model for Chinese Speech Recognition.

This model is explicitly designed for i.MX 8M Plus NPU compatibility:
- All operations are Conv2D, DepthwiseConv2D, BatchNorm, ReLU, Add (residual)
- NO LSTM/GRU/Swish/GELU/attention — all ops map directly to NPU
- Depthwise separable convolutions for parameter efficiency
- CTC output for character-level alignment

Model size target: ~5M parameters, < 10MB when INT8 quantized.

Architecture overview:
    Input: mel spectrogram [B, 1, n_mels, time_frames]
    → Stem Conv (stride=2 for time reduction)
    → Stack of Jasper blocks (depthwise separable convs with residuals)
    → Frequency pooling (collapse mel bins)
    → Output projections → CTC logits [B, time', vocab_size]

Reference: QuartzNet (NVIDIA, 2020), Jasper (NVIDIA, 2019)
"""

import math
from typing import List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# Building Blocks
# ==============================================================================

class MaskedConv2d(nn.Conv2d):
    """
    Conv2d with optional sequence length masking support.
    Used for proper padding in time domain.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, x: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = super().forward(x)
        if mask is not None:
            # Apply mask: zero out padded regions
            # mask shape: [B, 1, 1, T] — broadcast to output shape
            if x.size(-1) > mask.size(-1):
                mask = F.pad(mask, (0, x.size(-1) - mask.size(-1)))
            x = x * mask
        return x


class JasperBlock(nn.Module):
    """
    Jasper/QuartzNet residual block with depthwise separable convolution.

    Structure:
        Input → Pointwise Conv (1x1) → BN → ReLU
              → Depthwise Conv (Kx1) → BN → ReLU
              → Pointwise Conv (1x1) → BN
              → Add residual → ReLU → Output

    The first block in a group may have stride > 1 for time reduction.
    When in_channels != out_channels, the residual uses a 1x1 projection.

    All convolutions use kernel (kernel_size, 1) — operating along time only.

    NPU Compatibility: ✓ (all ops map to NPU delegate)
    """

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: int,
                 stride: int = 1,
                 dilation: int = 1,
                 dropout: float = 0.0,
                 use_residual: bool = True):
        super().__init__()

        padding = ((kernel_size - 1) * dilation) // 2

        # Pointwise expansion
        self.conv1 = MaskedConv2d(
            in_channels, out_channels, kernel_size=1,
            stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)

        # Depthwise convolution (operates along time dimension)
        self.conv2 = MaskedConv2d(
            out_channels, out_channels,
            kernel_size=(kernel_size, 1),
            stride=(stride, 1),
            padding=(padding, 0),
            groups=out_channels,  # depthwise
            dilation=(dilation, 1),
            bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Pointwise projection
        self.conv3 = MaskedConv2d(
            out_channels, out_channels, kernel_size=1,
            stride=1, padding=0, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)

        # Residual connection
        self.use_residual = use_residual
        if use_residual:
            if in_channels != out_channels or stride > 1:
                self.residual = nn.Sequential(
                    MaskedConv2d(in_channels, out_channels, kernel_size=1,
                                 stride=(stride, 1), bias=False),
                    nn.BatchNorm2d(out_channels),
                )
            else:
                self.residual = nn.Identity()

        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [B, C, H, W] feature map
            mask: [B, 1, 1, W] optional time-domain mask
        Returns:
            [B, out_channels, H, W'] feature map
        """
        residual = x

        # Main branch
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = F.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        # Residual
        if self.use_residual:
            res = self.residual(residual)
            out = out + res

        out = F.relu(out)
        out = self.dropout(out)

        return out


# ==============================================================================
# QuartzNet Encoder
# ==============================================================================

class QuartzNetEncoder(nn.Module):
    """
    QuartzNet-style fully convolutional encoder for speech recognition.

    Converts mel spectrograms to high-level acoustic features
    suitable for CTC classification.

    Args:
        n_mels: Number of mel frequency bins (input height)
        vocab_size: Number of output classes (characters + CTC blank)
        config: List of (out_channels, kernel_size, num_blocks, stride, dilation)
                tuples defining the block configuration
        dropout: Dropout probability in Jasper blocks
    """

    # Default configuration (QuartzNet 5x5 variant, ~5M params)
    DEFAULT_CONFIG = [
        # (out_ch, kernel, n_blocks, stride, dilation)
        (128, 11, 5, 1, 1),   # B1
        (128, 13, 5, 1, 1),   # B2
        (256, 15, 5, 2, 1),   # B3 (stride 2: time reduction)
        (256, 17, 3, 1, 1),   # B4
        (256, 19, 3, 2, 1),   # B5 (stride 2: time reduction)
        (512, 21, 3, 1, 1),   # B6
    ]

    # Smaller config for faster training / smaller model (~3M params)
    SMALL_CONFIG = [
        (128, 11, 3, 1, 1),
        (128, 13, 3, 2, 1),
        (256, 15, 5, 1, 1),
        (256, 17, 3, 2, 1),
        (256, 19, 3, 1, 1),
    ]

    def __init__(self,
                 n_mels: int = 80,
                 vocab_size: int = 5000,
                 config: Optional[List[Tuple[int, int, int, int, int]]] = None,
                 dropout: float = 0.1):
        super().__init__()

        self.n_mels = n_mels
        self.vocab_size = vocab_size

        if config is None:
            config = self.DEFAULT_CONFIG

        # Stem convolution: initial feature extraction with time reduction
        self.stem = nn.Sequential(
            MaskedConv2d(1, 128, kernel_size=(3, 3), stride=(1, 2),
                         padding=(1, 1), bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
        )
        # After stem: [B, 128, n_mels, T/2]

        # Jasper blocks
        in_channels = 128
        self.blocks = nn.ModuleList()
        self.time_reduction = 2  # stem already reduced by 2

        for blk_idx, (out_ch, kernel, n_blocks, stride, dilation) in enumerate(config):
            for i in range(n_blocks):
                blk_stride = stride if i == 0 else 1
                self.blocks.append(
                    JasperBlock(
                        in_channels=in_channels if i == 0 else out_ch,
                        out_channels=out_ch,
                        kernel_size=kernel,
                        stride=blk_stride,
                        dilation=dilation,
                        dropout=dropout,
                        use_residual=True,
                    )
                )
                if i == 0 and blk_stride > 1:
                    self.time_reduction *= blk_stride
            in_channels = out_ch

        # After all blocks: frequency pooling (collapse mel dimension)
        # Adaptive average pooling reduces [B, C, n_mels, T'] → [B, C, 1, T']
        self.freq_pool = nn.AdaptiveAvgPool2d((1, None))

        # Output projection
        self.output_conv = nn.Sequential(
            MaskedConv2d(in_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            MaskedConv2d(in_channels, vocab_size, kernel_size=1, bias=True),
        )

        # Initialize weights
        self._init_weights()

        # Count parameters
        n_params = sum(p.numel() for p in self.parameters())
        print(f"QuartzNetEncoder: {n_params:,} parameters "
              f"(time reduction: {self.time_reduction}x)")

    def _init_weights(self):
        """Initialize convolution weights with Kaiming uniform."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Mel spectrogram [B, 1, n_mels, T]
               or [B, n_mels, T] (will add channel dim)

        Returns:
            logits: [B, T', vocab_size] CTC log-probabilities
        """
        # Ensure input has channel dimension
        if x.dim() == 3:
            x = x.unsqueeze(1)  # [B, 1, n_mels, T]

        # Stem
        x = self.stem(x)  # [B, 128, n_mels, T/2]

        # Jasper blocks
        for block in self.blocks:
            x = block(x)  # [B, C, n_mels, T']

        # Frequency pooling: collapse mel bins to 1
        x = self.freq_pool(x)  # [B, C_out, 1, T']

        # Output projection
        x = self.output_conv(x)  # [B, vocab_size, 1, T']

        # Reshape to [B, T', vocab_size]
        x = x.squeeze(2)  # Remove freq dimension [B, vocab_size, T']
        x = x.transpose(1, 2)  # [B, T', vocab_size]

        # Log softmax for CTC
        x = F.log_softmax(x, dim=-1)

        return x

    def get_output_length(self, input_length: int) -> int:
        """
        Calculate output time frames given input time frames.

        Useful for CTC loss computation.
        """
        # Stem: stride 2 in time
        length = input_length // 2
        # Each block with stride > 1 further reduces
        # We track the exact reductions based on the config
        for block in self.blocks:
            # Check stride of the first conv in the block
            if hasattr(block, 'conv2'):
                stride = block.conv2.stride[0]
                if isinstance(stride, tuple):
                    stride = stride[0]
                length = (length + stride - 1) // stride  # ceil division
        return max(1, length)


# ==============================================================================
# Full Model: Encoder + CTC
# ==============================================================================

class QuartzNetCTC(nn.Module):
    """
    Complete QuartzNet model for CTC-based speech recognition.

    This wraps the encoder and provides utility methods for training
    and inference. Compatible with PyTorch's CTCLoss.

    Usage:
        model = QuartzNetCTC(n_mels=80, vocab_size=5000)
        log_probs = model(mel_spec)  # [B, T', vocab_size]
    """

    def __init__(self,
                 n_mels: int = 80,
                 vocab_size: int = 5000,
                 config: Optional[List] = None,
                 dropout: float = 0.1):
        super().__init__()

        self.encoder = QuartzNetEncoder(
            n_mels=n_mels,
            vocab_size=vocab_size,
            config=config,
            dropout=dropout,
        )

        self.n_mels = n_mels
        self.vocab_size = vocab_size
        self.time_reduction = self.encoder.time_reduction

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Mel spectrogram [B, 1, n_mels, T] or [B, n_mels, T]

        Returns:
            log_probs: [B, T', vocab_size]
        """
        return self.encoder(x)

    @torch.no_grad()
    def transcribe(self,
                   mel_specs: torch.Tensor,
                   decoder: 'CTCDecoder') -> List[str]:
        """
        Transcribe mel spectrograms to text.

        Args:
            mel_specs: [B, 1, n_mels, T] or [B, n_mels, T]
            decoder: CTCDecoder instance

        Returns:
            List of decoded text strings
        """
        self.eval()
        log_probs = self.forward(mel_specs)
        return decoder.decode(log_probs)

    def get_output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        """
        Compute output lengths for CTC given input time frames.

        Args:
            input_lengths: [B] tensor of input frame counts

        Returns:
            [B] tensor of output frame counts
        """
        output_lengths = []
        for length in input_lengths:
            output_lengths.append(self.encoder.get_output_length(length.item()))
        return torch.tensor(output_lengths, dtype=torch.long,
                            device=input_lengths.device)


# ==============================================================================
# Model Factory
# ==============================================================================

def create_model(model_size: str = 'small',
                 n_mels: int = 80,
                 vocab_size: int = 5000,
                 dropout: float = 0.1) -> QuartzNetCTC:
    """
    Create a QuartzNet model with a predefined configuration.

    Args:
        model_size: 'tiny', 'small', 'base', or 'large'
        n_mels: Number of mel frequency bins
        vocab_size: Vocabulary size (including CTC blank)
        dropout: Dropout rate for regularisation

    Returns:
        QuartzNetCTC model instance
    """
    configs = {
        'tiny': [
            (64, 11, 2, 1, 1),
            (64, 13, 2, 2, 1),
            (128, 15, 3, 1, 1),
            (128, 17, 2, 2, 1),
        ],
        'small': QuartzNetEncoder.SMALL_CONFIG,
        'base': QuartzNetEncoder.DEFAULT_CONFIG,
        'large': [
            (256, 11, 5, 1, 1),
            (256, 13, 5, 1, 1),
            (384, 15, 5, 2, 1),
            (384, 17, 3, 1, 1),
            (512, 19, 3, 2, 1),
            (512, 21, 3, 1, 1),
            (640, 23, 3, 1, 1),
        ],
    }

    if model_size not in configs:
        raise ValueError(f"Unknown model size '{model_size}'. "
                         f"Choose from: {list(configs.keys())}")

    config = configs[model_size]

    model = QuartzNetCTC(
        n_mels=n_mels,
        vocab_size=vocab_size,
        config=config,
        dropout=dropout,
    )

    return model


# ==============================================================================
# Test
# ==============================================================================

if __name__ == '__main__':
    # Quick test of model forward pass
    print("Testing QuartzNet model...\n")

    for size in ['tiny', 'small', 'base', 'large']:
        model = create_model(model_size=size, n_mels=80, vocab_size=5000)
        n_params = sum(p.numel() for p in model.parameters())
        n_params_m = n_params / 1e6

        # Test forward pass
        B, T = 4, 500  # batch=4, ~5 seconds audio
        x = torch.randn(B, 1, 80, T)
        out = model(x)

        print(f"  {size:8s}: {n_params_m:5.1f}M params, "
              f"input={list(x.shape)}, output={list(out.shape)}, "
              f"T reduction={T}/{out.size(1)}={T/out.size(1):.1f}x")

    print("\nModel test passed!")
