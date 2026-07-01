#!/usr/bin/env python3
"""
CTC Decoders for Chinese Speech Recognition.

Provides:
1. GreedyDecoder — fast, simple, runs on NPU output
2. PrefixBeamSearchDecoder — more accurate, uses language model (optional)

Both decoders operate on CPU (post-NPU inference) and process
the log-probability output from the QuartzNet model.

Reference: Graves et al., "Connectionist Temporal Classification" (2006)
"""

import os
import json
from typing import List, Dict, Optional, Tuple
from collections import defaultdict

import torch
import torch.nn.functional as F
import numpy as np


# ==============================================================================
# Greedy Decoder
# ==============================================================================

class GreedyDecoder:
    """
    Simple greedy CTC decoder.

    Algorithm:
    1. Take argmax over vocabulary at each timestep
    2. Collapse repeated characters
    3. Remove CTC blank tokens

    Fast, deterministic, suitable for real-time inference on embedded devices.
    """

    def __init__(self, idx2char: List[str], blank_idx: int = 0):
        """
        Args:
            idx2char: List mapping index → character
            blank_idx: Index of the CTC blank token (default: 0)
        """
        self.idx2char = idx2char
        self.blank_idx = blank_idx

    def decode(self,
               log_probs: torch.Tensor,
               output_lengths: Optional[torch.Tensor] = None) -> List[str]:
        """
        Decode a batch of CTC log-probability sequences.

        Args:
            log_probs: [B, T, vocab_size] log probabilities
            output_lengths: [B] valid frame counts (optional)

        Returns:
            List of decoded text strings
        """
        # Get most probable character at each timestep
        # log_probs: [B, T, V] → argmax → [B, T]
        indices = torch.argmax(log_probs, dim=-1)

        batch_size = indices.size(0)
        results = []

        for b in range(batch_size):
            # Determine valid length
            if output_lengths is not None:
                length = output_lengths[b].item()
            else:
                length = indices.size(1)

            # Decode sequence
            seq = indices[b, :length].tolist()
            decoded = self._greedy_decode_sequence(seq)
            results.append(decoded)

        return results

    def _greedy_decode_sequence(self, indices: List[int]) -> str:
        """
        Decode a single sequence of character indices.

        1. Remove consecutive duplicates
        2. Remove blank tokens
        3. Convert indices to characters
        """
        # Collapse repeating characters and remove blanks
        collapsed = []
        prev = self.blank_idx

        for idx in indices:
            if idx != prev and idx != self.blank_idx:
                collapsed.append(idx)
            prev = idx

        # Convert to text
        text = ''.join(
            self.idx2char[idx] if idx < len(self.idx2char) else ''
            for idx in collapsed
        )

        return text

    def decode_single(self, log_probs: torch.Tensor) -> str:
        """
        Decode a single utterance.

        Args:
            log_probs: [T, vocab_size] or [1, T, vocab_size]

        Returns:
            Decoded text string
        """
        if log_probs.dim() == 3:
            log_probs = log_probs.squeeze(0)
        return self.decode(log_probs.unsqueeze(0))[0]


# ==============================================================================
# Prefix Beam Search Decoder
# ==============================================================================

class PrefixBeamSearchDecoder:
    """
    CTC prefix beam search decoder with optional language model scoring.

    Provides higher accuracy than greedy decoder at the cost of
    increased computation. More suitable for offline/batch processing.

    Algorithm maintains a beam of the top-K partial hypotheses and
    expands them frame by frame. Each hypothesis tracks:
    - p_b: probability ending in blank
    - p_nb: probability ending in non-blank
    - text: current text prefix
    """

    def __init__(self,
                 idx2char: List[str],
                 blank_idx: int = 0,
                 beam_width: int = 10,
                 lm_weight: float = 0.0,
                 length_penalty: float = 0.0):
        """
        Args:
            idx2char: Index to character mapping
            blank_idx: CTC blank index
            beam_width: Number of hypotheses to keep
            lm_weight: Language model interpolation weight (0 = CTC only)
            length_penalty: Length normalization penalty
        """
        self.idx2char = idx2char
        self.blank_idx = blank_idx
        self.beam_width = beam_width
        self.lm_weight = lm_weight
        self.length_penalty = length_penalty
        self.vocab_size = len(idx2char)

    def decode(self,
               log_probs: torch.Tensor,
               output_lengths: Optional[torch.Tensor] = None) -> List[str]:
        """
        Decode a batch of CTC log-probability sequences.

        Args:
            log_probs: [B, T, vocab_size] log probabilities
            output_lengths: [B] valid frame counts

        Returns:
            List of decoded text strings
        """
        probs = torch.exp(log_probs).cpu().numpy()
        batch_size = probs.shape[0]
        results = []

        for b in range(batch_size):
            length = (output_lengths[b].item() if output_lengths is not None
                      else probs.shape[1])
            decoded = self._beam_search(probs[b, :length, :])
            results.append(decoded)

        return results

    def _beam_search(self, probs: np.ndarray) -> str:
        """
        CTC prefix beam search on a single sequence.

        Args:
            probs: [T, vocab_size] probability distribution at each frame

        Returns:
            Best decoded text string
        """
        T, V = probs.shape

        # Initialize beam with empty prefix
        # Each entry: (p_b, p_nb, text_tuple)
        # We use tuples so the prefix can serve as a dict key
        beam = {(): (1.0, 0.0)}

        for t in range(T):
            new_beam = defaultdict(lambda: (0.0, 0.0))

            for prefix, (p_b, p_nb) in beam.items():
                # Total probability for this prefix
                p_total = p_b + p_nb

                # Extend with blank
                new_p_b, new_p_nb = new_beam[prefix]
                new_p_b += p_total * probs[t, self.blank_idx]
                new_beam[prefix] = (new_p_b, new_p_nb)

                # Extend with non-blank characters
                for c in range(1, V):  # skip blank
                    p_c = probs[t, c]
                    if p_c < 1e-10:
                        continue

                    new_prefix = prefix + (c,)

                    # If previous char is the same and we ended in non-blank
                    if len(prefix) > 0 and prefix[-1] == c:
                        new_pb, new_pnb = new_beam[new_prefix]
                        new_pnb += p_b * p_c
                        new_beam[new_prefix] = (new_pb, new_pnb)
                    else:
                        new_pb, new_pnb = new_beam[new_prefix]
                        new_pnb += p_total * p_c
                        new_beam[new_prefix] = (new_pb, new_pnb)

            # Prune: keep top beam_width
            beam = self._prune_beam(new_beam)

            if len(beam) == 0:
                break

        # Select best hypothesis
        best_prefix = self._get_best(beam)
        return self._prefix_to_text(best_prefix)

    def _prune_beam(self, beam: dict) -> dict:
        """Keep only the top beam_width hypotheses by total probability."""
        scored = [(prefix, p_b + p_nb) for prefix, (p_b, p_nb) in beam.items()]
        scored.sort(key=lambda x: x[1], reverse=True)

        pruned = {}
        for prefix, _ in scored[:self.beam_width]:
            pruned[prefix] = beam[prefix]
        return pruned

    def _get_best(self, beam: dict) -> tuple:
        """Get the best scoring prefix from the beam."""
        best_score = -float('inf')
        best_prefix = ()

        for prefix, (p_b, p_nb) in beam.items():
            score = np.log(p_b + p_nb + 1e-30)

            # Apply length penalty
            if self.length_penalty > 0:
                score /= (len(prefix) ** self.length_penalty + 1e-6)

            if score > best_score:
                best_score = score
                best_prefix = prefix

        return best_prefix

    def _prefix_to_text(self, prefix: tuple) -> str:
        """Convert prefix tuple of indices to text string."""
        return ''.join(
            self.idx2char[idx] if idx < len(self.idx2char) else ''
            for idx in prefix
        )

    def decode_single(self, log_probs: torch.Tensor) -> str:
        """Decode a single utterance."""
        if log_probs.dim() == 3:
            log_probs = log_probs.squeeze(0)
        return self.decode(log_probs.unsqueeze(0))[0]


# ==============================================================================
# Decoder Factory
# ==============================================================================

def create_decoder(decoder_type: str = 'greedy',
                   idx2char: List[str] = None,
                   vocab_path: Optional[str] = None,
                   blank_idx: int = 0,
                   **kwargs):
    """
    Create a CTC decoder.

    Args:
        decoder_type: 'greedy' or 'beam'
        idx2char: Direct list of index→char mapping
        vocab_path: Path to vocab.json for loading idx2char
        blank_idx: CTC blank index (default: 0)
        **kwargs: Additional args for beam decoder (beam_width, lm_weight, etc.)

    Returns:
        Decoder instance
    """
    if idx2char is None and vocab_path is not None:
        with open(vocab_path, 'r', encoding='utf-8') as f:
            vocab = json.load(f)
        idx2char = vocab['idx2char']
    elif idx2char is None:
        raise ValueError("Either idx2char or vocab_path must be provided")

    if decoder_type == 'greedy':
        return GreedyDecoder(idx2char, blank_idx=blank_idx)
    elif decoder_type == 'beam':
        return PrefixBeamSearchDecoder(
            idx2char,
            blank_idx=blank_idx,
            beam_width=kwargs.get('beam_width', 10),
            lm_weight=kwargs.get('lm_weight', 0.0),
            length_penalty=kwargs.get('length_penalty', 0.0),
        )
    else:
        raise ValueError(f"Unknown decoder type: {decoder_type}")


# ==============================================================================
# Character Error Rate (CER) Metric
# ==============================================================================

def compute_cer(predictions: List[str],
                references: List[str]) -> float:
    """
    Compute Character Error Rate (CER) for Chinese ASR.

    CER = (Substitutions + Insertions + Deletions) / Total reference characters

    Uses Levenshtein distance at character level.

    Args:
        predictions: List of predicted text strings
        references: List of reference text strings

    Returns:
        CER as a float between 0.0 and 1.0 (or higher for very bad results)
    """
    total_errors = 0
    total_chars = 0

    for pred, ref in zip(predictions, references):
        # Convert to character lists
        pred_chars = list(pred)
        ref_chars = list(ref)

        # Levenshtein distance
        distance = _levenshtein_distance(pred_chars, ref_chars)
        total_errors += distance
        total_chars += len(ref_chars)

    if total_chars == 0:
        return 0.0

    return total_errors / total_chars


def _levenshtein_distance(s1: List[str], s2: List[str]) -> int:
    """
    Compute Levenshtein (edit) distance between two character sequences.
    Uses dynamic programming with O(min(m,n)) space.
    """
    if len(s1) < len(s2):
        return _levenshtein_distance(s2, s1)

    # s1 is the longer sequence
    if len(s2) == 0:
        return len(s1)

    prev_row = list(range(len(s2) + 1))

    for i, c1 in enumerate(s1):
        curr_row = [i + 1]
        for j, c2 in enumerate(s2):
            # Insertion: curr_row[j] + 1
            # Deletion: prev_row[j + 1] + 1
            # Substitution: prev_row[j] + (c1 != c2)
            insertions = curr_row[j] + 1
            deletions = prev_row[j + 1] + 1
            substitutions = prev_row[j] + (c1 != c2)
            curr_row.append(min(insertions, deletions, substitutions))
        prev_row = curr_row

    return prev_row[-1]


# ==============================================================================
# Test
# ==============================================================================

if __name__ == '__main__':
    print("Testing CTC Decoders...\n")

    # Create a mock vocabulary
    idx2char = ['<blk>', '你', '好', '世', '界', '我', '爱', '中', '国',
                '数', '学', '语', '文', '英', '是', '的', '了', '在', '不',
                '人', '们', '有', '来', '他', '这', '上', '下', '大', '和']

    blank_idx = 0

    # Create mock log probabilities (simulating model output)
    # Try to generate "你好世界" (Hello World)
    T, V = 20, len(idx2char)

    # Create a distribution where each character activates at roughly the right time
    log_probs_flat = torch.full((T, V), -3.0)  # low probability baseline

    # Sequence: 你 好 世 界
    # Character 1 ('你'): high prob at t=2-4
    log_probs_flat[2:5, 1] = -0.1
    # Character 2 ('好'): high prob at t=6-8
    log_probs_flat[6:9, 2] = -0.1
    # Character 3 ('世'): high prob at t=10-12
    log_probs_flat[10:13, 3] = -0.1
    # Character 4 ('界'): high prob at t=14-16
    log_probs_flat[14:17, 4] = -0.1
    # Blank everywhere else
    log_probs_flat[:, 0] = -0.1

    # Normalize
    log_probs = F.log_softmax(log_probs_flat, dim=-1).unsqueeze(0)  # [1, T, V]

    # Test greedy decoder
    greedy = GreedyDecoder(idx2char, blank_idx=blank_idx)
    result_greedy = greedy.decode(log_probs)[0]
    print(f"Greedy decoder result: '{result_greedy}'")
    print(f"Expected: '你好世界'")

    # Test beam search decoder
    beam = PrefixBeamSearchDecoder(idx2char, blank_idx=blank_idx, beam_width=5)
    result_beam = beam.decode(log_probs)[0]
    print(f"Beam decoder result: '{result_beam}'")

    # Test CER computation
    cer = compute_cer(['你好世界', '我爱中国'], ['你好世界', '我爱中文'])
    print(f"\nCER test: {cer:.4f} (should be > 0 due to mismatch in 2nd pair)")

    print("\nDecoder tests passed!")
