#!/usr/bin/env python3
"""
Build Chinese character vocabulary from the MagicData-RAMC transcriptions.

The vocabulary includes:
- Chinese characters sorted by frequency
- CTC blank token <blk>
- Optional: digits, punctuation, English letters
"""

import os
import re
import json
import argparse
from collections import Counter
from pathlib import Path


def parse_transcription(txt_path: str) -> str:
    """
    Parse a transcription file.
    Format: [start_time,end_time]\tspeaker_id\tgender,accent\ttext

    Returns concatenated text of all segments.
    """
    texts = []
    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Split by tab
            parts = line.split('\t')
            if len(parts) >= 4:
                text = parts[3]
                # Remove non-verbal markers like [+], [*], [LAUGHTER]
                text = re.sub(r'\[.*?\]', '', text)
                text = text.strip()
                if text:
                    texts.append(text)
    return ''.join(texts)


def build_vocabulary(data_dir: str, vocab_size: int = 5000,
                     include_punctuation: bool = True,
                     include_digits: bool = True,
                     include_english: bool = True) -> dict:
    """
    Build Chinese character vocabulary from all transcriptions.

    Args:
        data_dir: Path to directory containing .txt files
        vocab_size: Maximum vocabulary size (most frequent chars)
        include_punctuation: Include Chinese punctuation marks
        include_digits: Include Arabic digits 0-9
        include_english: Include English letters a-z, A-Z

    Returns:
        dict with:
            - char2idx: character to index mapping
            - idx2char: index to character mapping
            - vocab_size: actual vocabulary size
            - char_counts: character frequency counts
    """
    txt_files = sorted(Path(data_dir).glob('*.txt'))

    if not txt_files:
        raise ValueError(f"No .txt files found in {data_dir}")

    print(f"Found {len(txt_files)} transcription files")

    # Collect all text
    all_text = []
    for txt_file in txt_files:
        text = parse_transcription(str(txt_file))
        all_text.append(text)

    full_text = ''.join(all_text)
    print(f"Total characters in corpus: {len(full_text)}")

    # Count character frequencies
    char_counter = Counter(full_text)
    print(f"Unique characters found: {len(char_counter)}")

    # Filter: keep only Chinese characters by default, optionally add others
    def is_valid_char(c: str) -> bool:
        if '一' <= c <= '鿿':  # CJK Unified Ideographs
            return True
        if '㐀' <= c <= '䶿':  # CJK Extension A
            return True
        if include_punctuation and ('　' <= c <= '〿' or  # CJK Symbols
                                      '＀' <= c <= '￯'):   # Halfwidth/Fullwidth
            return True
        if include_digits and c.isdigit():
            return True
        if include_english and c.isalpha() and c.isascii():
            return True
        return False

    filtered_chars = {c: cnt for c, cnt in char_counter.items() if is_valid_char(c)}
    print(f"Filtered unique characters: {len(filtered_chars)}")

    # Sort by frequency (descending)
    sorted_chars = sorted(filtered_chars.items(), key=lambda x: x[1], reverse=True)

    # Take top vocab_size-1 (reserve one slot for CTC blank)
    max_chars = vocab_size - 1
    if len(sorted_chars) > max_chars:
        print(f"Truncating vocabulary from {len(sorted_chars)} to {max_chars}")
        sorted_chars = sorted_chars[:max_chars]

    # Build mappings (0 = CTC blank)
    char2idx = {'<blk>': 0}
    idx2char = ['<blk>']

    for i, (char, count) in enumerate(sorted_chars):
        char2idx[char] = i + 1
        idx2char.append(char)

    vocab = {
        'char2idx': char2idx,
        'idx2char': idx2char,
        'vocab_size': len(char2idx),
        'char_counts': {c: cnt for c, cnt in sorted_chars},
    }

    print(f"Final vocabulary size: {vocab['vocab_size']}")
    print(f"Top 20 characters: {idx2char[1:21]}")

    return vocab


def main():
    parser = argparse.ArgumentParser(description='Build Chinese character vocabulary')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Directory containing transcription .txt files')
    parser.add_argument('--output', type=str, default='vocab.json',
                        help='Output vocabulary file path')
    parser.add_argument('--vocab_size', type=int, default=5000,
                        help='Maximum vocabulary size')
    parser.add_argument('--no_punctuation', action='store_true',
                        help='Exclude punctuation')
    parser.add_argument('--no_digits', action='store_true',
                        help='Exclude digits')
    parser.add_argument('--no_english', action='store_true',
                        help='Exclude English letters')

    args = parser.parse_args()

    vocab = build_vocabulary(
        data_dir=args.data_dir,
        vocab_size=args.vocab_size,
        include_punctuation=not args.no_punctuation,
        include_digits=not args.no_digits,
        include_english=not args.no_english,
    )

    # Save vocabulary
    output_path = args.output
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    print(f"Vocabulary saved to {output_path}")


if __name__ == '__main__':
    main()
