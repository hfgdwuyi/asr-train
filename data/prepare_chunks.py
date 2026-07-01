#!/usr/bin/env python3
"""
将长音频文件切分为短片段用于训练。
31分钟→10-20秒片段, 每个WAV出约100个训练样本。
7.8小时→约2000个训练样本。
"""
import os, sys, json, re, random, argparse
from pathlib import Path
from collections import defaultdict

def parse_segments(txt_path):
    """解析转录文件，按时间戳分段"""
    segments = []
    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            parts = line.split('\t')
            if len(parts) < 4: continue
            time_str = parts[0].strip('[]')
            try:
                start, end = map(float, time_str.split(','))
            except ValueError:
                continue
            # 去掉非语言标记
            text = re.sub(r'\[.*?\]', '', parts[3]).strip()
            if text and len(text) >= 2:  # 至少2个字符
                segments.append((start, end, text))
    return segments

def merge_to_chunks(segments, min_dur=10, max_dur=30, min_chars=5):
    """将时间戳分段合并为10-30秒的训练片段"""
    chunks = []
    i = 0
    while i < len(segments):
        chunk_start = segments[i][0]
        chunk_texts = []
        j = i
        while j < len(segments):
            dur = segments[j][1] - chunk_start
            cand_text = ''.join(t[2] for t in segments[i:j+1])
            if dur > max_dur and j > i:
                break
            if dur >= min_dur and len(cand_text) >= min_chars:
                # 保存这个chunk
                chunk_end = segments[j][1]
                chunk_text = cand_text
                chunks.append((chunk_start, chunk_end, chunk_text))
                i = j + 1
                break
            j += 1
        else:
            # 最后一个片段单独处理
            if j > i:
                dur = segments[j-1][1] - chunk_start
                text = ''.join(t[2] for t in segments[i:j])
                if len(text) >= min_chars:
                    chunks.append((chunk_start, segments[j-1][1], text))
            i = j
    return chunks

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', required=True)
    parser.add_argument('--output_dir', default='train_chunks')
    parser.add_argument('--min_dur', type=int, default=8)
    parser.add_argument('--max_dur', type=int, default=25)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = data_dir.parent / args.output_dir
    out_dir.mkdir(exist_ok=True)

    all_chunks = []
    for wav_file in sorted(data_dir.glob('*.wav')):
        txt_file = wav_file.with_suffix('.txt')
        if not txt_file.exists():
            continue

        segments = parse_segments(str(txt_file))
        chunks = merge_to_chunks(segments, args.min_dur, args.max_dur)

        # 保存chunks: 用 (start_time, end_time) 记录音频片段
        for ci, (start, end, text) in enumerate(chunks):
            chunk_id = f"{wav_file.stem}_c{ci:04d}"
            all_chunks.append({
                'id': chunk_id,
                'wav': str(wav_file),
                'start': round(start, 2),
                'end': round(end, 2),
                'duration': round(end - start, 1),
                'text': text,
                'char_count': len(text),
            })

    print(f"Total chunks: {len(all_chunks)}")
    total_dur = sum(c['duration'] for c in all_chunks)
    total_chars = sum(c['char_count'] for c in all_chunks)
    print(f"Total duration: {total_dur/3600:.1f} hours")
    print(f"Total chars: {total_chars:,}")
    print(f"Avg chunk: {total_dur/len(all_chunks):.1f}s, {total_chars/len(all_chunks):.1f} chars")

    # 保存chunk列表
    with open(out_dir / 'chunks.json', 'w', encoding='utf-8') as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)
    print(f"Saved to {out_dir/'chunks.json'}")

    # 打印示例
    for c in all_chunks[:5]:
        print(f"  {c['id']}: {c['duration']}s, {c['char_count']} chars → \"{c['text'][:60]}...\"")

if __name__ == '__main__':
    main()
