#!/usr/bin/env python3
"""
中文语音识别训练 — QuartzNet (NPU兼容)

用法 (Windows GPU):
    pip install torch torchaudio librosa tqdm
    python train.py

数据要求:
    将对话语料库的 WAV 和 TXT 文件放在 ../A_CHINESE_CONVERSATIONAL_SPEECH_CORPUS/ 目录下
    脚本会自动切分长音频为训练片段

输出:
    checkpoints/best_model.pt — 用于 TFLite 转换的最佳模型
"""

import os, sys, json, time, random, re, argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model.quartznet import create_model
from model.ctc_decoder import GreedyDecoder, compute_cer
from data.prepare_chunks import parse_segments, merge_to_chunks


# ==============================================================================
# 配置
# ==============================================================================

def get_config():
    parser = argparse.ArgumentParser(description='中文语音识别训练')
    parser.add_argument('--data_dir', default='../A_CHINESE_CONVERSATIONAL_SPEECH_CORPUS')
    parser.add_argument('--output_dir', default='./checkpoints')
    parser.add_argument('--vocab_path', default='./checkpoints/vocab.json')
    parser.add_argument('--model_size', default='tiny', choices=['tiny','small','base'])
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--min_chunk_dur', type=int, default=8)
    parser.add_argument('--max_chunk_dur', type=int, default=25)
    parser.add_argument('--sample_rate', type=int, default=16000)
    parser.add_argument('--n_mels', type=int, default=80)
    parser.add_argument('--n_fft', type=int, default=512)
    parser.add_argument('--hop_length', type=int, default=160)
    parser.add_argument('--win_length', type=int, default=400)
    parser.add_argument('--use_amp', action='store_true', default=True)
    parser.add_argument('--no_amp', dest='use_amp', action='store_false')
    return parser.parse_args()


# ==============================================================================
# 数据集
# ==============================================================================

def load_audio(wav_path, start_sec, end_sec, sr=16000):
    """加载音频片段，兼容 torchaudio 和 librosa"""
    try:
        import torchaudio
        offset = int(start_sec * sr)
        num_frames = int((end_sec - start_sec) * sr)
        audio, in_sr = torchaudio.load(wav_path, frame_offset=offset, num_frames=num_frames)
        if in_sr != sr:
            audio = torchaudio.functional.resample(audio, in_sr, sr)
        return audio.float()
    except Exception:
        import librosa
        audio, _ = librosa.load(wav_path, sr=sr, mono=True, offset=start_sec,
                                duration=end_sec - start_sec)
        return torch.from_numpy(audio).float().unsqueeze(0)


def extract_mel(waveform, sr=16000, n_mels=80, n_fft=512, hop_length=160, win_length=400):
    """提取 log-mel 频谱"""
    try:
        import torchaudio
        mel_t = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr, n_mels=n_mels, n_fft=n_fft,
            hop_length=hop_length, win_length=win_length, power=2.0)
        mel = mel_t(waveform)
        mel = torch.log(mel + 1e-6)
    except Exception:
        import librosa
        audio_np = waveform.squeeze(0).numpy()
        mel = librosa.feature.melspectrogram(y=audio_np, sr=sr, n_mels=n_mels,
                                              n_fft=n_fft, hop_length=hop_length,
                                              win_length=win_length, power=2.0)
        mel = np.log(mel + 1e-6)
        mel = torch.from_numpy(mel).float()
    return mel.squeeze(0)  # [n_mels, time_frames]


class ChunkDataset(Dataset):
    """训练数据集 — 从分片 JSON 加载音频"""
    def __init__(self, chunks, char2idx, n_mels=80, augment=False):
        self.chunks = chunks
        self.char2idx = char2idx
        self.n_mels = n_mels
        self.augment = augment

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        c = self.chunks[idx]
        waveform = load_audio(c['wav'], c['start'], c['end'])

        # 数据增强
        if self.augment and random.random() < 0.3:
            try:
                import torchaudio
                speed = random.uniform(0.9, 1.1)
                waveform = torchaudio.functional.resample(waveform, 16000, int(16000 * speed))
                waveform = torchaudio.functional.resample(waveform, int(16000 * speed), 16000)
            except Exception:
                pass

        mel = extract_mel(waveform, n_mels=self.n_mels)
        mel = (mel - mel.mean()) / (mel.std() + 1e-9)

        text_idx = [self.char2idx.get(c, 0) for c in c['text']]
        return mel, torch.tensor(text_idx, dtype=torch.long)


def collate_fn(batch):
    B = len(batch)
    max_t = max(b[0].size(1) for b in batch)
    max_l = max(b[1].size(0) for b in batch)

    mels = torch.zeros(B, 1, 80, max_t)
    tgts = torch.zeros(B, max_l, dtype=torch.long)
    ilen = torch.zeros(B, dtype=torch.long)
    tlen = torch.zeros(B, dtype=torch.long)
    flat = []

    for i, (mel, idx) in enumerate(batch):
        t = mel.size(1); mels[i, 0, :, :t] = mel; ilen[i] = t
        l = idx.size(0); tgts[i, :l] = idx; tlen[i] = l; flat.append(idx)

    return mels, tgts, ilen, tlen, torch.cat(flat)


# ==============================================================================
# 训练循环
# ==============================================================================

def train_epoch(model, loader, opt, scaler, device, use_amp):
    model.train()
    total_loss = 0
    for mels, _, ilen, tlen, ft in tqdm(loader, desc='Train', leave=False):
        mels, ilen, tlen, ft = mels.to(device), ilen.to(device), tlen.to(device), ft.to(device)
        opt.zero_grad()

        with torch.amp.autocast('cuda', enabled=use_amp):
            lp = model(mels)
            ol = (ilen.float() * lp.size(1) / mels.size(3)).long().clamp(min=1, max=lp.size(1))
            loss = F.ctc_loss(lp.transpose(0, 1), ft, ol, tlen, blank=0,
                              reduction='mean', zero_infinity=True)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def validate(model, loader, decoder, idx2char, device):
    model.eval()
    preds, refs = [], []
    for mels, tgts, ilen, tlen, ft in loader:
        mels, ilen = mels.to(device), ilen.to(device)
        lp = model(mels)
        ol = (ilen.float() * lp.size(1) / mels.size(3)).long().clamp(min=1, max=lp.size(1))
        texts = decoder.decode(lp); preds.extend(texts)
        for i in range(len(texts)):
            start = sum(tlen[:i].tolist())
            ref_idx = ft[start:start + tlen[i].item()].tolist()
            refs.append(''.join(idx2char[j] if j < len(idx2char) else '' for j in ref_idx))
    return compute_cer(preds, refs), preds, refs


# ==============================================================================
# 主函数
# ==============================================================================

def main():
    args = get_config()

    # 设备
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f'GPU: {torch.cuda.get_device_name(0)}')
    else:
        device = torch.device('cpu')
        print('CPU mode (慢!)')

    os.makedirs(args.output_dir, exist_ok=True)

    # ── 1. 数据准备 ──
    print('\n1. 准备训练数据...')
    data_dir = Path(args.data_dir)
    chunks_path = Path('data/chunks.json')

    if chunks_path.exists():
        print('  加载已有分片...')
        with open(chunks_path) as f:
            all_chunks = json.load(f)
    else:
        print('  切分音频...')
        all_chunks = []
        for wav_file in sorted(data_dir.glob('*.wav')):
            txt_file = wav_file.with_suffix('.txt')
            if not txt_file.exists():
                continue
            segments = parse_segments(str(txt_file))
            chunks = merge_to_chunks(segments, args.min_chunk_dur, args.max_chunk_dur)
            for ci, (start, end, text) in enumerate(chunks):
                all_chunks.append({
                    'id': f'{wav_file.stem}_c{ci:04d}',
                    'wav': str(wav_file), 'start': round(start, 2),
                    'end': round(end, 2), 'duration': round(end - start, 1),
                    'text': text, 'char_count': len(text),
                })
        with open(chunks_path, 'w') as f:
            json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    random.seed(42); random.shuffle(all_chunks)
    n_val = max(30, len(all_chunks) // 10)
    train_c, val_c = all_chunks[n_val:], all_chunks[:n_val]
    print(f'  训练: {len(train_c)} 片段, 验证: {len(val_c)} 片段')

    # ── 2. 词汇表 ──
    print('\n2. 加载词汇表...')
    with open(args.vocab_path) as f:
        vocab = json.load(f)
    char2idx, idx2char = vocab['char2idx'], vocab['idx2char']
    V = len(idx2char)
    print(f'  词汇: {V} 字符')

    # ── 3. 数据集 ──
    print('\n3. 创建数据集...')
    train_ds = ChunkDataset(train_c, char2idx, augment=True)
    val_ds = ChunkDataset(val_c, char2idx, augment=False)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          collate_fn=collate_fn, num_workers=2, pin_memory=True, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        collate_fn=collate_fn, num_workers=2, pin_memory=True)
    print(f'  训练批次: {len(train_dl)}, 验证批次: {len(val_dl)}')

    # ── 4. 模型 ──
    print('\n4. 创建模型...')
    model = create_model(model_size=args.model_size, n_mels=args.n_mels,
                         vocab_size=V, dropout=0.1).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'  参数: {n_params:,} ({n_params/1e6:.2f}M)')

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda', enabled=args.use_amp)
    decoder = GreedyDecoder(idx2char)

    # ── 5. 训练 ──
    print(f'\n5. 开始训练 ({args.epochs} epochs)...')
    best_cer = float('inf')

    for epoch in range(args.epochs):
        t0 = time.time()
        train_loss = train_epoch(model, train_dl, opt, scaler, device, args.use_amp)
        cer, preds, refs = validate(model, val_dl, decoder, idx2char, device)
        scheduler.step()

        marker = '⭐' if cer < best_cer else ''
        if cer < best_cer:
            best_cer = cer
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch, 'cer': cer,
                'config': vars(args), 'vocab': vocab,
            }, os.path.join(args.output_dir, 'best_model.pt'))

        elapsed = time.time() - t0
        print(f'Epoch {epoch+1:3d}/{args.epochs} '
              f'train_loss={train_loss:.3f} CER={cer:.4f} '
              f'[{elapsed:.0f}s] {marker}')

        if epoch % 5 == 0 and preds:
            print(f'  Ref:  {refs[0][:70]}')
            print(f'  Pred: {preds[0][:70]}')

    print(f'\n训练完成! 最佳 CER: {best_cer:.4f}')
    print(f'模型保存至: {os.path.join(args.output_dir, "best_model.pt")}')

    # 下一步
    print(f'\n转换 TFLite:')
    print(f'  python ../asr_project/export/final_convert.py '
          f'--checkpoint {os.path.join(args.output_dir, "best_model.pt")}')


if __name__ == '__main__':
    main()
