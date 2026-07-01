# 中文语音识别训练 — QuartzNet

基于 MagicData-RAMC 对话语料库训练 NPU 兼容的中文语音识别模型。

## 目录结构

```
asr_training/
├── train.py            # 训练主脚本
├── model/
│   ├── quartznet.py    # QuartzNet 全卷积模型 (NPU 兼容)
│   └── ctc_decoder.py  # CTC 解码器 + CER 评估
├── data/
│   ├── dataset.py      # 数据集 + 特征提取
│   ├── build_vocab.py  # 构建词汇表
│   ├── prepare_chunks.py  # 长音频切分
│   └── chunks.json     # 预生成的分片索引
├── checkpoints/
│   └── vocab.json      # 字符词汇表 (2212字符)
├── requirements.txt
└── README.md
```

## 数据要求

将 MagicData-RAMC 数据放在 `../A_CHINESE_CONVERSATIONAL_SPEECH_CORPUS/` 目录下：

```
A_CHINESE_CONVERSATIONAL_SPEECH_CORPUS/
├── CTS-CN-F2F-*.wav    # 16kHz WAV 文件
└── CTS-CN-F2F-*.txt    # 对应标注文件
```

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 训练 (Windows GPU)
python train.py --data_dir ../A_CHINESE_CONVERSATIONAL_SPEECH_CORPUS

# 或指定参数
python train.py \
    --data_dir ../A_CHINESE_CONVERSATIONAL_SPEECH_CORPUS \
    --model_size tiny \
    --batch_size 32 \
    --epochs 100 \
    --lr 2e-3
```

## 可调参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| --model_size | tiny | tiny=552K, small=3M, base=5M 参数 |
| --batch_size | 16 | 批次大小 (根据GPU内存调整) |
| --epochs | 50 | 训练轮数 |
| --lr | 2e-3 | 学习率 |
| --min_chunk_dur | 8 | 最小分片时长(秒) |
| --max_chunk_dur | 25 | 最大分片时长(秒) |

## 训练流程

1. 自动切分长音频为 8-25 秒的训练片段
2. 提取 80 维 log-mel 频谱特征
3. CTC 损失训练纯 CNN (QuartzNet) 模型
4. 每 epoch 验证 CER，保存最佳模型

## 输出

- `checkpoints/best_model.pt` — 最佳模型，可用于 TFLite 转换
- 训练完成后，复制此文件回 Mac，用 `export/final_convert.py` 转换为 TFLite INT8 格式

## 模型架构

- QuartzNet 全卷积 (Conv2D + DepthwiseConv2D + ReLU + Add)
- 零 LSTM/GRU/Attention
- 100% i.MX 8M Plus NPU 兼容
- tiny: 552K 参数, small: 3M, base: 5M

## GPU 建议

| GPU | batch_size |
|-----|-----------|
| RTX 3060 (12GB) | 32 |
| RTX 4090 (24GB) | 64 |
| RTX 2060 (6GB) | 16 |
| GTX 1660 (6GB) | 8 |
