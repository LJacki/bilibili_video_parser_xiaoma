#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
B站视频 BV1bMRpBmEPE 第14集音频转录脚本。

关键约束：
- beam_size=1（必须，beam>=3会超时）
- 顺序执行，禁止多线程（CUDA非线程安全）
- language="zh"
- model_size="medium", device="cuda", compute_type="float16"
- 生成器必须立即 list() 消费

使用方法：
  cd /mnt/d/AIGC_ENV/AI_Project/bilibili_video_parser
  source venv/bin/activate
  python transcribe_p14.py

输出：
  data/output/BV1bMRpBmEPE_p14.srt   - SRT字幕文件
  data/output/BV1bMRpBmEPE_p14.txt   - 纯文本文件
  data/output/BV1bMRpBmEPE_p14_meta.json - 转录元数据
"""

import time
import json
import os
import sys
from faster_whisper import WhisperModel

# ═══════════════════════════════════════════════════════════
# 配置区
# ═══════════════════════════════════════════════════════════

MODEL_SIZE = "medium"
DEVICE = "cuda"
COMPUTE_TYPE = "float16"
BEAM_SIZE = 1

# 单个完整音频文件（14分7秒，无需切分，beam=1 完全够用）
CHUNKS = [
    (
        "data/audio/华为团队打造 的 Hermes Agent ，整整14集，强烈建议收藏,门到精通保姆级教程！hermes全套教程！全程干货无废话！让你少走99%的弯路！ p14 14_Hermes Agent 最佳实践.mp3",
        0  # 时间偏移=0，完整音频从0秒开始
    ),
]

OUTPUT_PREFIX = "data/output/BV1bMRpBmEPE_p14"


# ═══════════════════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════════════════

def format_srt_time(seconds: float) -> str:
    """将浮点秒数转换为 SRT 字幕时间戳格式 HH:MM:SS,mmm"""
    hours   = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs    = int(seconds % 60)
    millis  = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_timestamp(seconds: float) -> str:
    """将浮点秒数转换为易读的时间字符串，用于日志输出"""
    minutes = int(seconds // 60)
    secs    = int(seconds % 60)
    return f"{minutes}m{secs}s"


# ═══════════════════════════════════════════════════════════
# 核心转录函数
# ═══════════════════════════════════════════════════════════

def transcribe_chunk(model: WhisperModel, chunk_path: str, time_offset: int) -> dict:
    """转录单个音频 chunk，返回结构化结果。"""
    result = {
        "chunk":       chunk_path,
        "time_offset": time_offset,
        "segments":    [],
        "count":       0,
        "elapsed":     0.0,
        "language":    None,
        "error":       None,
    }

    start = time.time()

    try:
        segments, info = model.transcribe(
            chunk_path,
            beam_size=BEAM_SIZE,
            language="zh"
        )

        # 关键：生成器必须立即完全消费
        segments = list(segments)

        result["elapsed"]  = time.time() - start
        result["language"] = info.language

        result["segments"] = [
            {
                "start": seg.start + time_offset,
                "end":   seg.end   + time_offset,
                "text":  seg.text.strip(),
            }
            for seg in segments
        ]
        result["count"] = len(result["segments"])

    except Exception as e:
        result["elapsed"] = time.time() - start
        result["error"]   = str(e)

    return result


# ═══════════════════════════════════════════════════════════
# 文件输出函数
# ═══════════════════════════════════════════════════════════

def save_srt(segments: list, output_path: str) -> None:
    """将片段列表写入 SRT 字幕文件"""
    dir_path = os.path.dirname(output_path)
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            f.write(f"{i}\n")
            f.write(f"{format_srt_time(seg['start'])} --> {format_srt_time(seg['end'])}\n")
            f.write(f"{seg['text']}\n")
            f.write("\n")


def save_txt(segments: list, output_path: str) -> None:
    """将片段列表写入纯文本文件"""
    dir_path = os.path.dirname(output_path)
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for seg in segments:
            f.write(seg["text"] + "\n")


# ═══════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════

def main() -> None:
    total_start = time.time()

    # ── 阶段1：加载模型 ────────────────────────────────
    print(f"[1/3] 加载模型 {MODEL_SIZE} (device={DEVICE}, compute_type={COMPUTE_TYPE}) ...")
    print("      medium 模型约 5GB，加载到 GPU 约需 130 秒，请耐心等待...")
    sys.stdout.flush()

    load_start = time.time()
    model = WhisperModel(
        MODEL_SIZE,
        device=DEVICE,
        compute_type=COMPUTE_TYPE,
    )
    load_elapsed = time.time() - load_start
    print(f"[1/3] 模型加载完成，耗时 {load_elapsed:.1f}秒")
    sys.stdout.flush()

    # ── 阶段2：顺序转录 ──────────────────────────────
    print(f"[2/3] 开始转录 {len(CHUNKS)} 个音频文件 (共约14分钟) ...")
    sys.stdout.flush()

    all_segments  = []
    chunk_errors  = []

    for idx, (chunk_path, time_offset) in enumerate(CHUNKS, 1):
        chunk_base = os.path.basename(chunk_path)
        print(f"  [{idx}/{len(CHUNKS)}] {chunk_base[:60]}... (offset={time_offset}s) ...", end="", flush=True)

        result = transcribe_chunk(model, chunk_path, time_offset)

        if result["error"]:
            print(f" 失败: {result['error']}")
            chunk_errors.append((chunk_base, result["error"]))
        else:
            elapsed_str = format_timestamp(result["elapsed"])
            print(f" 完成: {result['count']}片段, {elapsed_str}, lang={result['language']}")
            all_segments.extend(result["segments"])

        sys.stdout.flush()

    # ── 阶段3：合并结果并写入文件 ─────────────────────
    print(f"[3/3] 合并 {len(all_segments)} 个片段，写入文件 ...")
    sys.stdout.flush()

    all_segments.sort(key=lambda x: x["start"])

    srt_path  = f"{OUTPUT_PREFIX}.srt"
    txt_path  = f"{OUTPUT_PREFIX}.txt"
    meta_path = f"{OUTPUT_PREFIX}_meta.json"

    save_srt(all_segments, srt_path)
    save_txt(all_segments, txt_path)

    total_elapsed = time.time() - total_start

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "video_bv":      "BV1bMRpBmEPE",
                "episode":       14,
                "model":         MODEL_SIZE,
                "device":        DEVICE,
                "compute_type":  COMPUTE_TYPE,
                "beam_size":     BEAM_SIZE,
                "language":      "zh",
                "total_segments": len(all_segments),
                "load_time":     round(load_elapsed, 1),
                "transcribe_time": round(total_elapsed - load_elapsed, 1),
                "total_time":    round(total_elapsed, 1),
                "chunks": [
                    {"path": c, "offset": o}
                    for c, o in CHUNKS
                ],
                "chunk_errors": [
                    {"chunk": c, "error": e}
                    for c, e in chunk_errors
                ],
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    # ── 打印摘要 ───────────────────────────────────
    print("\n" + "=" * 50)
    print(" 转录完成")
    print(f"  视频BV号 : BV1bMRpBmEPE 第14集")
    print(f"  总片段数 : {len(all_segments)}")
    print(f"  模型加载 : {load_elapsed:.1f}秒")
    print(f"  转录耗时 : {total_elapsed - load_elapsed:.1f}秒")
    print(f"  总  耗 时 : {total_elapsed:.1f}秒 ({total_elapsed/60:.1f}分钟)")
    print(f"  SRT 路径 : {srt_path}")
    print(f"  TXT 路径 : {txt_path}")
    print(f"  元数据   : {meta_path}")
    if chunk_errors:
        print(f"  失败chunk: {chunk_errors}")
    print("=" * 50)


if __name__ == "__main__":
    main()
