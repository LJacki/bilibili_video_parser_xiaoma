#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
B站视频音频转录脚本：自动下载、自动切分、转录合并为SRT+TXT。

特性：
- 自动切分长音频避免超时（beam=1 安全阈值：单chunk ≤9分钟）
- 支持本地音频文件或B站URL（自动下载）
- CUDA加速，顺序执行（非线程安全）
- 输出 SRT / TXT / JSON 元数据

使用方法：
  python transcribe.py --audio video.mp3 --output data/output/BVxxx
  python transcribe.py --url "https://www.bilibili.com/video/BVxxx" --output data/output/BVxxx
  python transcribe.py --url "https://www.bilibili.com/video/BVxxx?p=14" --output data/output/BVxxx_p14

踩坑记录：
- beam_size≥3 导致9分钟音频超时（>300s），必须 beam=1
- CUDA操作非线程安全，禁止ThreadPoolExecutor并发
- 生成器必须立即list()消费
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from faster_whisper import WhisperModel

# ═══════════════════════════════════════════════════════════
# 默认配置
# ═══════════════════════════════════════════════════════════
MODEL_SIZE = "medium"
DEVICE = "cuda"
COMPUTE_TYPE = "float16"
BEAM_SIZE = 1
LANGUAGE = "zh"
CHUNK_SECONDS = 540  # 9分钟，经验证安全


# ═══════════════════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════════════════

def format_srt_time(seconds: float) -> str:
    """将浮点秒数转换为 SRT 字幕时间戳格式 HH:MM:SS,mmm"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_timestamp(seconds: float) -> str:
    """将浮点秒数转换为易读的时间字符串"""
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes}m{secs}s"


def get_audio_duration(audio_path: str) -> float:
    """获取音频时长（秒）"""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", audio_path],
        capture_output=True, text=True, timeout=30,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr}")
    return float(result.stdout.strip())


def split_audio(audio_path: str, chunk_seconds: int, work_dir: str) -> list[tuple[str, int]]:
    """
    用 ffmpeg 切分音频为多个 chunk。

    返回: [(chunk_path, time_offset_seconds), ...]
    """
    duration = get_audio_duration(audio_path)
    chunks = []
    offset = 0
    index = 0

    while offset < duration:
        chunk_path = os.path.join(work_dir, f"chunk_{index}.mp3")
        subprocess.run(
            ["ffmpeg", "-y", "-i", audio_path,
             "-ss", str(offset), "-t", str(chunk_seconds),
             "-acodec", "copy", chunk_path],
            capture_output=True, check=True, timeout=120,
        )
        chunks.append((chunk_path, offset))
        offset += chunk_seconds
        index += 1

    print(f"  音频 {format_timestamp(duration)}，切分为 {len(chunks)} 个 chunk")
    return chunks


def download_bilibili_audio(url: str, output_dir: str) -> str:
    """用 yt-dlp 下载B站视频音频，返回 mp3 文件路径"""
    print(f"  下载中: {url}")
    result = subprocess.run(
        ["yt-dlp", "-x", "--audio-format", "mp3",
         "-o", os.path.join(output_dir, "%(title)s.%(ext)s"),
         url],
        capture_output=True, text=True, timeout=600,
        cwd=output_dir,
    )
    if result.returncode != 0:
        raise RuntimeError(f"yt-dlp failed: {result.stderr}")

    # yt-dlp 输出包含 "Destination:" 行，从中提取文件名
    for line in result.stdout.split("\n"):
        if "Destination:" in line:
            path = line.split("Destination:")[1].strip()
            if path.endswith(".mp3"):
                return path

    # 回退：查找最新 mp3
    mp3_files = sorted(
        Path(output_dir).glob("*.mp3"),
        key=lambda p: p.stat().st_mtime, reverse=True,
    )
    if mp3_files:
        return str(mp3_files[0])

    raise RuntimeError("找不到下载的 mp3 文件")


# ═══════════════════════════════════════════════════════════
# 核心转录
# ═══════════════════════════════════════════════════════════

def transcribe_chunk(model: WhisperModel, chunk_path: str, time_offset: int, language: str = "zh") -> dict:
    """转录单个音频 chunk，返回结构化结果（错误隔离）"""
    result = {
        "chunk": chunk_path,
        "time_offset": time_offset,
        "segments": [],
        "count": 0,
        "elapsed": 0.0,
        "language": None,
        "error": None,
    }

    start = time.time()
    try:
        segments, info = model.transcribe(chunk_path, beam_size=BEAM_SIZE, language=language)
        segments = list(segments)  # 必须立即消费生成器

        result["elapsed"] = time.time() - start
        result["language"] = info.language
        result["segments"] = [
            {"start": seg.start + time_offset,
             "end": seg.end + time_offset,
             "text": seg.text.strip()}
            for seg in segments
        ]
        result["count"] = len(result["segments"])
    except Exception as e:
        result["elapsed"] = time.time() - start
        result["error"] = str(e)

    return result


# ═══════════════════════════════════════════════════════════
# 文件输出
# ═══════════════════════════════════════════════════════════

def save_srt(segments: list, output_path: str) -> None:
    dir_path = os.path.dirname(output_path)
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            f.write(f"{i}\n")
            f.write(f"{format_srt_time(seg['start'])} --> {format_srt_time(seg['end'])}\n")
            f.write(f"{seg['text']}\n\n")


def save_txt(segments: list, output_path: str) -> None:
    dir_path = os.path.dirname(output_path)
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for seg in segments:
            f.write(seg["text"] + "\n")


# ═══════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="B站视频音频转录：下载→切分→转录→输出SRT/TXT",
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--audio", help="本地音频文件路径（.mp3）")
    input_group.add_argument("--url", help="B站视频URL（自动下载音频）")
    parser.add_argument("--output", required=True, help="输出文件前缀，如 data/output/BVxxx")
    parser.add_argument("--chunk-minutes", type=int, default=20,
                        help="单个chunk最大分钟数（默认20，beam=1安全值）")
    parser.add_argument("--model", default=MODEL_SIZE, help="Whisper模型规格（默认medium）")
    parser.add_argument("--device", default=DEVICE, help="推理设备（默认cuda）")
    parser.add_argument("--language", default=LANGUAGE, help="音频语言（默认zh）")
    parser.add_argument("--keep-chunks", action="store_true", help="保留切分后的chunk文件")
    args = parser.parse_args()

    global BEAM_SIZE
    BEAM_SIZE = 1  # 硬约束，不可调

    chunk_seconds = args.chunk_minutes * 60
    total_start = time.time()

    # ── Step 1: 获取音频 ─────────────────────────────
    print("=" * 50)
    print("[1/4] 获取音频")

    temp_dir = None
    cleanup_audio = False

    if args.url:
        temp_dir = tempfile.mkdtemp(prefix="bilibili_audio_")
        audio_path = download_bilibili_audio(args.url, temp_dir)
        cleanup_audio = True
        print(f"  下载完成: {os.path.basename(audio_path)}")
    else:
        audio_path = args.audio
        if not os.path.exists(audio_path):
            print(f"错误: 音频文件不存在: {audio_path}")
            sys.exit(1)

    duration = get_audio_duration(audio_path)
    print(f"  时长: {format_timestamp(duration)} ({duration:.0f}秒)")
    sys.stdout.flush()

    # ── Step 2: 切分（如需要）───────────────────────
    print(f"\n[2/4] 切分音频（阈值: {args.chunk_minutes}分钟/chunk）")

    work_dir = temp_dir if temp_dir else tempfile.mkdtemp(prefix="bilibili_chunks_")

    if duration <= chunk_seconds:
        print(f"  无需切分（{format_timestamp(duration)} ≤ {format_timestamp(chunk_seconds)}），单chunk转录")
        chunks = [(audio_path, 0)]
    else:
        chunks = split_audio(audio_path, chunk_seconds, work_dir)
    sys.stdout.flush()

    # ── Step 3: 转录 ────────────────────────────────
    print(f"\n[3/4] 加载模型 {args.model} ...")
    print(f"      {args.model} 模型约 5GB，加载到 GPU 约需 130 秒...")
    sys.stdout.flush()

    load_start = time.time()
    model = WhisperModel(args.model, device=args.device, compute_type=COMPUTE_TYPE)
    load_elapsed = time.time() - load_start
    print(f"      模型加载完成，耗时 {load_elapsed:.1f}秒")

    print(f"\n      开始转录 {len(chunks)} 个 chunk ...")
    sys.stdout.flush()

    all_segments = []
    chunk_errors = []

    for idx, (chunk_path, time_offset) in enumerate(chunks, 1):
        chunk_base = os.path.basename(chunk_path)
        label = chunk_base[:80] + "..." if len(chunk_base) > 80 else chunk_base
        print(f"  [{idx}/{len(chunks)}] {label} ...", end="", flush=True)

        result = transcribe_chunk(model, chunk_path, time_offset, language=args.language)

        if result["error"]:
            print(f" 失败: {result['error']}")
            chunk_errors.append((chunk_base, result["error"]))
        else:
            elapsed_str = format_timestamp(result["elapsed"])
            print(f" 完成: {result['count']}片段, {elapsed_str}")
            all_segments.extend(result["segments"])
        sys.stdout.flush()

    # ── Step 4: 输出 ────────────────────────────────
    print(f"\n[4/4] 合并 {len(all_segments)} 个片段，写入文件 ...")
    sys.stdout.flush()

    all_segments.sort(key=lambda x: x["start"])

    srt_path = f"{args.output}.srt"
    txt_path = f"{args.output}.txt"
    meta_path = f"{args.output}_meta.json"

    save_srt(all_segments, srt_path)
    save_txt(all_segments, txt_path)

    total_elapsed = time.time() - total_start

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({
            "model": args.model,
            "device": args.device,
            "compute_type": COMPUTE_TYPE,
            "beam_size": BEAM_SIZE,
            "language": args.language,
            "audio_duration_seconds": round(duration, 1),
            "total_segments": len(all_segments),
            "load_time": round(load_elapsed, 1),
            "transcribe_time": round(total_elapsed - load_elapsed, 1),
            "total_time": round(total_elapsed, 1),
            "chunks": [{"path": c, "offset": o} for c, o in chunks],
            "chunk_errors": [{"chunk": c, "error": e} for c, e in chunk_errors],
        }, f, indent=2, ensure_ascii=False)

    # ── 清理 ────────────────────────────────────────
    if not args.keep_chunks and chunks[0][0] != audio_path:
        for chunk_path, _ in chunks:
            if os.path.exists(chunk_path) and chunk_path != audio_path:
                os.remove(chunk_path)

    if cleanup_audio and temp_dir:
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)

    # ── 摘要 ────────────────────────────────────────
    print("\n" + "=" * 50)
    print(" 转录完成")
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
