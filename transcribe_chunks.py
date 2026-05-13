#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
B站视频音频转录脚本：分chunk顺序转录，合并输出SRT和TXT。

为何用顺序而非并行：
- faster-whisper 底层使用 CUDA，CUDA 操作非线程安全
- 同一模型的多个 transcribe() 并发调用会争抢 GPU context，轻则极慢，重则 hang
- medium + beam_size=5 单路已吃满 GPU，6路并发必 OOM

为何 beam_size=1：
- beam_size 越大，生成片段越少、耗时越长
- 实测：9分钟音频，beam=1 → 30秒/298片段；beam=5 → >300秒超时
- beam_size=1 是精度与速度的最佳平衡点

使用方法：
  python transcribe_chunks.py

输出：
  data/output/BV1tj411m7Un.srt   - SRT字幕文件
  data/output/BV1tj411m7Un.txt   - 纯文本文件（每行一段）
  data/output/BV1tj411m7Un_meta.json - 转录元数据
"""

import time
import json
import os
import sys
from faster_whisper import WhisperModel

# ═══════════════════════════════════════════════════════════
# 配置区
# ═══════════════════════════════════════════════════════════

# 模型规格：medium 效果好，small 速度快但质量下降
# 可选：tiny / base / small / medium / large-v3
MODEL_SIZE = "medium"

# 推理设备：cuda = GPU加速，cpu = 慢速但兼容
DEVICE = "cuda"

# 计算精度：float16 = GPU推荐（省显存+快），int8 = CPU或显存不足时用
# float32 = 精度最高但显存翻倍
COMPUTE_TYPE = "float16"

# Beam Size：解码宽度，越大越慢、片段越少
# 实测 beam>=3 时 9分钟音频超过300秒超时，beam=1 最稳定
BEAM_SIZE = 1

# ═══════════════════════════════════════════════════════════
# Chunk 列表：音频分片路径 + 时间偏移（秒）
# 时间偏移用于将相对时间戳转换为绝对时间戳
# ═══════════════════════════════════════════════════════════
CHUNKS = [
    ("data/audio/chunks/chunk_0.mp3", 0),     # 0s    ~ 9min
    ("data/audio/chunks/chunk_1.mp3", 550),    # 9min  ~ 18min
    ("data/audio/chunks/chunk_2.mp3", 1100),   # 18min ~ 27min
    ("data/audio/chunks/chunk_3.mp3", 1650),   # 27min ~ 36min
    ("data/audio/chunks/chunk_4.mp3", 2200),   # 36min ~ 45min
    ("data/audio/chunks/chunk_5.mp3", 2750),   # 45min ~ 55min
]

# 输出文件名前缀
OUTPUT_PREFIX = "data/output/BV1tj411m7Un"


# ═══════════════════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════════════════

def format_srt_time(seconds: float) -> str:
    """
    将浮点秒数转换为 SRT 字幕时间戳格式。

    SRT 格式要求：HH:MM:SS,mmm（逗号而非点）
    例如：1小时2分3秒456毫秒 → 01:02:03,456

    参数
    ----
    seconds : float
        任意非负浮点数，支持超过1小时

    返回
    ----
    str
        格式化后的时间字符串，例如 "01:02:03,456"
    """
    hours   = int(seconds // 3600)                     # 小时部分
    minutes = int((seconds % 3600) // 60)              # 分钟部分（去掉小时）
    secs    = int(seconds % 60)                        # 秒整数部分
    millis  = int((seconds % 1) * 1000)               # 毫秒部分（取小数×1000）
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_timestamp(seconds: float) -> str:
    """
    将浮点秒数转换为易读的时间字符串，用于日志输出。

    参数
    ----
    seconds : float
        任意非负浮点数

    返回
    ----
    str
        例如 90.5 → "1m30s"
    """
    minutes = int(seconds // 60)
    secs    = int(seconds % 60)
    return f"{minutes}m{secs}s"


# ═══════════════════════════════════════════════════════════
# 核心转录函数
# ═══════════════════════════════════════════════════════════

def transcribe_chunk(model: WhisperModel, chunk_path: str, time_offset: int) -> dict:
    """
    转录单个音频 chunk，返回结构化结果。

    注意：此函数在主线程中顺序调用，不做并行。
    并发调用同一 model 实例的 CUDA 操作会导致争抢。

    参数
    ----
    model : WhisperModel
        已加载的 faster-whisper 模型实例，整个转录过程只加载一次
    chunk_path : str
        音频文件路径（相对或绝对路径）
    time_offset : int
        时间偏移（秒），chunk起始时间点。
        用于将 chunk 内的相对时间戳转换为视频全局绝对时间戳。

    返回
    ----
    dict
        包含以下键的结构字典：
        - chunk        : 输入的 chunk 路径
        - time_offset  : 时间偏移（秒）
        - segments     : 片段列表，每项为 {"start": float, "end": float, "text": str}
        - count        : 片段数量（int）
        - elapsed      : 转录耗时（秒，float）
        - language     : 检测到的语言代码（str），这里固定为 "zh"
        - error        : 若出错则为错误信息字符串，否则 None
    """
    # 初始化结果默认值（异常时也能返回有意义的数据）
    result = {
        "chunk":       chunk_path,
        "time_offset": time_offset,
        "segments":    [],          # 若异常，保持空列表
        "count":       0,
        "elapsed":     0.0,
        "language":    None,
        "error":       None,
    }

    start = time.time()

    try:
        # 调用 faster-whisper 转录
        # 参数说明：
        #   beam_size   : 解码宽度，1=贪心解码最快，>1=束搜索更慢但可能更准
        #   language    : 显式指定语言，避免每chunk重复检测语言的开销
        #
        # 返回值：
        #   segments : 生成器，必须全部消费（list()）才能统计准确耗时
        #              生成器懒求值：在 list() 之前不会真正开始转录计算
        #   info     : 转录元信息，包含 language / duration / language_probability
        segments, info = model.transcribe(
            chunk_path,
            beam_size=BEAM_SIZE,
            language="zh"
        )

        # ⚠️ 关键：生成器必须立即完全消费
        # 不这样做会导致：(1) 计时不准确 (2) GPU 内存在函数结束前不释放
        segments = list(segments)

        # 记录实际耗时（从调用到消费完生成器的总时间）
        result["elapsed"]  = time.time() - start
        result["language"] = info.language

        # 转换 segments 格式，并叠加时间偏移
        # faster-whisper 返回的 segment 对象有 .start / .end / .text 属性
        result["segments"] = [
            {
                # 加 time_offset：将 chunk 内相对时间 → 全局绝对时间
                "start": seg.start + time_offset,
                "end":   seg.end   + time_offset,
                # .text 可能含多余空格，strip 清理
                "text":  seg.text.strip(),
            }
            for seg in segments
        ]
        result["count"] = len(result["segments"])

    except Exception as e:
        # 异常不泄漏，打印后记录到 result 中，流程继续处理其他 chunk
        result["elapsed"] = time.time() - start
        result["error"]   = str(e)

    return result


# ═══════════════════════════════════════════════════════════
# 文件输出函数
# ═══════════════════════════════════════════════════════════

def save_srt(segments: list, output_path: str) -> None:
    """
    将片段列表写入 SRT 字幕文件。

    SRT 格式：
      序号（int）
      开始时间 --> 结束时间
      字幕文本
      （空行分隔）

    参数
    ----
    segments : list
        [{"start": float, "end": float, "text": str}, ...]
    output_path : str
        输出文件路径

    示例
    ----
      1
      00:00:00,000 --> 00:00:02,560
      陈远一个普通的大学生开局被甩

      2
      00:00:02,560 --> 00:00:05,120
      获得神豪系统开局获得九千万亿
    """
    # 创建父目录（如果不存在），防止只有文件名无路径时 dirname("") 抛异常
    dir_path = os.path.dirname(output_path)
    if dir_path:                                    # dirname("") 返回 ""，跳过
        os.makedirs(dir_path, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):       # 序号从1开始，符合SRT规范
            f.write(f"{i}\n")
            f.write(f"{format_srt_time(seg['start'])} --> {format_srt_time(seg['end'])}\n")
            f.write(f"{seg['text']}\n")
            f.write("\n")                             # 片段之间空行


def save_txt(segments: list, output_path: str) -> None:
    """
    将片段列表写入纯文本文件（每行一段文字，无时间信息）。

    参数
    ----
    segments : list
        [{"start": float, "end": float, "text": str}, ...]
    output_path : str
        输出文件路径
    """
    dir_path = os.path.dirname(output_path)
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for seg in segments:
            # 每段一行，保留原文，不含时间戳
            f.write(seg["text"] + "\n")


# ═══════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════

def main() -> None:
    """
    三阶段流水线：
      [1/3] 加载模型（一次性）
      [2/3] 顺序转录每个 chunk（错误隔离，单chunk失败不影响其他）
      [3/3] 合并结果并写入 SRT / TXT / JSON 文件
    """
    total_start = time.time()

    # ── 阶段1：加载模型 ────────────────────────────────
    # medium 模型约 5GB，float16 加载到 GPU 约需 130 秒
    # 这是目前最耗时的单一操作，用户需耐心等待
    print(f"[1/3] 加载模型 {MODEL_SIZE} ...")
    sys.stdout.flush()                              # 立即显示不过缓冲
    load_start = time.time()
    model = WhisperModel(
        MODEL_SIZE,
        device=DEVICE,
        compute_type=COMPUTE_TYPE,
    )
    load_elapsed = time.time() - load_start
    print(f"[1/3] 模型加载完成，耗时 {load_elapsed:.1f}秒")
    sys.stdout.flush()

    # ── 阶段2：顺序转录每个 chunk ──────────────────────
    print(f"[2/3] 开始转录 {len(CHUNKS)} 个 chunk ...")
    sys.stdout.flush()

    all_segments  = []                              # 汇总所有片段
    chunk_errors  = []                               # 收集失败chunk

    # ⚠️ 注意：必须顺序执行，禁止多线程/多进程
    # 原因：CUDA 操作非线程安全，同一 model 实例并发调用会争抢 context
    for idx, (chunk_path, time_offset) in enumerate(CHUNKS, 1):
        chunk_base = os.path.basename(chunk_path)

        # 进度打印：同行覆盖（... 后跟结果）
        print(f"  [{idx}/{len(CHUNKS)}] {chunk_base} (offset={time_offset}s) ...", end="", flush=True)

        result = transcribe_chunk(model, chunk_path, time_offset)

        if result["error"]:
            # 打印失败信息（同行）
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

    # 按开始时间排序（理论上分chunk顺序已排好，sort 是安全保险）
    all_segments.sort(key=lambda x: x["start"])

    # 三个输出文件路径
    srt_path = f"{OUTPUT_PREFIX}.srt"
    txt_path = f"{OUTPUT_PREFIX}.txt"
    meta_path = f"{OUTPUT_PREFIX}_meta.json"

    save_srt(all_segments, srt_path)
    save_txt(all_segments, txt_path)

    total_elapsed = time.time() - total_start

    # 保存元数据 JSON（配置 + 耗时 + 片段数 + 错误记录）
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model":         MODEL_SIZE,
                "device":         DEVICE,
                "compute_type":   COMPUTE_TYPE,
                "beam_size":      BEAM_SIZE,
                "total_segments": len(all_segments),
                "load_time":      round(load_elapsed, 1),
                "total_time":     round(total_elapsed, 1),
                "chunks": [
                    {"path": c, "offset": o}
                    for c, o in CHUNKS
                ],
                # 记录失败chunk供排查
                "chunk_errors": [
                    {"chunk": c, "error": e}
                    for c, e in chunk_errors
                ],
            },
            f,
            indent=2,
            ensure_ascii=False,                    # 保留中文原文不转义
        )

    # ── 打印摘要 ───────────────────────────────────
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
