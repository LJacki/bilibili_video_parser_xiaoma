# B站视频音频转录项目

将 B 站视频的音频提取并转录为文字（字幕 SRT + 纯文本 TXT）。

**统一 CLI 脚本**，支持本地音频和 B站 URL，自动切分、一键转录。

---

## 目录结构

```
bilibili_video_parser/
├── README.md                  # 本文档
│   ├── transcribe.py            # ✅ 统一 CLI 转录脚本
├── venv/                     # Python 虚拟环境
├── scratchpad.md              # 随手记
└── data/
    ├── audio/
    │   ├── BV1tj411m7Un.mp3       # 原始音频（78MB，约55分钟）
    │   ├── test_1min.mp3           # 1分钟测试音频
    │   ├── chunk_0_2min.mp3         # 2分钟测试切片
    │   └── chunks/                  # 切分后的6个chunk
    │       ├── chunk_0.mp3  9.6MB  550s
    │       ├── chunk_1.mp3  9.8MB  550s
    │       ├── chunk_2.mp3  9.8MB  550s
    │       ├── chunk_3.mp3  9.6MB  550s
    │       ├── chunk_4.mp3  9.8MB  550s
    │       └── chunk_5.mp3   11MB  550s
    ├── output/
    │   ├── BV1tj411m7Un.srt        # ✅ 最终 SRT 字幕（118KB）
    │   ├── BV1tj411m7Un.txt        # ✅ 最终纯文本（50KB，1960行）
    │   ├── BV1tj411m7Un_meta.json  # ✅ 转录元数据
    │   ├── test_result.txt          # 测试结果（早期）
    │   └── test_segments.txt        # 测试片段（早期）
    └── transcripts/                 # 预留目录（未使用）
```

---

## 依赖环境

### 硬件
- GPU: NVIDIA RTX 5060 Ti 16GB
- 环境: WSL2 (CUDA 13.2, Driver 595.79)

### Python 包
```
faster-whisper >= 1.0.0
torch (with CUDA)
ctranslate2
ffmpeg (系统级)
```

### 安装
```bash
cd /mnt/d/AIGC_ENV/AI_Project/bilibili_video_parser
python -m venv venv
source venv/bin/activate
pip install faster-whisper torch --index-url https://download.pytorch.org/whl/cu130
# ffmpeg 系统级安装（WSL下）
sudo apt install ffmpeg
```

---

## 使用方法

### 1. 激活环境
```bash
cd /mnt/d/AIGC_ENV/AI_Project/bilibili_video_parser
source venv/bin/activate
```

### 2. 执行转录

```bash
# 本地音频文件
python transcribe.py --audio video.mp3 --output data/output/BVxxx

# B站URL（自动下载音频+转录）
python transcribe.py --url "https://www.bilibili.com/video/BVxxx?p=14" --output data/output/BVxxx_p14

# 长视频调整chunk大小（默认20分钟，beam=1安全值）
python transcribe.py --audio long.mp3 --output data/output/xxx --chunk-minutes 15
```

**CLI 参数**:

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--audio` | 本地音频文件路径 | - |
| `--url` | B站视频URL（与--audio互斥） | - |
| `--output` | 输出文件前缀（必填） | - |
| `--chunk-minutes` | 单个chunk最大分钟数 | 20 |
| `--model` | Whisper模型规格 | medium |
| `--device` | 推理设备 | cuda |
| `--language` | 音频语言 | zh |
| `--keep-chunks` | 保留切分后的chunk文件 | 不保留 |

### 3. 输出

```
==================================================
[1/4] 获取音频
  时长: 14m6s (847秒)

[2/4] 切分音频（阈值: 20分钟/chunk）
  无需切分（14m6s ≤ 20m0s），单chunk转录

[3/4] 加载模型 medium ...
      模型加载完成，耗时 136.4秒

      开始转录 1 个 chunk ...
  [1/1] ... 完成: 527片段, 0m46s

[4/4] 合并 527 个片段，写入文件 ...

==================================================
 转录完成
  总片段数 : 527
  模型加载 : 136.4秒
  转录耗时 : 46.6秒
  总  耗 时 : 183.0秒 (3.0分钟)
  SRT 路径 : data/output/BVxxx.srt
  TXT 路径 : data/output/BVxxx.txt
  元数据   : data/output/BVxxx_meta.json
==================================================
```

---

## 转录脚本配置说明

`transcribe_chunks.py` 关键配置：

```python
MODEL_SIZE   = "medium"    # 模型：medium 效果好，small 更快
DEVICE      = "cuda"       # GPU 加速
COMPUTE_TYPE = "float16"  # 半精度
BEAM_SIZE   = 1            # ⚠️ 必须为1，beam≥3会导致长音频超时
LANGUAGE    = "zh"        # 显式指定中文，省去检测开销
```

CHUNKS 数组定义每个分片的路径和对应时间偏移（秒）。

---

## 排查记录

### 问题1: ThreadPoolExecutor 并发导致 GPU 卡死

**现象**: 脚本启动后模型加载完成，但6个chunk转录全部卡住，无任何输出，进程不退出。

**根因**:
- faster-whisper 底层使用 CUDA，CUDA 操作非线程安全
- 同一模型的多个 `transcribe()` 并发调用争抢同一个 GPU context
- 6路并发 + medium + beam_size=5 → GPU 完全堵死

**解决**: 移除 ThreadPoolExecutor，改为顺序 for 循环执行。

---

### 问题2: beam_size=5 导致长音频超时

**现象**:
- 1分钟测试音频 beam=5 正常（19秒，2片段）
- 9分钟 chunk beam=1 正常（30秒，298片段）
- 9分钟 chunk beam=5 超过300秒仍未返回

**实测数据**:

| beam_size | 9分钟音频耗时 | 片段数 | 结果 |
|-----------|-------------|--------|------|
| 1 | ~30秒 | ~300 | ✅ 正常 |
| 3 | >300秒超时 | - | ❌ 超时 |
| 5 | >300秒超时 | - | ❌ 超时 |

**结论**: beam_size 越大，生成片段越少（多句合并）、耗时越长。9分钟音频 beam≥3 直接卡死。

**解决**: `BEAM_SIZE = 5` → `BEAM_SIZE = 1`

---

### 问题3: 空路径导致 makedirs 异常

**现象**: `save_srt`/`save_txt` 在 output_path 只有文件名无目录时，`os.path.dirname("")` 返回空字符串，`makedirs("")` 抛 ValueError。

**解决**: 加空路径判断：
```python
dir_path = os.path.dirname(output_path)
if dir_path:
    os.makedirs(dir_path, exist_ok=True)
```

---

### 问题4: 语言检测开销

**现象**: 每个 chunk 重复调用自动语言检测，稍微增加耗时。

**解决**: 显式指定 `language="zh"`，跳过检测。

---

## 性能参考

| 指标 | 数值 |
|------|------|
| 原始音频时长 | 约55分钟（3300秒） |
| 切分方式 | 6个chunk，每chunk约550秒 |
| 模型 | faster-whisper medium |
| GPU显存峰值 | ~4.3GB / 16GB |
| 模型加载耗时 | ~130秒 |
| 转录耗时 | ~190秒 |
| **总耗时** | **~5.3分钟** |
| 片段总数 | 1960 |
| 输出SRT大小 | 118KB |
| 输出TXT大小 | 50KB |

---

## 文件说明

### transcribe.py
统一 CLI 转录脚本。支持 `--audio` 本地文件和 `--url` B站链接，自动判断是否切分（默认20分钟阈值），输出 SRT/TXT/JSON。

---

## 相关技能

调试方法已整理为可复用技能：
```
media/bilibili-audio-transcription
```

---

## 视频学习工作流（Obsidian 笔记积累）

从 B 站视频提取知识、沉淀为 Obsidian 笔记的完整流程。

### 流程概览

```
收到视频链接
    ↓
1. 下载音频（yt-dlp）
    ↓
2. Whisper 转录（文本）
    ↓
3. 文本分析 + 知识点提取
    ↓
4. 创建 Obsidian 笔记（源笔记 + 关联笔记）
    ↓
5. 更新索引（00 - Index.md）
    ↓
6. Git 提交
```

### 详细步骤

#### Step 1：下载音频
```bash
yt-dlp -x --audio-format mp3 --audio-quality 0 \
  -o "data/audio/%(title)s.%(ext)s" "<B站视频URL>"
```

#### Step 2：检查音频时长
```bash
ffprobe -v error -show_entries format=duration \
  -of default=noprint_wrappers=1:nokey=1 "音频文件路径"
```

- **< 10 分钟**：无需切分，直接转录
- **> 10 分钟**：按 ~550s 切分多个 chunk，用 `transcribe_chunks.py`

#### Step 3：转录
```bash
# 短音频（<10min）直接用内联命令
source venv/bin/activate
python -c "
from faster_whisper import WhisperModel
model = WhisperModel('medium', device='cuda', compute_type='float16')
segments, info = model.transcribe('音频路径', beam_size=1, language='zh')
for s in list(segments):
    print(f'[{s.start:.1f}-{s.end:.1f}] {s.text.strip()}')
"
```

#### Step 4：分析 + 创建 Obsidian 笔记

笔记规范：
- **Frontmatter** 必须包含：`type`、`source`（B站链接）、`title`、`creator`、`date`、`tags`
- **来源标注**：每个笔记必须注明视频 URL 和创作者
- **双向链接**：与其他相关笔记使用 `[[笔记名]]` 链接
- **元数据**：记录原始音频路径、转录片段数、时长、模型配置

#### Step 5：Obsidian 笔记库结构
```
Obsidian AI Vault/
├── 00 - Index.md                    # 索引入口（更新此文件）
├── <视频主题>.md                   # 主笔记（源笔记）
└── <关联概念>.md                   # 关联概念笔记（如多智能体协作等）
```

### 已创建笔记

| 笔记 | 来源视频 | 日期 |
|------|---------|------|
| [[Hermes v0.13 看板（Kanban）实测]] | BV1b35G6sEdM | 2026-05-13 |
| [[多智能体协作（Multi-Agent Collaboration）]] | 关联概念 | 2026-05-13 |

### Obsidian Vault 路径
```
/mnt/d/AIGC_ENV/AI_Project/Obsidian AI Vault/
```

### 笔记质量标准

每篇笔记需包含：
- ✅ 来源视频 URL（B站链接）
- ✅ 创作者信息
- ✅ 核心概念定义
- ✅ 关键操作步骤
- ✅ 适用场景 / 不适用场景
- ✅ WikiLink 与其他笔记的双向关联
- ✅ 元数据（音频路径、片段数、时长、转录模型）
- ✅ 相关参考资料

### Git 提交规范
```bash
# 每次新增笔记后提交
git add .
git commit -m "笔记: <视频/主题名>

- 来源: <B站链接>
- 核心概念: <1-2句>
- 关联笔记: <相关笔记名>"
```

---

## 更新日志

### 2026-05-15 — v2.0 重构

**统一 CLI 脚本**
- 合并 `transcribe_chunks.py` / `transcribe_p14.py` / 旧 `transcribe.py` 为单一 `transcribe.py`
- 新增 `--audio` / `--url` CLI 参数，一键转录
- 新增自动切分：超过 chunk-minutes 阈值自动 ffmpeg 切分
- 新增 `--url` 模式：自动 yt-dlp 下载B站音频
- 默认 chunk 阈值从 9 分钟提到 20 分钟（beam=1 实测安全）
- 删除重复脚本 (-674 行)

**新增视频转录**
- BV1bMRpBmEPE 第14集「Hermes Agent 最佳实践」— 527片段，3.1分钟
- 创建 Obsidian 笔记：[[Hermes Agent 最佳实践（11条）]]

**修复**
- `.gitignore` 覆盖 `data/audio/**/*.mp3` 子目录

### 2026-05-13 — v1.0 初始版本
- BV1tj411m7Un（55分钟有声书）— 1960片段，5.3分钟
- BV1b35G6sEdM（Hermes Kanban实测）— 253片段
- 踩坑：beam_size≥3 超时，CUDA非线程安全，language显式指定
- 建立 Obsidian 工作流
