import os
import re
import json
from pathlib import Path
from typing import List, Dict
import numpy as np

import torch
import librosa
import soundfile as sf
import warnings
from transformers import WhisperProcessor, WhisperForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]

# ================== 配置区（按你的实际路径改） ==================

# 四个音频根目录：每个子文件夹 = 一个受试者
AUDIO_ROOTS = [
    str(ROOT / "dataset" / "audio" / "sentence_repetition"),
    str(ROOT / "dataset" / "audio" / "countdown"),
    str(ROOT / "dataset" / "audio" / "picture_description"),
    str(ROOT / "dataset" / "audio" / "semantic_fluency"),
]

# 标签文件（每个受试者子文件夹中应存在这个文件）
LABEL_FILENAME = "label.txt"

# Whisper 本地模型路径（你现在替换成 Belle）
WHISPER_MODEL_PATH = str(ROOT / "models" / "Belle-whisper-large-v3-zh")

# Whisper 语言：中文
WHISPER_LANGUAGE = "zh"

# 设备：cuda / cpu
WHISPER_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 目标采样率
TARGET_SR = 16000

# 合并音频输出目录（给 CLIP 用）
MERGED_AUDIO_DIR = str(ROOT / "dataset" / "merged_audio")
OVERWRITE_MERGED = False

# ASR 缓存文件（避免重复转写）
ASR_CACHE_PATH = str(ROOT / "dataset" / "asr_cache.json")

# 最终输出 JSON
OUTPUT_JSON = str(ROOT / "dataset" / "output_data.json")


# ================== 文本清洗相关（原逻辑保留） ==================

def clean_asr_text(text: str) -> str:
    """
    通用清洗：
      - 去掉多余空白
      - 统一标点/空格
    """
    text = (text or "").strip()
    if not text:
        return ""
    text = re.sub(r"\s+", " ", text)
    return text


ANIMAL_WORDS = {
    "狗", "猫", "马", "牛", "羊", "猪", "鸡", "鸭", "鹅", "鱼", "鸟", "兔", "熊", "虎", "狮",
    "猴", "狼", "象", "鹿", "蛇", "龟", "鼠", "龙", "豹", "狐狸", "老鼠", "青蛙", "乌龟",
}


def clean_semantic_fluency_text(text: str) -> str:
    """
    语义流畅任务清洗：
      - 去空白
      - 统计动物词（简单匹配）
    """
    text = clean_asr_text(text)
    if not text:
        return ""
    return text


def count_animals(text: str) -> int:
    text = clean_asr_text(text)
    if not text:
        return 0
    return len({w for w in ANIMAL_WORDS if w in text})


def clean_countdown_text(text: str) -> str:
    """
    倒数任务清洗：
      - 只保留“看起来像数字”的 token（阿拉伯数字/中文数字）
      - 按原顺序拼回去
    """
    text = (text or "").strip()
    if not text:
        return ""
    tokens = re.split(r"\s+", text)

    def is_number_token(tok: str) -> bool:
        if re.fullmatch(r"[0-9]+", tok):
            return True
        if re.fullmatch(r"[零一二三四五六七八九十百千万亿]+", tok):
            return True
        return False

    kept = [t for t in tokens if is_number_token(t)]
    return " ".join(kept).strip()


def clean_sentence_repetition_text(text: str) -> str:
    """
    句子复述任务清洗：这里只做基础清洗
    """
    return clean_asr_text(text)


def clean_picture_description_text(text: str) -> str:
    """
    图片描述任务清洗：这里只做基础清洗
    """
    return clean_asr_text(text)


# ================== 数据收集 ==================

AUDIO_EXTS = {
    ".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac",
}


def read_label(label_path: Path) -> float:
    """
    label.txt 中存 MoCA 分数，形如： 23 或 23.0
    """
    try:
        s = label_path.read_text(encoding="utf-8", errors="ignore").strip()
        return float(s)
    except Exception:
        return float("nan")


def collect_samples(audio_roots: List[str], label_filename: str = "label.txt") -> List[Dict]:
    """
    收集所有样本：
      - 每个 root 下每个子文件夹为一个 person
      - person 文件夹内含 label.txt
      - root 下音频文件为该任务的音频段
    输出结构：
      {
        "person": "xxx",
        "label": 23.0,
        "audio_files": [Path(...), ...],  # 全部音频段（四任务拼一起）
        "task_map": {audio_path_str: task_name}
      }
    """
    persons = {}
    for root in audio_roots:
        root_p = Path(root)
        if not root_p.exists():
            continue
        for person_dir in root_p.iterdir():
            if not person_dir.is_dir():
                continue
            person_id = person_dir.name
            label_path = person_dir / label_filename
            if not label_path.exists():
                continue
            label = read_label(label_path)
            if np.isnan(label):
                continue

            # 初始化
            if person_id not in persons:
                persons[person_id] = {
                    "person": person_id,
                    "label": float(label),
                    "audio_files": [],
                    "task_map": {},   # audio_path_str -> task_name
                }

            # 收集音频
            for fp in sorted(person_dir.iterdir()):
                if fp.is_file() and fp.suffix.lower() in AUDIO_EXTS:
                    persons[person_id]["audio_files"].append(str(fp))
                    persons[person_id]["task_map"][str(fp)] = root_p.name  # 用根目录名做任务名

    samples = list(persons.values())
    print(f"[Collect] 共收集样本数: {len(samples)}")
    return samples


# ================== ASR 缓存 ==================

def load_asr_cache(p: str) -> Dict[str, str]:
    p = str(p)
    if not p or (not Path(p).exists()):
        return {}
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
        return {}
    except Exception:
        return {}


def save_asr_cache(cache: Dict[str, str], p: str):
    p = str(p)
    if not p:
        return
    try:
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)
        print(f"[ASR] 缓存已写出: {p} (条目数={len(cache)})")
    except Exception as e:
        print(f"[ASR] 缓存写出失败: {p} | {e}")


# ================== ASR 转写 + 合并音频 ==================

def load_audio_mono_resample(path: Path, target_sr: int = 16000):
    """
    统一音频读取：
      - 优先用 soundfile 读取（对 wav/flac/ogg 更稳更快）
      - 失败再用 librosa（对 mp3/m4a/aac 更兼容，但可能走 audioread）
    返回：float32 的 mono 波形 + 采样率（确保为 target_sr）
    """
    path = Path(path)
    try:
        y, sr = sf.read(str(path), always_2d=False)
        if hasattr(y, "ndim") and y.ndim > 1:
            y = y.mean(axis=1)
    except Exception:
        # librosa.load 可能出现 PySoundFile/audioread 的 warning，这里统一静默处理（不影响读取正确性）
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"PySoundFile failed.*")
            warnings.filterwarnings("ignore", category=FutureWarning, message=r"librosa\.core\.audio\.__audioread_load.*")
            y, sr = librosa.load(str(path), sr=None, mono=True)

    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    return y.astype(np.float32), sr


def transcribe_one(
    processor: WhisperProcessor,
    model: WhisperForConditionalGeneration,
    audio_path: Path,
    cache: Dict[str, str],
    device: str,
    language: str,
) -> str:
    """
    用 HuggingFace Whisper 转写单个音频，带缓存 + 文本清洗。
    如果命中缓存，也会走 clean_asr_text，并回写缓存。
    """
    # 缓存 key 加上模型标识，避免换模型后误命中旧缓存
    model_tag = getattr(getattr(model, "config", None), "_name_or_path", "") or getattr(model, "name_or_path", "")
    key = f"{model_tag}::{audio_path.resolve()}"

    # 命中缓存：也做一次清洗，并回写缓存（clean_asr_text 是幂等的）
    if key in cache and cache[key]:
        txt = clean_asr_text(cache[key])
        cache[key] = txt
        return txt

    try:
        # 读入音频并重采样到 TARGET_SR（优先 soundfile，失败再 librosa）
        audio, sr = load_audio_mono_resample(audio_path, target_sr=TARGET_SR)

        # 简单去掉前后静音，减少空白对识别的干扰（失败就忽略）
        try:
            audio, _ = librosa.effects.trim(audio, top_db=25)
        except Exception:
            pass

        # 尽量返回 attention_mask（如果当前 transformers 版本支持）
        try:
            inputs = processor(
                audio,
                sampling_rate=TARGET_SR,
                return_tensors="pt",
                return_attention_mask=True,
            )
        except TypeError:
            inputs = processor(audio, sampling_rate=TARGET_SR, return_tensors="pt")

        input_features = inputs.input_features.to(device)
        attn = getattr(inputs, "attention_mask", None)
        if attn is None:
            # Whisper 的 input_features 一般不需要 padding，这里显式给一个全 1 的 mask，避免 transformers 的警告
            attn = torch.ones(
                (input_features.shape[0], input_features.shape[-1]),
                dtype=torch.long,
                device=input_features.device,
            )
        else:
            attn = attn.to(device)

        gen_kwargs = {"attention_mask": attn}

        with torch.no_grad():
            # 优先使用新风格：在 generation_config 里指定 language/task（更少触发 forced_decoder_ids 的弃用 warning）
            try:
                model.generation_config.task = "transcribe"
                model.generation_config.language = language
                pred_ids = model.generate(input_features, **gen_kwargs)
            except Exception:
                # 兼容旧版本：退回 forced_decoder_ids
                forced_ids = processor.get_decoder_prompt_ids(language=language, task="transcribe")
                pred_ids = model.generate(input_features, forced_decoder_ids=forced_ids, **gen_kwargs)

        txt = processor.batch_decode(pred_ids, skip_special_tokens=True)[0]
        txt = clean_asr_text(txt)
    except Exception as e:
        print(f"[ASR] 转写失败: {audio_path} | {e}")
        txt = ""

    cache[key] = txt
    return txt


def merge_audio_for_sample(
    sample: Dict,
    out_dir: str,
    target_sr: int = 16000,
    overwrite: bool = False
) -> str:
    """
    把该样本的所有音频段拼接成一个 person_id.wav，给 CLIP 用。
    返回合并后 wav 的路径（可能为空字符串）。
    """
    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)
    out_wav = out_dir_p / f"{sample['person']}.wav"
    rel_wav = out_wav.relative_to(ROOT).as_posix() if out_wav.is_relative_to(ROOT) else str(out_wav)

    if out_wav.exists() and (not overwrite):
        return rel_wav

    waves = []
    for fp in sample["audio_files"]:
        fp = Path(fp)
        try:
            y, sr = load_audio_mono_resample(fp, target_sr=target_sr)
            waves.append(y)
        except Exception as e:
            print(f"[Audio] 读取失败，跳过: {fp} | {e}")

    if not waves:
        print(f"[Audio] {sample['person']} 没有成功读取的音频，跳过合并")
        return ""

    merged = np.concatenate(waves)
    try:
        sf.write(str(out_wav), merged, target_sr)
        print(f"[Audio] 写出合并音频: {out_wav} | 时长={len(merged)/target_sr:.2f}s | 段数={len(waves)}")
        return rel_wav
    except Exception as e:
        print(f"[Audio] 写出失败: {out_wav} | {e}")
        return ""


# ================== 构造统一 JSON 条目 ==================

def build_entries(
    samples: List[Dict],
    processor: WhisperProcessor,
    model: WhisperForConditionalGeneration,
    cache: Dict[str, str],
    device: str,
    language: str,
    merged_audio_dir: str,
    target_sr: int,
    overwrite_merged: bool
) -> List[Dict]:
    """
    对所有样本：
      - Whisper 转写所有音频 -> 按文件名分到 4 个任务字段
      - 合并音频 -> audio_path
      - 构造统一的字典条目（既给 bert 用，也给 CLIP 用）
    """
    data = []
    dropped_short_segments = 0
    count_other_segments = 0

    for idx, s in enumerate(samples, 1):
        sr_texts = []
        cd_text = ""
        pic_text = ""
        fl_text = ""
        other_texts = []

        # 逐段转写
        for fp in s["audio_files"]:
            task_name = s["task_map"].get(fp, "other")
            txt = transcribe_one(
                processor=processor,
                model=model,
                audio_path=Path(fp),
                cache=cache,
                device=device,
                language=language,
            )
            # 丢弃极短转写（防止噪声段污染）
            if len(txt) < 1:
                dropped_short_segments += 1
                continue

            if "sentence" in task_name.lower():
                sr_texts.append(clean_sentence_repetition_text(txt))
            elif "count" in task_name.lower():
                cd_text = clean_countdown_text(txt)
            elif "picture" in task_name.lower():
                pic_text = clean_picture_description_text(txt)
            elif "semantic" in task_name.lower():
                fl_text = clean_semantic_fluency_text(txt)
            else:
                count_other_segments += 1
                other_texts.append(clean_asr_text(txt))

        other_text = " ".join([t for t in other_texts if t]).strip()

        # 合并音频（给 CLIP 用）
        merged_path = merge_audio_for_sample(
            sample=s,
            out_dir=merged_audio_dir,
            target_sr=target_sr,
            overwrite=overwrite_merged
        )

        item = {
            "person": s["person"],
            "label": s["label"],
            "audio_path": merged_path,
            "Sentence Repetition Task": [t for t in sr_texts if t],
            "Countdown Task": cd_text,
            "Picture Description Task": pic_text,
            "Semantic Fluency Task": fl_text,
            "Other Task Text": other_text,
            "Semantic Fluency Animal Count": count_animals(fl_text),
        }

        data.append(item)

        if idx % 10 == 0 or idx == len(samples):
            print(f"[Build] 样本 {idx}/{len(samples)} 已处理")

    print(f"[Build] 共 {len(samples)} 个样本。")
    print(f"[Build] 丢弃的极短/无效转写段数: {dropped_short_segments}")
    print(f"[Build] 'other' 任务的转写段数: {count_other_segments}")
    return data


# ================== 主流程 ==================

def main():
    # 1) 收集所有样本
    samples = collect_samples(AUDIO_ROOTS, label_filename=LABEL_FILENAME)
    if not samples:
        print("[Main] 没有找到任何样本，请检查 AUDIO_ROOTS 是否正确。")
        return

    # 2) 加载 Whisper 模型（transformers 版本）
    device = WHISPER_DEVICE
    print(f"[Whisper] 正在从本地路径加载模型: {WHISPER_MODEL_PATH} 到 {device} ...")
    processor = WhisperProcessor.from_pretrained(WHISPER_MODEL_PATH)
    model = WhisperForConditionalGeneration.from_pretrained(WHISPER_MODEL_PATH)
    model.to(device)
    model.eval()

    # 优先用新的 task/language 方式配置（减少 forced_decoder_ids 的弃用 warning）
    try:
        model.generation_config.task = "transcribe"
        model.generation_config.language = WHISPER_LANGUAGE
    except Exception:
        pass

    print("[Whisper] 模型加载完成。")

    # 3) 加载 ASR 缓存
    cache = load_asr_cache(ASR_CACHE_PATH)
    print(f"[ASR] 已载入缓存条目: {len(cache)}")

    # 4) 跑所有样本：转写 + 合并音频 + 构造统一 JSON 条目
    data = build_entries(
        samples=samples,
        processor=processor,
        model=model,
        cache=cache,
        device=device,
        language=WHISPER_LANGUAGE,
        merged_audio_dir=MERGED_AUDIO_DIR,
        target_sr=TARGET_SR,
        overwrite_merged=OVERWRITE_MERGED,
    )

    # 5) 保存 ASR 缓存
    save_asr_cache(cache, ASR_CACHE_PATH)

    # 6) 写出统一的 JSON
    out_path = Path(OUTPUT_JSON)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"\n[JSON] 已写出统一数据文件: {out_path} (样本数={len(data)})")
    print("\n后续使用方式：")
    print(f"  1) 在 bert.py / CLIP 训练脚本里，将 DATA_JSON 改成：")
    print(f"       DATA_JSON = r\"{out_path}\"")
    print(f"  2) CLIP 训练时使用合并音频目录：")
    print(f"       --data-json \"{out_path}\"")
    print(f"       --audio-dir \"{MERGED_AUDIO_DIR}\"")


if __name__ == "__main__":
    main()
