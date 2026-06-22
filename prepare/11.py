# -*- coding: utf-8 -*-
"""
用 all_transcript.json（校准音频描述文本）作为权威索引来统计校准数据，
并与原始数据 excellent_data/only1/only2/only3 做对比。
不重命名任何音频文件。

运行：
python compare_by_transcript.py
"""

import os
import re
import json
import csv
from pathlib import Path
from collections import defaultdict, Counter

# =========================
# 1) 改这里的路径
# =========================
ROOT = Path(__file__).resolve().parents[1]
TRANSCRIPT_PATH = str(ROOT / "dataset" / "all_transcript.json")
DATASET_BASE    = str(ROOT)
RAW_ROOTS = [
    str(ROOT / "excellent_data"),
    str(ROOT / "only1"),
    str(ROOT / "only2"),
    str(ROOT / "only3"),
]
OUT_DIR = str(ROOT / "stat_out_by_transcript")


TASKS = ["倒数", "句重", "图描", "语流"]
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".wma",
              ".WAV", ".MP3", ".FLAC", ".OGG", ".M4A", ".AAC", ".WMA"}

def safe_mkdir(p: str):
    os.makedirs(p, exist_ok=True)

def is_audio_file(fn: str) -> bool:
    return os.path.splitext(fn)[1] in AUDIO_EXTS

def infer_task(s: str) -> str:
    """在路径/目录名里找四类任务关键字，找不到返回空串"""
    for t in TASKS:
        if t in s:
            return t
    return ""

def longest_chinese_block(s: str) -> str:
    """提取最长的连续中文片段（用于从混杂命名里抓人名）"""
    blocks = re.findall(r"[\u4e00-\u9fff]{2,}", s)
    if not blocks:
        return ""
    return max(blocks, key=len)

def normalize_person_key(s: str) -> str:
    """
    生成用于对齐的 person_key：
    - 优先取最长中文块（2字以上）
    - 否则就做轻度清洗后返回原串（应对 BC002 / PD016 这种ID）
    """
    cn = longest_chinese_block(s)
    if cn:
        return cn

    s = s.strip()
    s = re.sub(r"(?i)\.wav$", "", s)
    s = re.sub(r"[_\s\-]+", "", s)
    s = re.sub(r"[?？'‘’“”]", "", s)
    return s

def parse_calibrated_from_transcript(transcript_path: str, dataset_base: str):
    """
    返回：
      cal_person: dict[person_key] -> 统计信息
      cal_missing_files: list[rel_path]（文本里有，但磁盘不存在，可选统计）
    """
    cal_person = defaultdict(lambda: {
        "n_segments": 0,
        "tasks": set(),
        "dirs": set(),
        "examples": [],   # 少量样例路径便于排查
    })
    cal_missing_files = []

    with open(transcript_path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                # 有些文件开头可能被截断/混入非JSON行，直接跳过
                continue

            rel = obj.get("audio", {}).get("path", "")
            if not rel:
                continue

            # 统一成系统路径
            rel_os = rel.replace("/", os.sep)

            # 绝对路径（可选：用于核验文件是否存在）
            abs_path = os.path.join(dataset_base, rel_os)
            if not os.path.exists(abs_path):
                cal_missing_files.append(rel)

            # 从 rel_path 里抓“校准目录名”（dataset/wav/<SEG_DIR>/xxx.wav）
            parts = rel.split("/")
            seg_dir = parts[2] if len(parts) >= 3 else ""   # dataset, wav, SEG_DIR, file
            task = infer_task(seg_dir) or infer_task(rel)

            # person_key：用 SEG_DIR 去掉后缀后再提取
            # 兼容：xxx.wav_segments / xxx_segments
            seg_base = re.sub(r"(?i)(\.wav)?_segments$", "", seg_dir).strip()
            # 去掉任务、性别、等级、年龄等干扰词（但不改文件名，只用于解析）
            tmp = seg_base
            for t in TASKS:
                tmp = tmp.replace(t, " ")
            tmp = re.sub(r"\b(男|女|正常|轻度|中度|重度)\b", " ", tmp)
            tmp = re.sub(r"\d+\s*岁", " ", tmp)
            tmp = re.sub(r"^\d{6,8}[_\s-]*", "", tmp)  # 去前缀日期/编号
            tmp = re.sub(r"[?？'‘’“”]", "", tmp)
            tmp = tmp.strip()

            person_key = normalize_person_key(tmp if tmp else seg_base)

            rec = cal_person[person_key]
            rec["n_segments"] += 1
            if task:
                rec["tasks"].add(task)
            rec["dirs"].add(seg_dir)
            if len(rec["examples"]) < 3:
                rec["examples"].append(rel)

    # set -> list
    for rec in cal_person.values():
        rec["tasks"] = sorted(rec["tasks"])
        rec["dirs"] = sorted(rec["dirs"])

    return cal_person, cal_missing_files

def scan_raw_roots(raw_roots):
    """
    原始：每个 root 下，每个子文件夹=一个人；子文件夹内若干音频文件
    """
    raw_person = defaultdict(lambda: {
        "raw_roots": set(),
        "raw_folder_paths": set(),
        "raw_audio_files": [],
        "raw_tasks": set(),
    })

    for root in raw_roots:
        if not os.path.isdir(root):
            continue

        for folder in sorted(os.listdir(root)):
            pdir = os.path.join(root, folder)
            if not os.path.isdir(pdir):
                continue

            audios = []
            for fn in os.listdir(pdir):
                fp = os.path.join(pdir, fn)
                if os.path.isfile(fp) and is_audio_file(fn):
                    audios.append(fp)
            if not audios:
                continue

            person_key = normalize_person_key(folder)

            rec = raw_person[person_key]
            rec["raw_roots"].add(os.path.basename(root))
            rec["raw_folder_paths"].add(pdir)
            rec["raw_audio_files"].extend(audios)

            # 任务：从文件名里找四类关键字
            for fp in audios:
                base = os.path.splitext(os.path.basename(fp))[0]
                t = infer_task(base)
                if t:
                    rec["raw_tasks"].add(t)

    for rec in raw_person.values():
        rec["raw_roots"] = sorted(rec["raw_roots"])
        rec["raw_folder_paths"] = sorted(rec["raw_folder_paths"])
        rec["raw_audio_files"] = sorted(set(rec["raw_audio_files"]))
        rec["raw_tasks"] = sorted(rec["raw_tasks"])

    return raw_person

def write_txt(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        for x in lines:
            f.write(str(x) + "\n")

def main():
    safe_mkdir(OUT_DIR)

    cal_person, cal_missing = parse_calibrated_from_transcript(TRANSCRIPT_PATH, DATASET_BASE)
    raw_person = scan_raw_roots(RAW_ROOTS)

    cal_people = set(cal_person.keys())
    raw_people = set(raw_person.keys())

    both = sorted(cal_people & raw_people)
    only_raw = sorted(raw_people - cal_people)
    only_cal = sorted(cal_people - raw_people)

    # 总体概览
    summary = [
        f"CAL(来自transcript) 人数: {len(cal_people)}",
        f"RAW 人数: {len(raw_people)}",
        f"交集人数: {len(both)}",
        f"仅 RAW:  {len(only_raw)}",
        f"仅 CAL:  {len(only_cal)}",
        f"transcript里存在但磁盘找不到的音频条数: {len(cal_missing)}",
    ]
    write_txt(os.path.join(OUT_DIR, "00_overall_summary.txt"), summary)
    write_txt(os.path.join(OUT_DIR, "01_only_in_raw.txt"), only_raw)
    write_txt(os.path.join(OUT_DIR, "02_only_in_cal.txt"), only_cal)
    if cal_missing:
        write_txt(os.path.join(OUT_DIR, "03_cal_missing_files.txt"), cal_missing)

    # 任务分布
    cal_task_counter = Counter()
    for rec in cal_person.values():
        cal_task_counter.update(rec["tasks"])

    raw_task_counter = Counter()
    for rec in raw_person.values():
        raw_task_counter.update(rec["raw_tasks"])

    write_txt(os.path.join(OUT_DIR, "04_cal_task_counts.txt"),
              [f"{k}\t{v}" for k, v in cal_task_counter.most_common()])
    write_txt(os.path.join(OUT_DIR, "05_raw_task_counts.txt"),
              [f"{k}\t{v}" for k, v in raw_task_counter.most_common()])

    # 逐人对比 CSV
    csv_path = os.path.join(OUT_DIR, "06_person_compare.csv")
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "person_key",
            "raw_audio_count", "raw_tasks", "raw_roots",
            "cal_segment_count", "cal_tasks", "cal_dir_count",
            "tasks_only_in_raw", "tasks_only_in_cal",
            "cal_example_paths"
        ])

        for person in sorted(raw_people | cal_people):
            r = raw_person.get(person)
            c = cal_person.get(person)

            raw_audio_count = len(r["raw_audio_files"]) if r else 0
            raw_tasks = r["raw_tasks"] if r else []
            raw_roots = r["raw_roots"] if r else []

            cal_seg_count = c["n_segments"] if c else 0
            cal_tasks = c["tasks"] if c else []
            cal_dir_count = len(c["dirs"]) if c else 0

            only_in_raw_tasks = sorted(set(raw_tasks) - set(cal_tasks))
            only_in_cal_tasks = sorted(set(cal_tasks) - set(raw_tasks))

            examples = c["examples"] if c else []

            w.writerow([
                person,
                raw_audio_count, " | ".join(raw_tasks), " | ".join(raw_roots),
                cal_seg_count, " | ".join(cal_tasks), cal_dir_count,
                " | ".join(only_in_raw_tasks), " | ".join(only_in_cal_tasks),
                " | ".join(examples),
            ])

    print("=== 完成 ===")
    print("输出目录：", os.path.abspath(OUT_DIR))
    print("逐人对比：", csv_path)

if __name__ == "__main__":
    main()
