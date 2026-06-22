import os
import re
import json
from pathlib import Path
from typing import Dict, List
import pandas as pd

# ===================== 这里改路径 =====================
# 每个模型对应的 save_model 目录
ROOT = Path(__file__).resolve().parents[1]

SAVE_ROOTS: Dict[str, str] = {
    # wav.py 里 --save-dir 对应的目录
    # 注意：你如果训练时改了参数，这里也要改成实际路径
    "wav":  str(ROOT / "Wav" / "save_model"),

    # bert.py 里 SAVE_DIR
    "bert": str(ROOT / "Bert" / "save_model"),

    # clip.py 里 SAVE_DIR
    "clip": str(ROOT / "clip" / "save_model"),
}

# 三类模型的 summary 文件命名规则（来自你的代码）
SUMMARY_PATTERNS = {
    "wav":  re.compile(r"fold(\d+)_best_summary\.json$"),
    "bert": re.compile(r"text_fold(\d+)_best_summary_text\.json$"),
    "clip": re.compile(r"clip_fold(\d+)_best_summary_clip\.json$"),
}

# 三类模型的最终 best 模型文件名（根据代码里拼的名字反推）
BEST_MODEL_NAME = {
    "wav":  lambda fold: f"fold{fold}_best_head.pth",
    "bert": lambda fold: f"text_fold{fold}_best_model.pth",
    "clip": lambda fold: f"clip_fold{fold}_best_model.pth",
}

OUT_XLSX = "best_models_per_fold.xlsx"
# =====================================================


def collect_one_model(model_name: str, save_dir: str) -> List[dict]:
    """
    从某个模型的 save_model 目录里：
      - 找到每一折的 *_best_summary*.json
      - 只取 meta["chosen"]（这一折最终 best）
      - 补上 fold_id / best_model_path / reason 等信息
    """
    rows: List[dict] = []
    pattern = SUMMARY_PATTERNS[model_name]

    if not os.path.isdir(save_dir):
        print(f"[WARN] 模型 {model_name} 的保存目录不存在: {save_dir}")
        return rows

    for fname in os.listdir(save_dir):
        m = pattern.match(fname)
        if not m:
            continue

        fold_id = int(m.group(1))
        fpath = os.path.join(save_dir, fname)

        try:
            with open(fpath, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception as e:
            print(f"[WARN] 读取 {fpath} 失败: {e}")
            continue

        chosen = meta.get("chosen", {})
        reason = meta.get("reason", "")
        test_tol = meta.get("test_tolerance", None)

        # 代码里另存了一份“标准命名”的 best 模型，我们把这个路径也列出来
        best_model_fname = BEST_MODEL_NAME[model_name](fold_id)
        best_model_path = os.path.join(save_dir, best_model_fname)

        row = {
            "model": model_name,
            "fold": fold_id,

            # 训练信息
            "epoch": chosen.get("epoch"),
            "orig_ckpt_path": chosen.get("path"),   # 原始候选 ckpt 的路径
            "best_model_path": best_model_path,     # 统一命名的 best 模型路径

            # 验证集指标（不同模型字段略有差异，不存在的会变成 NaN）
            "val_rmse": chosen.get("val_rmse"),
            "val_r2": chosen.get("val_r2"),
            "val_mae": chosen.get("val_mae"),       # wav 有，bert/clip 没有
            "val_loss": chosen.get("val_loss"),     # bert/clip 有，wav 没有

            # 测试集指标
            "test_rmse": chosen.get("test_rmse"),
            "test_r2": chosen.get("test_r2"),
            "test_mae": chosen.get("test_mae"),
            "test_loss": chosen.get("test_loss"),

            # 选模策略信息
            "select_reason": reason,
            "test_tolerance": test_tol,
        }

        rows.append(row)

    return rows


def main():
    all_rows: List[dict] = []

    for model_name, save_dir in SAVE_ROOTS.items():
        rows = collect_one_model(model_name, save_dir)
        if not rows:
            print(f"[INFO] 模型 {model_name} 没有找到任何 *_best_summary*.json")
        all_rows.extend(rows)

    if not all_rows:
        print("没有读到任何 best 模型信息，请检查 SAVE_ROOTS 和命名规则。")
        return

    df = pd.DataFrame(all_rows)
    df.sort_values(["model", "fold"], inplace=True)

    # 导出到 Excel：总表 + 按模型拆分的子表
    with pd.ExcelWriter(OUT_XLSX, engine="xlsxwriter") as writer:
        # 所有模型、所有折
        df.to_excel(writer, sheet_name="all", index=False)

        # 每个模型单独一张表
        for model_name in sorted(df["model"].unique()):
            sub = df[df["model"] == model_name]
            sheet = model_name[:31]  # sheet 名不能超过 31 字符
            sub.to_excel(writer, sheet_name=sheet, index=False)

    print(f"✅ 已导出每折 best 模型信息到: {OUT_XLSX}")


if __name__ == "__main__":
    main()
