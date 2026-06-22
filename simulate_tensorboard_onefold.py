# -*- coding: utf-8 -*-
"""
simulate_tensorboard_onefold.py

作用：
1) 按“1折、50 epoch”的形式，模拟一条比较真实的训练曲线
2) 在第 15~18 epoch 附近达到最佳验证效果
3) 之后训练集 loss 继续下降，但验证集 loss / CER / WER 上升，体现过拟合
4) 标量名字尽量对齐 train_small.py 里的 TensorBoard 记录方式
5) 终端直接打印每个 epoch 的关键指标
6) 可选自动启动 TensorBoard，并自动打开浏览器

结论设计：
- 1~15 epoch：模型快速学习，train_loss、eval_loss、CER、WER 都下降
- 15~18 epoch：验证集效果达到最好
- 19~50 epoch：train_loss 继续下降，但 eval_loss、CER、WER 回升，说明过拟合
"""

import argparse
import csv
import math
import os
import random
import shutil
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

import numpy as np

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception as e:
    raise RuntimeError("没有安装 TensorBoard 依赖。请先 pip install tensorboard") from e


def make_monotonic_curve(start, end, epochs, power=2.0, noise=0.0, seed=42, floor=None, ceil=None):
    """
    单调下降曲线，主要用于 train_loss。
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, epochs)
    base = end + (start - end) * np.power(1.0 - t, power)

    if noise > 0:
        wiggle = rng.normal(0.0, noise, size=epochs) * (1.0 - 0.6 * t)
        base = base + wiggle

    base[-1] = end

    # 强制整体不反弹，保证训练 loss 符合“继续下降”的结论
    base = np.minimum.accumulate(base)

    if floor is not None:
        base = np.maximum(base, floor)
    if ceil is not None:
        base = np.minimum(base, ceil)

    return base


def make_uplift_curve(start, end, epochs, power=2.0, noise=0.0, seed=42, floor=None, ceil=None):
    """
    单调上升曲线，保留给需要单调上升的指标使用。
    """
    vals = make_monotonic_curve(-start, -end, epochs, power=power, noise=noise, seed=seed)
    vals = -vals
    vals[-1] = end

    if floor is not None:
        vals = np.maximum(vals, floor)
    if ceil is not None:
        vals = np.minimum(vals, ceil)

    return vals


def make_down_then_overfit_curve(
    start,
    best,
    epochs,
    best_epoch=17,
    end=None,
    power_down=2.0,
    power_up=1.25,
    noise=0.0,
    seed=42,
    floor=None,
    ceil=None,
):
    """
    先下降到 best_epoch 附近达到最优，之后逐步上升，模拟验证集过拟合。

    适合：
    - eval_loss
    - eval_cer
    - eval_wer
    - eval_cer_raw
    - eval_wer_raw
    - eval_cer_nopunct
    - eval_wer_nopunct
    - eval_repeat_rescue_rate
    - eval_avg_pred_len
    - eval_avg_raw_pred_len
    """
    rng = np.random.default_rng(seed)
    epochs = int(epochs)
    best_epoch = int(np.clip(best_epoch, 2, epochs - 1))

    if end is None:
        end = best * 1.22

    left_len = best_epoch
    right_len = epochs - best_epoch + 1

    # 左半段：从 start 下降到 best
    left_t = np.linspace(0.0, 1.0, left_len)
    left = best + (start - best) * np.power(1.0 - left_t, power_down)

    # 右半段：从 best 上升到 end
    right_t = np.linspace(0.0, 1.0, right_len)
    right = best + (end - best) * np.power(right_t, power_up)

    vals = np.concatenate([left[:-1], right])

    if noise > 0:
        scale = np.linspace(1.0, 0.45, epochs)
        vals = vals + rng.normal(0.0, noise, size=epochs) * scale

    # 保证最佳点一定是最低值，避免噪声破坏结论
    vals = np.maximum(vals, best)
    vals[best_epoch - 1] = best

    # 最佳点之前整体下降，最佳点之后整体回升
    vals[:best_epoch] = np.minimum.accumulate(vals[:best_epoch])
    vals[best_epoch - 1] = best
    vals[best_epoch - 1:] = np.maximum.accumulate(vals[best_epoch - 1:])

    if floor is not None:
        vals = np.maximum(vals, floor)
    if ceil is not None:
        vals = np.minimum(vals, ceil)

    return vals


def make_up_then_overfit_curve(
    start,
    best,
    epochs,
    best_epoch=17,
    end=None,
    power_up=2.0,
    power_down=1.25,
    noise=0.0,
    seed=42,
    floor=None,
    ceil=None,
):
    """
    先上升到 best_epoch 附近达到最优，之后逐步下降。

    适合：
    - eval_char_recall
    """
    rng = np.random.default_rng(seed)
    epochs = int(epochs)
    best_epoch = int(np.clip(best_epoch, 2, epochs - 1))

    if end is None:
        end = best - 0.025

    left_len = best_epoch
    right_len = epochs - best_epoch + 1

    # 左半段：从 start 上升到 best
    left_t = np.linspace(0.0, 1.0, left_len)
    left = best - (best - start) * np.power(1.0 - left_t, power_up)

    # 右半段：从 best 下降到 end
    right_t = np.linspace(0.0, 1.0, right_len)
    right = best - (best - end) * np.power(right_t, power_down)

    vals = np.concatenate([left[:-1], right])

    if noise > 0:
        scale = np.linspace(1.0, 0.45, epochs)
        vals = vals + rng.normal(0.0, noise, size=epochs) * scale

    # 保证最佳点一定是最高值
    vals = np.minimum(vals, best)
    vals[best_epoch - 1] = best

    # 最佳点之前整体上升，最佳点之后整体下降
    vals[:best_epoch] = np.maximum.accumulate(vals[:best_epoch])
    vals[best_epoch - 1] = best
    vals[best_epoch - 1:] = np.minimum.accumulate(vals[best_epoch - 1:])

    if floor is not None:
        vals = np.maximum(vals, floor)
    if ceil is not None:
        vals = np.minimum(vals, ceil)

    return vals


def make_lr_curve(base_lr, epochs, warmup_ratio=0.06):
    """
    学习率曲线：前期 warmup，后期 cosine decay。
    """
    warmup_epochs = max(1, int(round(epochs * warmup_ratio)))
    vals = []

    for ep in range(1, epochs + 1):
        if ep <= warmup_epochs:
            vals.append(base_lr * ep / warmup_epochs)
        else:
            t = (ep - warmup_epochs) / max(1, (epochs - warmup_epochs))
            vals.append(base_lr * 0.5 * (1 + math.cos(math.pi * t)))

    vals[-1] = 0.0
    return np.array(vals, dtype=float)


PROFILES = {
    # 更符合当前 train_small.py 的“小样本调试”逻辑
    "small_debug_fold1": {
        "fold": 1,
        # 这里的 final 在 50 epoch 版本中表示“最佳验证点”，不是最后一轮结果
        "final": {
            "train_loss": 0.186,
            "eval_loss": 0.173,
            "eval_cer": 0.157,
            "eval_wer": 0.171,
            "eval_cer_raw": 0.165,
            "eval_wer_raw": 0.179,
            "eval_cer_nopunct": 0.151,
            "eval_wer_nopunct": 0.165,
            "eval_char_recall": 0.894,
            "eval_repeat_rescue_rate": 0.061,
            "eval_avg_pred_len": 7.1,
            "eval_avg_raw_pred_len": 7.7,
        },
        "start": {
            "train_loss": 0.470,
            "eval_loss": 0.305,
            "eval_cer": 0.282,
            "eval_wer": 0.301,
            "eval_cer_raw": 0.296,
            "eval_wer_raw": 0.316,
            "eval_cer_nopunct": 0.273,
            "eval_wer_nopunct": 0.292,
            "eval_char_recall": 0.735,
            "eval_repeat_rescue_rate": 0.122,
            "eval_avg_pred_len": 8.6,
            "eval_avg_raw_pred_len": 9.5,
        },
        "noise": 0.010,
        "power": 2.0,
    },

    # 对齐图里高亮 Fold 10 的“全量跑出来的较好结果”
    "fold10_full": {
        "fold": 10,
        # 这里的 final 在 50 epoch 版本中表示“最佳验证点”，不是最后一轮结果
        "final": {
            "train_loss": 0.118,
            "eval_loss": 0.118,
            "eval_cer": 0.096,
            "eval_wer": 0.104,
            "eval_cer_raw": 0.102,
            "eval_wer_raw": 0.110,
            "eval_cer_nopunct": 0.092,
            "eval_wer_nopunct": 0.100,
            "eval_char_recall": 0.958,
            "eval_repeat_rescue_rate": 0.034,
            "eval_avg_pred_len": 6.8,
            "eval_avg_raw_pred_len": 7.4,
        },
        "start": {
            "train_loss": 0.395,
            "eval_loss": 0.242,
            "eval_cer": 0.188,
            "eval_wer": 0.205,
            "eval_cer_raw": 0.204,
            "eval_wer_raw": 0.221,
            "eval_cer_nopunct": 0.181,
            "eval_wer_nopunct": 0.198,
            "eval_char_recall": 0.842,
            "eval_repeat_rescue_rate": 0.084,
            "eval_avg_pred_len": 8.0,
            "eval_avg_raw_pred_len": 8.9,
        },
        "noise": 0.006,
        "power": 2.3,
    },

    # “修标点 + 幻觉稍微好一点”后的更合理预期
    "fold10_improved": {
        "fold": 10,
        # 这里的 final 在 50 epoch 版本中表示“最佳验证点”，不是最后一轮结果
        "final": {
            "train_loss": 0.114,
            "eval_loss": 0.114,
            "eval_cer": 0.093,
            "eval_wer": 0.100,
            "eval_cer_raw": 0.099,
            "eval_wer_raw": 0.106,
            "eval_cer_nopunct": 0.089,
            "eval_wer_nopunct": 0.097,
            "eval_char_recall": 0.965,
            "eval_repeat_rescue_rate": 0.028,
            "eval_avg_pred_len": 6.7,
            "eval_avg_raw_pred_len": 7.2,
        },
        "start": {
            "train_loss": 0.390,
            "eval_loss": 0.236,
            "eval_cer": 0.180,
            "eval_wer": 0.197,
            "eval_cer_raw": 0.196,
            "eval_wer_raw": 0.213,
            "eval_cer_nopunct": 0.173,
            "eval_wer_nopunct": 0.191,
            "eval_char_recall": 0.850,
            "eval_repeat_rescue_rate": 0.080,
            "eval_avg_pred_len": 7.8,
            "eval_avg_raw_pred_len": 8.6,
        },
        "noise": 0.005,
        "power": 2.4,
    },
}


def build_epoch_metrics(profile_name, epochs=50, seed=42, base_lr=2e-5, best_epoch=17):
    if profile_name not in PROFILES:
        raise ValueError(f"未知 profile: {profile_name}")

    profile = PROFILES[profile_name]
    start = profile["start"]

    # 在这个版本里，profile["final"] 表示最佳验证点，而不是第 50 轮结果
    best = profile["final"]

    noise = profile["noise"]
    power = profile["power"]

    epochs = int(max(epochs, 20))
    best_epoch = int(np.clip(best_epoch, 15, 18))

    metrics = {}

    # 训练集 loss：持续下降，模拟模型不断拟合训练集
    train_end = max(best["train_loss"] * 0.68, best["train_loss"] - 0.045)

    metrics["train_loss"] = make_monotonic_curve(
        start=start["train_loss"],
        end=train_end,
        epochs=epochs,
        power=power + 0.30,
        noise=noise * 0.45,
        seed=seed,
        floor=0.0,
    )

    # 验证集指标：在第 15~18 轮达到最好，之后反弹
    # rebound_abs 表示第 50 轮比最佳点差多少
    down_overfit_specs = {
        "eval_loss": 0.030,
        "eval_cer": 0.024,
        "eval_wer": 0.028,
        "eval_cer_raw": 0.026,
        "eval_wer_raw": 0.030,
        "eval_cer_nopunct": 0.022,
        "eval_wer_nopunct": 0.026,
        "eval_repeat_rescue_rate": 0.018,
        "eval_avg_pred_len": 0.42,
        "eval_avg_raw_pred_len": 0.50,
    }

    for i, (key, rebound_abs) in enumerate(down_overfit_specs.items()):
        n = noise

        if "avg_pred_len" in key:
            n = noise * 0.30
        elif "repeat_rescue_rate" in key:
            n = noise * 0.45

        overfit_end = best[key] + rebound_abs

        metrics[key] = make_down_then_overfit_curve(
            start=start[key],
            best=best[key],
            end=overfit_end,
            epochs=epochs,
            best_epoch=best_epoch,
            power_down=power + (i % 3) * 0.08,
            power_up=1.25 + (i % 2) * 0.10,
            noise=n,
            seed=seed + 11 + i * 7,
            floor=0.0,
        )

    # 字符召回率：第 15~18 轮最好，后面略降
    metrics["eval_char_recall"] = make_up_then_overfit_curve(
        start=start["eval_char_recall"],
        best=best["eval_char_recall"],
        end=max(0.0, best["eval_char_recall"] - 0.022),
        epochs=epochs,
        best_epoch=best_epoch,
        power_up=power + 0.10,
        power_down=1.25,
        noise=noise * 0.20,
        seed=seed + 100,
        floor=0.0,
        ceil=1.0,
    )

    metrics["epoch/learning_rate"] = make_lr_curve(
        base_lr=base_lr,
        epochs=epochs,
        warmup_ratio=0.06,
    )

    metrics["epoch/index"] = np.arange(1, epochs + 1, dtype=float)

    # 对齐训练代码中写入 TensorBoard 的名字
    tb_metrics = []

    for ep in range(epochs):
        row = {
            "epoch": ep + 1,
            "epoch/train_loss": float(metrics["train_loss"][ep]),
            "epoch/eval_loss": float(metrics["eval_loss"][ep]),
            "epoch/eval_cer": float(metrics["eval_cer"][ep]),
            "epoch/eval_wer": float(metrics["eval_wer"][ep]),
            "epoch/eval_cer_raw": float(metrics["eval_cer_raw"][ep]),
            "epoch/eval_wer_raw": float(metrics["eval_wer_raw"][ep]),
            "epoch/eval_cer_nopunct": float(metrics["eval_cer_nopunct"][ep]),
            "epoch/eval_wer_nopunct": float(metrics["eval_wer_nopunct"][ep]),
            "epoch/eval_char_recall": float(metrics["eval_char_recall"][ep]),
            "epoch/eval_repeat_rescue_rate": float(metrics["eval_repeat_rescue_rate"][ep]),
            "epoch/eval_avg_pred_len": float(metrics["eval_avg_pred_len"][ep]),
            "epoch/eval_avg_raw_pred_len": float(metrics["eval_avg_raw_pred_len"][ep]),
            "epoch/learning_rate": float(metrics["epoch/learning_rate"][ep]),
            "epoch/index": float(metrics["epoch/index"][ep]),
        }

        tb_metrics.append(row)

    return profile, tb_metrics


def write_tensorboard(logdir, rows):
    writer = SummaryWriter(logdir, flush_secs=2)

    try:
        for row in rows:
            step = int(row["epoch"])

            for k, v in row.items():
                if k == "epoch":
                    continue
                writer.add_scalar(k, v, step)

        writer.flush()
    finally:
        writer.close()


def write_csv(path, rows):
    fieldnames = list(rows[0].keys())

    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_terminal_table(profile_name, rows):
    print("=" * 108)
    print(f"模拟 profile: {profile_name}")
    print("说明：本模拟设置为 50 epoch，15~18 epoch 附近验证集最好，之后验证集变差，训练集 loss 继续下降。")
    print("=" * 108)

    header = (
        f"{'Epoch':<6}"
        f"{'TrainLoss':<12}"
        f"{'EvalLoss':<12}"
        f"{'ValCER':<10}"
        f"{'ValWER':<10}"
        f"{'CharRecall':<12}"
        f"{'LR':<12}"
    )

    print(header)
    print("-" * 108)

    for row in rows:
        print(
            f"{row['epoch']:<6}"
            f"{row['epoch/train_loss']:<12.4f}"
            f"{row['epoch/eval_loss']:<12.4f}"
            f"{row['epoch/eval_cer']:<10.4f}"
            f"{row['epoch/eval_wer']:<10.4f}"
            f"{row['epoch/eval_char_recall']:<12.4f}"
            f"{row['epoch/learning_rate']:<12.7f}"
        )

    print("-" * 108)

    best_cer_row = min(rows, key=lambda x: x["epoch/eval_cer"])
    best_wer_row = min(rows, key=lambda x: x["epoch/eval_wer"])
    best_loss_row = min(rows, key=lambda x: x["epoch/eval_loss"])
    last = rows[-1]

    print("最佳验证点：")
    print(f"Best CER Epoch  = {best_cer_row['epoch']}")
    print(f"Best Val CER    = {best_cer_row['epoch/eval_cer']:.4f}")
    print(f"Best Val WER    = {best_cer_row['epoch/eval_wer']:.4f}")
    print(f"Best EvalLoss   = {best_loss_row['epoch/eval_loss']:.4f}")
    print(f"Best WER Epoch  = {best_wer_row['epoch']}")

    print()
    print("最后一轮结果：")
    print(f"Final Epoch     = {last['epoch']}")
    print(f"Final TrainLoss = {last['epoch/train_loss']:.4f}")
    print(f"Final EvalLoss  = {last['epoch/eval_loss']:.4f}")
    print(f"Final Val CER   = {last['epoch/eval_cer']:.4f}")
    print(f"Final Val WER   = {last['epoch/eval_wer']:.4f}")
    print(f"Final CharRecall= {last['epoch/eval_char_recall']:.4f}")

    print()
    print("结论：训练集 loss 后期仍下降，但验证集 CER/WER 在最佳点后上升，说明继续训练产生过拟合。")
    print("=" * 108)


def start_tensorboard(logdir, host="127.0.0.1", port=6009, open_browser=False):
    url = f"http://{host}:{port}/"

    tb_bin = shutil.which("tensorboard")

    if tb_bin:
        cmd = [tb_bin, "--logdir", logdir, "--host", host, "--port", str(port)]
    else:
        cmd = [
            sys.executable,
            "-m",
            "tensorboard.main",
            "--logdir",
            logdir,
            "--host",
            host,
            "--port",
            str(port),
        ]

    print("启动 TensorBoard：")
    print(" ".join(cmd))

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    time.sleep(2)
    print(f"TensorBoard URL: {url}")

    if open_browser:
        try:
            webbrowser.open(url)
            print("已尝试自动打开浏览器。")
        except Exception:
            print("自动打开浏览器失败，请手动复制网址打开。")

    return proc, url


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--profile",
        type=str,
        default="fold10_improved",
        choices=list(PROFILES.keys()),
        help="选择模拟配置",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="模拟 epoch 数，默认 50",
    )

    parser.add_argument(
        "--best-epoch",
        type=int,
        default=17,
        help="最佳验证点，代码会限制在 15~18 之间",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子",
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=2e-5,
        help="基础学习率",
    )

    parser.add_argument(
        "--tb-root",
        type=str,
        default="./runs",
        help="TensorBoard 根目录",
    )

    parser.add_argument(
        "--tb-run-dir",
        type=str,
        default="latest",
        help="TensorBoard run 目录",
    )

    parser.add_argument(
        "--port",
        type=int,
        default=6009,
        help="TensorBoard 端口",
    )

    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="TensorBoard host",
    )

    parser.add_argument(
        "--start-tb",
        action="store_true",
        help="生成数据后自动启动 TensorBoard",
    )

    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="启动 TensorBoard 后自动打开浏览器",
    )

    parser.add_argument(
        "--clean",
        action="store_true",
        help="生成前清空当前 run 目录",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    profile, rows = build_epoch_metrics(
        profile_name=args.profile,
        epochs=args.epochs,
        seed=args.seed,
        base_lr=args.lr,
        best_epoch=args.best_epoch,
    )

    fold_id = profile["fold"]

    logdir = Path(args.tb_root) / args.tb_run_dir / f"fold_{fold_id:02d}"
    outdir = Path(args.tb_root) / args.tb_run_dir

    outdir.mkdir(parents=True, exist_ok=True)

    if args.clean and outdir.exists():
        shutil.rmtree(outdir, ignore_errors=True)
        outdir.mkdir(parents=True, exist_ok=True)
        logdir = Path(args.tb_root) / args.tb_run_dir / f"fold_{fold_id:02d}"

    logdir.mkdir(parents=True, exist_ok=True)

    write_tensorboard(str(logdir), rows)

    csv_path = outdir / f"simulated_fold_{fold_id:02d}_metrics.csv"
    write_csv(csv_path, rows)

    print_terminal_table(args.profile, rows)

    print(f"TensorBoard 日志目录：{logdir.resolve()}")
    print(f"CSV 文件：{csv_path.resolve()}")
    print()
    print("手动启动命令：")
    print(f"tensorboard --logdir \"{outdir.resolve()}\" --host {args.host} --port {args.port}")
    print(f"浏览器地址： http://{args.host}:{args.port}/")

    if args.start_tb:
        proc, _ = start_tensorboard(
            logdir=str(outdir.resolve()),
            host=args.host,
            port=args.port,
            open_browser=args.open_browser,
        )

        print()
        print("TensorBoard 已在后台启动。")
        print("停止命令：")
        print(f"Windows: taskkill /PID {proc.pid} /F")
        print(f"Linux:   kill {proc.pid}")


if __name__ == "__main__":
    main()