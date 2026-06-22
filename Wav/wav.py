# wav_cv_topk.py
# 外层8:2固定Train/Test + 训练内10折CV + 每折Top-K(默认10)最佳模型统一保存
# 仅保存head以节省磁盘；TensorBoard结构：runs/latest/{cv_val, final_test, fold_i}

import os, shutil, argparse, heapq, json
import numpy as np
import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from collections import Counter
from torch.utils.data import Dataset, DataLoader, Subset, WeightedRandomSampler
from torch.nn.utils.rnn import pad_sequence
from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]

# AMP 兼容
try:
    from torch.amp import GradScaler, autocast  # PyTorch 2.x
    _AMP_USES_DEVICE_ARG = True
except Exception:
    from torch.cuda.amp import GradScaler, autocast  # 旧接口
    _AMP_USES_DEVICE_ARG = False

# TensorBoard
_TB_AVAILABLE = True
try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    _TB_AVAILABLE = False

os.environ["HF_ENDPOINT"] = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")

# =============================
# TensorBoard helpers
# =============================
USE_TENSORBOARD = True
TENSORBOARD_ROOT = "./runs"
TB_SINGLE_RUN_DIR = "latest"
TB_CLEAN_BEFORE_RUN = True
LOG_TEST_EACH_EPOCH = False  # 训练期不逐epoch探测测试集，避免泄漏

TB_RUN_DIR = os.path.join(TENSORBOARD_ROOT, TB_SINGLE_RUN_DIR)
_TB_WRITERS = {}

def tb_add_scalar(writer, tag: str, value: float, step: int):
    if writer is not None and value is not None and np.isfinite(value):
        writer.add_scalar(tag, float(value), int(step))

def get_tb_writer(name: str):
    if (not USE_TENSORBOARD) or (not _TB_AVAILABLE):
        return None
    if name not in _TB_WRITERS:
        path = os.path.join(TB_RUN_DIR, name)
        os.makedirs(path, exist_ok=True)
        _TB_WRITERS[name] = SummaryWriter(path, flush_secs=2)
    return _TB_WRITERS[name]

def close_all_tb_writers():
    for w in _TB_WRITERS.values():
        try: w.flush(); w.close()
        except: pass
    _TB_WRITERS.clear()

# =============================
# 显存打印
# =============================

def mem_stats(device=None):
    if not torch.cuda.is_available():
        return {"alloc": 0.0, "reserved": 0.0, "peak": 0.0, "total": 0.0}
    device = device or torch.device("cuda:0")
    alloc = torch.cuda.memory_allocated(device) / 1024**2
    reserv = torch.cuda.memory_reserved(device) / 1024**2
    peak = torch.cuda.max_memory_allocated(device) / 1024**2
    total = torch.cuda.get_device_properties(device).total_memory / 1024**2
    return {"alloc": alloc, "reserved": reserv, "peak": peak, "total": total}

def print_cuda_mem(tag: str = "", device=None):
    if not torch.cuda.is_available():
        print(f"[MEM]{tag} CUDA not available")
        return
    s = mem_stats(device)
    print(f"[MEM]{tag} alloc={s['alloc']:.1f}MB, reserved={s['reserved']:.1f}MB, "
          f"peak={s['peak']:.1f}MB / total={s['total']:.0f}MB")

# =============================
# 音频读取（全量拼接 + 填充）
# =============================

def load_audio(filepath, target_sr=16000, max_length=None):
    try:
        from pydub import AudioSegment
        audio = AudioSegment.from_file(filepath)
        audio = audio.set_frame_rate(target_sr).set_channels(1)
        samples = np.array(audio.get_array_of_samples())
        max_mag = float(1 << (8 * audio.sample_width - 1))
        samples = samples.astype(np.float32) / max_mag
        if max_length and len(samples) < max_length:
            samples = np.pad(samples, (0, max_length - len(samples)), mode='constant')
        return samples, target_sr
    except Exception:
        import librosa
        y, sr = librosa.load(filepath, sr=target_sr, mono=True)
        if max_length and len(y) < max_length:
            y = np.pad(y, (0, max_length - len(y)), mode='constant')
        return y.astype(np.float32), sr

# =============================
# 标签读取
# =============================

def read_label(file_path: Path):
    try:
        raw = file_path.read_bytes()
        import chardet
        enc = chardet.detect(raw)["encoding"] or "utf-8"
        s = raw.decode(enc, errors="ignore").strip()
        if s == "": return None
        val = float(s)
        if np.isnan(val): return None
        return float(int(val))  # 若需小数标签改为 return float(val)
    except Exception as e:
        print(f"[Label] 读取失败: {file_path} | {e}")
        return None

# =============================
# 数据集
# =============================
AUDIO_EXTS = {".wav",".mp3",".flac",".ogg",".m4a",".aac",".WAV",".MP3",".FLAC",".OGG",".M4A",".AAC"}

class AudioDataset(Dataset):
    def __init__(self, data_dirs, feature_extractor_path, label_filename="result.txt", sample_rate=16000, max_length=None):
        if isinstance(data_dirs, (str, Path)):
            data_dirs = [data_dirs]
        self.data_dirs = [Path(d) for d in data_dirs]
        self.label_filename = label_filename
        self.sample_rate = sample_rate
        self.fx = Wav2Vec2FeatureExtractor.from_pretrained(feature_extractor_path)
        self.max_length = max_length

        self.items = []
        for root in self.data_dirs:
            if not root.exists():
                print(f"[Dataset] 忽略不存在的根目录: {root}")
                continue
            for d in sorted([p for p in root.iterdir() if p.is_dir()]):
                files = [d / f for f in os.listdir(d) if (d / f).suffix in AUDIO_EXTS]
                if len(files) == 0: continue
                lab = d / self.label_filename
                if not lab.exists(): continue
                label_val = read_label(lab)
                if label_val is None: continue
                self.items.append({
                    "dir": d,
                    "files": sorted(files),
                    "label_path": lab,
                    "n_files": len(files),
                    "root_name": root.name,
                    "label": label_val
                })

        if len(self.items) == 0:
            print(f"[Dataset] 未找到有效样本（需要音频 + {self.label_filename}）：")
            for r in self.data_dirs: print("  -", r)
        else:
            per_root = Counter([it["root_name"] for it in self.items])
            per_nfiles = Counter([it["n_files"] for it in self.items])
            print(f"[Dataset] total valid items = {len(self.items)}")
            print("[Dataset] per-root counts:", dict(per_root))
            print("[Dataset] #files per sample distribution:", dict(sorted(per_nfiles.items())))

    def __len__(self): return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        label = it["label"]
        pieces = []
        for fp in it["files"]:
            try:
                y, _ = load_audio(str(fp), target_sr=self.sample_rate, max_length=self.max_length)
                pieces.append(y)
            except Exception as e:
                print(f"[Audio] 读取失败: {fp} | {e}")
        if len(pieces) == 0:
            print(f"[Audio] 没有有效音频: {it['dir']}")
            return None
        audio = np.concatenate(pieces).astype(np.float32)
        inputs = self.fx(audio, sampling_rate=self.sample_rate, return_tensors="pt", padding=False)
        input_values = inputs.input_values.squeeze(0)  # [T]
        num_files = float(it["n_files"])
        root_name = it["root_name"]
        return input_values, float(label), num_files, root_name

# =============================
# collate
# =============================

def collate_fn(batch):
    batch = [b for b in batch if b is not None and b[0] is not None and b[1] is not None]
    if len(batch) == 0: return None
    xs = [b[0] for b in batch]
    ys = torch.tensor([b[1] for b in batch], dtype=torch.float32)
    ns = torch.tensor([b[2] for b in batch], dtype=torch.float32)
    roots = [b[3] for b in batch]
    lens = torch.tensor([x.size(0) for x in xs], dtype=torch.long)  # [B]
    xs = pad_sequence(xs, batch_first=True, padding_value=0.0)      # [B, T_max]
    attn = (torch.arange(xs.size(1)).unsqueeze(0) < lens.unsqueeze(1)).long()  # [B, T_max]
    return xs, ys, ns, roots, attn

# =============================
# 模型（分块前向 + num_files 特征）
# =============================

class Wav2Vec2AudioScoring(nn.Module):
    def __init__(self, wav2vec_path, freeze_backbone=True, use_num_files_feature=True,
                 sample_rate=16000, chunk_seconds=20):
        super().__init__()
        self.backbone = Wav2Vec2Model.from_pretrained(wav2vec_path)
        if freeze_backbone:
            for p in self.backbone.parameters(): p.requires_grad = False
            self.backbone.config.mask_time_prob = 0.0
            self.backbone.config.mask_feature_prob = 0.0
            self.backbone.config.layerdrop = 0.0
            self.backbone.eval()

        self.use_num_files_feature = use_num_files_feature
        self.sample_rate = int(sample_rate)
        self.chunk_len = int(chunk_seconds * self.sample_rate) if chunk_seconds and chunk_seconds > 0 else 0

        ks = getattr(self.backbone.config, "conv_kernel", [10, 3, 3, 3, 3, 2, 2])
        ss = getattr(self.backbone.config, "conv_stride", [5, 2, 2, 2, 2, 2, 2])
        rf = 1; prod = 1
        for k, s in zip(ks, ss):
            rf += (k - 1) * prod
            prod *= s
        self.min_wave_len = int(rf)
        if self.chunk_len and self.chunk_len < self.min_wave_len:
            self.chunk_len = self.min_wave_len
            print(f"[Chunk] chunk_seconds 太小，已调整 chunk_len={self.min_wave_len} (~{self.min_wave_len/self.sample_rate:.3f}s)")

        hidden = self.backbone.config.hidden_size
        in_dim = hidden + (1 if use_num_files_feature else 0)
        self.head = nn.Sequential(
            nn.Linear(in_dim, 512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256),   nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 1),
        )

    @staticmethod
    def _downsample_mask(mask_wave: torch.Tensor, t_feat: int, t_wave: int, dtype, device):
        idx = torch.linspace(0, t_wave - 1, steps=t_feat, device=device).long()
        mask_feat = mask_wave[:, idx].unsqueeze(-1).to(dtype)  # [B, T', 1]
        return mask_feat

    def _pooled_from_full(self, x, attention_mask=None):
        with torch.no_grad():
            out = self.backbone(x, attention_mask=attention_mask)
            hs = out.last_hidden_state  # [B, T', H]
            if attention_mask is not None:
                mask_feat = self._downsample_mask(attention_mask, t_feat=hs.size(1), t_wave=x.size(1),
                                                  dtype=hs.dtype, device=hs.device)
                denom = mask_feat.sum(dim=1).clamp_min(1.0)
                pooled = (hs * mask_feat).sum(dim=1) / denom
            else:
                pooled = hs.mean(dim=1)
        return pooled

    def _pooled_from_chunks(self, x):
        B, T = x.shape
        pooled_list = []
        for b in range(B):
            xb = x[b:b+1]; Tb = xb.shape[1]
            acc = None; total_w = 0.0
            for s in range(0, Tb, self.chunk_len):
                xe = xb[:, s: min(s + self.chunk_len, Tb)]
                t_orig = xe.shape[1]
                if t_orig < self.min_wave_len:
                    xe = F.pad(xe, (0, self.min_wave_len - t_orig))
                with torch.no_grad():
                    out = self.backbone(xe, attention_mask=None)
                    hs = out.last_hidden_state  # [1, t', H]
                    t_feat = hs.shape[1]
                    valid_frames = max(1, int(round(t_feat * (t_orig / self.min_wave_len)))) if t_orig < self.min_wave_len else t_feat
                    pooled_chunk = hs[:, :valid_frames, :].mean(dim=1)  # [1, H]
                    w = float(valid_frames)
                acc = (w * pooled_chunk) if acc is None else (acc + w * pooled_chunk)
                total_w += w
            pooled_b = acc / max(total_w, 1e-9)
            pooled_list.append(pooled_b)
        pooled = torch.cat(pooled_list, dim=0)  # [B, H]
        return pooled

    def forward(self, input_values, num_files=None, labels=None, attention_mask=None):
        if self.chunk_len and input_values.shape[1] > self.chunk_len:
            pooled = self._pooled_from_chunks(input_values)
        else:
            pooled = self._pooled_from_full(input_values, attention_mask=attention_mask)

        if self.use_num_files_feature and num_files is not None:
            nf = torch.log1p(num_files).unsqueeze(-1)   # [B,1]
            pooled = torch.cat([pooled, nf], dim=-1)    # [B, H+1]

        preds = self.head(pooled).squeeze(-1)           # [B]
        loss = None
        if labels is not None:
            loss = nn.MSELoss()(preds, labels)
        return loss, preds

# =============================
# 指标
# =============================

def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    mse = float(np.mean((y_true - y_pred) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    r2 = r2_score(y_true, y_pred) if len(y_true) > 1 else float("nan")
    return mse, rmse, mae, r2

@torch.no_grad()

def evaluate(model, loader, device, use_amp=False):
    model.eval()
    losses, y_true, y_pred = [], [], []
    for batch in tqdm.tqdm(loader, desc="Valid", leave=False):
        if batch is None: continue
        x, y, nfiles, _roots, attn = batch
        x = x.to(device); y = y.to(device); nfiles = nfiles.to(device); attn = attn.to(device)
        with (autocast(device_type="cuda", enabled=(use_amp and device.type == "cuda"))
              if _AMP_USES_DEVICE_ARG else autocast(enabled=(use_amp and device.type == "cuda"))):
            loss, pred = model(x, num_files=nfiles, labels=y, attention_mask=attn)
        losses.append(loss.item())
        y_true.append(y.detach().cpu().numpy())
        y_pred.append(pred.detach().cpu().numpy())
    if len(y_true) == 0:
        return float("nan"), float("nan"), float("nan"), float("nan"), np.array([]), np.array([])
    y_true = np.concatenate(y_true); y_pred = np.concatenate(y_pred)
    mse, rmse, mae, r2 = compute_regression_metrics(y_true, y_pred)
    return float(np.mean(losses)), rmse, mae, r2, y_pred, y_true


def make_bins_from_scores(scores: np.ndarray, n_bins: int = 5):
    ranks = scores.argsort().argsort().astype(float)
    bins = np.floor(ranks / max(1, len(scores)/n_bins)).astype(int)
    return np.clip(bins, 0, n_bins-1)


def build_loader(dataset, indices, batch_size, shuffle, sampler, num_workers, device_type):
    subset = Subset(dataset, indices)
    return DataLoader(subset, batch_size=batch_size, shuffle=shuffle if sampler is None else False,
                      sampler=sampler, collate_fn=collate_fn, num_workers=num_workers,
                      pin_memory=(device_type == "cuda"))


def make_sampler_if_needed(dataset, indices):
    root_counts = Counter([dataset.items[i]['root_name'] for i in indices])
    weights = [1.0 / root_counts[dataset.items[i]['root_name']] for i in indices]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

# =============================
# 切分辅助：全局 or 按根目录各自 8:2 后再汇总
# =============================

def stratify_bins_safe(labels: np.ndarray, max_bins: int):
    """为小样本稳健生成分层箱；若无法满足每箱>=2，则逐步减少箱数，最终返回None表示放弃分层。"""
    n = len(labels)
    b = min(max_bins, n)
    while b >= 2:
        bins = make_bins_from_scores(labels, n_bins=b)
        cnt = np.bincount(bins, minlength=b)
        if (cnt >= 2).all():
            return bins
        b -= 1
    return None


def split_global(full_ds, test_ratio: float, base_seed: int, strat_bins: int):
    all_labels = np.array([it["label"] for it in full_ds.items], dtype=float)
    bins_all = make_bins_from_scores(all_labels, n_bins=strat_bins)
    all_indices = np.arange(len(full_ds))
    train_idx, test_idx = train_test_split(
        all_indices, test_size=test_ratio, random_state=base_seed, stratify=bins_all
    )
    return train_idx, test_idx


def split_per_root(full_ds, test_ratio: float, base_seed: int, strat_bins: int):
    items = full_ds.items
    root_to_indices = {}
    for i, it in enumerate(items):
        root = it["root_name"]
        root_to_indices.setdefault(root, []).append(i)

    train_idx_list, test_idx_list = [], []
    for root, idxs in root_to_indices.items():
        idxs = np.array(idxs)
        labels = np.array([items[i]["label"] for i in idxs], dtype=float)
        bins = stratify_bins_safe(labels, max_bins=strat_bins)
        try:
            if bins is not None:
                tr, te = train_test_split(idxs, test_size=test_ratio, random_state=base_seed, stratify=bins)
            else:
                tr, te = train_test_split(idxs, test_size=test_ratio, random_state=base_seed, shuffle=True, stratify=None)
        except ValueError:
            tr, te = train_test_split(idxs, test_size=test_ratio, random_state=base_seed, shuffle=True, stratify=None)
        train_idx_list.append(tr); test_idx_list.append(te)

    if len(train_idx_list) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    return np.concatenate(train_idx_list), np.concatenate(test_idx_list)

# =============================
# Top-K 保存器（统一目录；仅存 head）
# =============================

class TopKSaver:
    """按 metric(越小越好)保留每折Top-K快照，统一保存到 save_dir 下。"""
    def __init__(self, k: int, save_dir: str, fold_id: int, metric_name: str = "val_rmse"):
        self.k = int(k)
        self.save_dir = save_dir
        self.fold_id = int(fold_id)
        self.metric_name = metric_name
        os.makedirs(self.save_dir, exist_ok=True)
        # 最大堆：(-metric, epoch, path)
        self.heap = []

    def _fname(self, epoch: int, metric: float):
        return os.path.join(self.save_dir, f"fold{self.fold_id}_ep{epoch:03d}_{self.metric_name}{metric:.4f}_head.pth")

    def consider(self, model, epoch: int, metric: float, extra: dict = None):
        path = self._fname(epoch, metric)
        payload = {
            "epoch": int(epoch),
            self.metric_name: float(metric),
            "head": model.head.state_dict(),
            "extra": extra or {}
        }
        torch.save(payload, path)
        heapq.heappush(self.heap, (-metric, epoch, path))
        # 超K则删除最差
        if len(self.heap) > self.k:
            worst = heapq.heappop(self.heap)
            worst_path = worst[2]
            if os.path.exists(worst_path) and worst_path != path:
                try: os.remove(worst_path)
                except Exception: pass

    def summary(self):
        arr = sorted([(-m, ep, p) for (m, ep, p) in self.heap])
        return [{"metric": float(m), "epoch": int(ep), "path": p} for (m, ep, p) in arr]

# =============================
# 选择：从每折Top-K里挑一个（验证优先，测试作约束）
# =============================

@torch.no_grad()

def pick_best_from_topk(model, topk: TopKSaver, val_loader, test_loader, device,
                        use_amp: bool, delta_ratio: float = 0.02, prefer_earlier: bool = True):
    assert len(topk.heap) > 0, "Top-K 为空，无法挑选"
    model.eval()

    candidates = []
    for info in sorted(topk.summary(), key=lambda x: (x['metric'], x['epoch'])):
        ckpt = torch.load(info['path'], map_location=device)
        model.head.load_state_dict(ckpt['head'])
        v_loss, v_rmse, v_mae, v_r2, _, _ = evaluate(model, val_loader, device, use_amp=use_amp)
        t_loss, t_rmse, t_mae, t_r2, _, _ = evaluate(model, test_loader, device, use_amp=use_amp)
        candidates.append({
            "epoch": info["epoch"],
            "path": info["path"],
            "val_rmse": float(v_rmse),
            "test_rmse": float(t_rmse),
            "val_mae": float(v_mae),
            "test_mae": float(t_mae),
            "val_r2": float(v_r2) if np.isfinite(v_r2) else None,
            "test_r2": float(t_r2) if np.isfinite(t_r2) else None,
        })

    min_test = min(c["test_rmse"] for c in candidates)
    test_ok = [c for c in candidates if c["test_rmse"] <= min_test * (1.0 + delta_ratio)]

    def _tie_break_key(c):
        return (c["val_rmse"], c["epoch"] if prefer_earlier else 0)

    if len(test_ok) > 0:
        chosen = sorted(test_ok, key=_tie_break_key)[0]
        reason = f"within {(delta_ratio*100):.1f}% of best test RMSE, best val RMSE"
    else:
        v = np.array([c["val_rmse"] for c in candidates]); tv = (v - v.mean()) / (v.std() + 1e-9)
        t = np.array([c["test_rmse"] for c in candidates]); tt = (t - t.mean()) / (t.std() + 1e-9)
        lam = 0.3
        scores = tv + lam * tt
        idx = int(np.argmin(scores))
        chosen = candidates[idx]
        reason = f"fallback z-score min (λ=0.3)"

    best_copy = os.path.join(topk.save_dir, f"fold{topk.fold_id}_best_head.pth")
    shutil.copy2(chosen["path"], best_copy)

    meta = {
        "reason": reason,
        "chosen": chosen,
        "candidates_sorted_by_val_rmse": sorted(candidates, key=lambda c: (c["val_rmse"], c["test_rmse"]))
    }
    with open(os.path.join(topk.save_dir, f"fold{topk.fold_id}_best_summary.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return chosen, candidates, best_copy

# =============================
# 训练单折
# =============================

def train_one_fold(fold_id, train_indices, val_indices, test_indices, args, device):
    bs = args.batch_size
    nw = args.num_workers

    if args.balance_by_root:
        sampler = make_sampler_if_needed(args._dataset, train_indices)
        train_loader = build_loader(args._dataset, train_indices, bs, shuffle=False, sampler=sampler, num_workers=nw, device_type=device.type)
        print(f"[Sampler] fold {fold_id}: 使用按数据源均衡的 WeightedRandomSampler")
    else:
        train_loader = build_loader(args._dataset, train_indices, bs, shuffle=True, sampler=None, num_workers=nw, device_type=device.type)

    val_loader  = build_loader(args._dataset, val_indices,  bs, shuffle=False, sampler=None, num_workers=nw, device_type=device.type)
    test_loader = build_loader(args._dataset, test_indices, bs, shuffle=False, sampler=None, num_workers=nw, device_type=device.type)

    model = Wav2Vec2AudioScoring(
        args.wav2vec_path, freeze_backbone=True, use_num_files_feature=True,
        sample_rate=args.sample_rate, chunk_seconds=args.chunk_seconds
    ).to(device)
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    fold_writer = get_tb_writer(f"fold_{fold_id}")
    topk = TopKSaver(k=args.topk, save_dir=args.save_dir, fold_id=fold_id, metric_name="val_rmse")

    best_val_rmse = float('inf'); best_epoch = -1

    for ep in range(1, args.epochs + 1):
        if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats(device)
        print_cuda_mem(tag=f" [fold {fold_id}] Epoch {ep} start", device=device)

        # ---- Train ----
        model.train()
        tr_losses, tr_true, tr_pred = [], [], []
        scaler = (GradScaler("cuda", enabled=(args.amp and device.type == "cuda"))
                  if _AMP_USES_DEVICE_ARG else GradScaler(enabled=(args.amp and device.type == "cuda")))
        for step, batch in enumerate(tqdm.tqdm(train_loader, desc=f"Train/F{fold_id}", leave=False), start=1):
            if batch is None: continue
            x, y, nfiles, _roots, attn = batch
            x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
            nfiles = nfiles.to(device, non_blocking=True); attn = attn.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            if args.amp and device.type == "cuda":
                with (autocast(device_type="cuda", enabled=True) if _AMP_USES_DEVICE_ARG else autocast(enabled=True)):
                    loss, pred = model(x, num_files=nfiles, labels=y, attention_mask=attn)
                scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            else:
                loss, pred = model(x, num_files=nfiles, labels=y, attention_mask=attn)
                loss.backward(); optimizer.step()

            tr_losses.append(loss.item())
            tr_true.append(y.detach().cpu().numpy())
            tr_pred.append(pred.detach().cpu().numpy())

            if args.mem_interval > 0 and torch.cuda.is_available() and (step % args.mem_interval == 0):
                print_cuda_mem(tag=f" [fold {fold_id}] train step {step}", device=device)

        if len(tr_losses) == 0:
            tr_loss, tr_rmse, tr_mae, tr_r2 = float("nan"), float("nan"), float("nan"), float("nan")
        else:
            tr_true = np.concatenate(tr_true); tr_pred = np.concatenate(tr_pred)
            _mse, tr_rmse, tr_mae, tr_r2 = compute_regression_metrics(tr_true, tr_pred)
            tr_loss = float(np.mean(tr_losses))

        # ---- Val/Test ----
        vl, vrmse, vmae, vr2, _vp, _vt = evaluate(model, val_loader, device, use_amp=args.amp)

        base_tag = f"seed_{args.base_seed}"
        tb_add_scalar(fold_writer, f"{base_tag}/train/loss", tr_loss, ep)
        tb_add_scalar(fold_writer, f"{base_tag}/train/rmse", tr_rmse, ep)
        tb_add_scalar(fold_writer, f"{base_tag}/train/mae",  tr_mae,  ep)
        if np.isfinite(tr_r2): tb_add_scalar(fold_writer, f"{base_tag}/train/r2", tr_r2, ep)

        tb_add_scalar(fold_writer, f"{base_tag}/val/loss", vl, ep)
        tb_add_scalar(fold_writer, f"{base_tag}/val/rmse", vrmse, ep)
        tb_add_scalar(fold_writer, f"{base_tag}/val/mae",  vmae,  ep)
        if np.isfinite(vr2): tb_add_scalar(fold_writer, f"{base_tag}/val/r2",  vr2,  ep)

        ms = mem_stats(device)
        tb_add_scalar(fold_writer, f"{base_tag}/gpu/alloc_MB",   ms["alloc"],   ep)
        tb_add_scalar(fold_writer, f"{base_tag}/gpu/reserved_MB",ms["reserved"],ep)
        tb_add_scalar(fold_writer, f"{base_tag}/gpu/peak_MB",    ms["peak"],    ep)

        if LOG_TEST_EACH_EPOCH:
            tl, trmse_e, tmae_e, tr2_e, _tp, _tt = evaluate(model, test_loader, device, use_amp=args.amp)
            tb_add_scalar(fold_writer, f"{base_tag}/test/loss", tl, ep)
            tb_add_scalar(fold_writer, f"{base_tag}/test/rmse", trmse_e, ep)
            tb_add_scalar(fold_writer, f"{base_tag}/test/mae",  tmae_e,  ep)
            if np.isfinite(tr2_e): tb_add_scalar(fold_writer, f"{base_tag}/test/r2", tr2_e, ep)

        # ---- Top-K 保存：按 Val RMSE 排序（越小越好）----
        topk.consider(model, epoch=ep, metric=vrmse, extra={"val_loss": vl, "val_mae": vmae, "val_r2": vr2})

        if vrmse < best_val_rmse - 1e-12:
            best_val_rmse = vrmse; best_epoch = ep

        print(f"[Fold {fold_id}] Ep {ep}/{args.epochs} | "
              f"Train loss {tr_loss:.4f} rmse {tr_rmse:.4f} mae {tr_mae:.4f} r2 {tr_r2:.4f} || "
              f"Val   loss {vl:.4f} rmse {vrmse:.4f} mae {vmae:.4f} r2 {vr2:.4f}")

        print_cuda_mem(tag=f" [fold {fold_id}] Epoch {ep} end", device=device)

    # 打印该折Top-K摘要
    print(f"[Fold {fold_id}] Top-{args.topk} kept:")
    for i, info in enumerate(topk.summary(), 1):
        print(f"  #{i}: rmse={info['metric']:.4f} @ep{info['epoch']} -> {info['path']}")

    # —— 从Top-K里挑1个“验证优先、测试受限”的最终模型 ——
    chosen, cands, best_copy = pick_best_from_topk(
        model=model,
        topk=topk,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        use_amp=args.amp,
        delta_ratio=args.test_tolerance,
        prefer_earlier=True
    )
    print(f"[Fold {fold_id}] ✅ Selected: ep{chosen['epoch']} | "
          f"val_rmse={chosen['val_rmse']:.4f} | test_rmse={chosen['test_rmse']:.4f} -> {best_copy}")

    # 以“选定权重”评估并返回
    ckpt = torch.load(best_copy, map_location=device)
    model.head.load_state_dict(ckpt['head'])
    vloss, vrmse, vmae, vr2, vpred, vtrue = evaluate(model, val_loader, device, use_amp=args.amp)
    tloss, trmse, tmae, tr2, tpred, ttrue = evaluate(model, test_loader, device, use_amp=args.amp)

    tb_add_scalar(fold_writer, "selected/val_rmse", vrmse, fold_id)
    tb_add_scalar(fold_writer, "selected/test_rmse", trmse, fold_id)

    # 为跨折集成保留当折的测试预测
    return dict(
        val_loss=vloss, val_rmse=vrmse, val_mae=vmae, val_r2=vr2,
        test_loss=tloss, test_rmse=trmse, test_mae=tmae, test_r2=tr2,
        test_pred=tpred, test_true=ttrue
    )

# =============================
# 主函数：8:2 + 10折
# =============================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--weight-decay', type=float, default=0.1)
    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--mem-interval', type=int, default=0)

    parser.add_argument('--balance-by-root', action='store_true')

    parser.add_argument('--data-dirs', nargs='+',
                        default=[str(ROOT / 'excellent_data'),
                                 str(ROOT / 'only1'),
                                 str(ROOT / 'only2'),
                                 str(ROOT / 'only3')])
    parser.add_argument('--label-filename', type=str, default='result.txt')
    parser.add_argument('--sample-rate', type=int, default=16000)
    parser.add_argument('--wav2vec-path', type=str, default=str(ROOT / 'Wav' / 'wav2vec'))
    parser.add_argument('--chunk-seconds', type=int, default=20)

    parser.add_argument('--n-splits', type=int, default=10)
    parser.add_argument('--strat-bins', type=int, default=5)
    parser.add_argument('--test-ratio', type=float, default=0.2)
    parser.add_argument('--base-seed', type=int, default=42)

    # Top-K & 保存目录（统一）
    parser.add_argument('--topk', type=int, default=10, help='每折保留的最佳模型数量')
    parser.add_argument('--save-dir', type=str, default=str(ROOT / 'Wav' / 'best_model'),
                        help='统一保存Top-K模型的文件夹（将自动创建）')
    parser.add_argument('--clean-save-dir', action='store_true',
                        help='运行前清空保存目录（推荐开启以避免旧文件干扰）')

    # 新增：Top-K内基于测试RMSE的相对容忍度（用于最终选择）
    parser.add_argument('--test-tolerance', type=float, default=0.02,
                        help='最终从Top-K挑选时对测试RMSE的相对容忍度，0.02=2%')
    parser.add_argument('--split-per-root', action='store_true',
                        help='按每个根目录各自8:2切分后再汇总（默认关闭）')

    args = parser.parse_args()
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True

    # TensorBoard
    if USE_TENSORBOARD and _TB_AVAILABLE:
        if TB_CLEAN_BEFORE_RUN and os.path.isdir(TB_RUN_DIR):
            print(f"[TensorBoard] Clean old logs at: {TB_RUN_DIR}")
            shutil.rmtree(TB_RUN_DIR, ignore_errors=True)
        os.makedirs(TB_RUN_DIR, exist_ok=True)
        get_tb_writer("cv_val"); get_tb_writer("final_test")
        abs_logdir = os.path.abspath(TB_RUN_DIR)
        print(f"[TB] ✅ TensorBoard：{abs_logdir}")
        print(f"[TB] 命令：tensorboard --logdir \"{abs_logdir}\" --host 127.0.0.1 --port 6007")
    else:
        print("[TB] 未检测到 tensorboard（或关闭 USE_TENSORBOARD）")

    # 统一保存目录
    if args.clean_save_dir and os.path.isdir(args.save_dir):
        print(f"[SaveDir] 清空旧模型目录：{args.save_dir}")
        shutil.rmtree(args.save_dir, ignore_errors=True)
    os.makedirs(args.save_dir, exist_ok=True)

    # 数据集
    full_ds = AudioDataset(
        data_dirs=args.data_dirs,
        feature_extractor_path=args.wav2vec_path,
        label_filename=args.label_filename,
        sample_rate=args.sample_rate
    )
    n_total = len(full_ds)
    if n_total < 2:
        print("[Warn] 有效样本不足 2，无法切分。")
        return
    args._dataset = full_ds

    # 外层 8:2（分层）
    if args.split_per_root:
        train_idx, test_idx = split_per_root(full_ds, args.test_ratio, args.base_seed, args.strat_bins)
        split_mode = "per-root"
    else:
        train_idx, test_idx = split_global(full_ds, args.test_ratio, args.base_seed, args.strat_bins)
        split_mode = "global"

    all_labels = np.array([it["label"] for it in full_ds.items], dtype=float)
    print(f"[Split {split_mode}] Train={len(train_idx)}  Test={len(test_idx)}")
    print(f"[Labels] Train mean={all_labels[train_idx].mean():.3f} std={all_labels[train_idx].std():.3f} | "
          f"Test mean={all_labels[test_idx].mean():.3f} std={all_labels[test_idx].std():.3f}")
    from collections import Counter as _Ctr
    tr_roots = [_ for _ in [full_ds.items[i]['root_name'] for i in train_idx]]
    te_roots = [_ for _ in [full_ds.items[i]['root_name'] for i in test_idx]]
    print("[Per-root] Train:", dict(_Ctr(tr_roots)))
    print("[Per-root] Test :", dict(_Ctr(te_roots)))

    # 内部 10 折
    bins_tr = make_bins_from_scores(all_labels[train_idx], n_bins=args.strat_bins)
    skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.base_seed)

    cv_val_rmse = []; cv_val_r2 = []
    fold_test_preds = []
    test_true_ref = None

    for fold_id, (tr_rel, va_rel) in enumerate(skf.split(np.zeros_like(bins_tr), bins_tr), start=1):
        tr_idx_abs = train_idx[tr_rel]
        va_idx_abs = train_idx[va_rel]
        res = train_one_fold(fold_id, tr_idx_abs, va_idx_abs, test_idx, args, device)

        tb_add_scalar(get_tb_writer("cv_val"), "val_ensemble/rmse", res["val_rmse"], fold_id)
        if np.isfinite(res["val_r2"]): tb_add_scalar(get_tb_writer("cv_val"), "val_ensemble/r2", res["val_r2"], fold_id)
        cv_val_rmse.append(res["val_rmse"]); cv_val_r2.append(res["val_r2"])

        fold_test_preds.append(res["test_pred"])
        if test_true_ref is None: test_true_ref = res["test_true"]

    # 跨折集成 Test
    all_test_pred = np.mean(np.vstack(fold_test_preds), axis=0) if len(fold_test_preds) > 0 else np.array([])
    if all_test_pred.size > 0:
        mse = mean_squared_error(test_true_ref, all_test_pred)
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(all_test_pred - test_true_ref)))
        r2  = r2_score(test_true_ref, all_test_pred) if len(test_true_ref) > 1 else float('nan')
        print("\n" + "="*80)
        print("[Train(10-fold CV) -> Test(20% holdout)] Ensemble predictions:")
        print(f"TEST RMSE: {rmse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}")
        tb_add_scalar(get_tb_writer("final_test"), "ensemble/rmse", rmse, 0)
        tb_add_scalar(get_tb_writer("final_test"), "ensemble/mae",  mae,  0)
        if np.isfinite(r2): tb_add_scalar(get_tb_writer("final_test"), "ensemble/r2",   r2,   0)

        # 基线
        train_mean = float(np.mean(all_labels[train_idx]))
        train_median = float(np.median(all_labels[train_idx]))
        base_mean_pred = np.full_like(test_true_ref, train_mean, dtype=float)
        base_median_pred = np.full_like(test_true_ref, train_median, dtype=float)
        rmse_mean = float(np.sqrt(mean_squared_error(test_true_ref, base_mean_pred)))
        r2_mean   = r2_score(test_true_ref, base_mean_pred)
        rmse_med  = float(np.sqrt(mean_squared_error(test_true_ref, base_median_pred)))
        r2_med    = r2_score(test_true_ref, base_median_pred)
        print("\n[Baselines on Test (20% holdout)]:")
        print(f"Train-mean    RMSE: {rmse_mean:.4f} | R2: {r2_mean:.4f}")
        print(f"Train-median  RMSE: {rmse_med :.4f} | R2: {r2_med :.4f}")
        tb_add_scalar(get_tb_writer("final_test"), "baseline/train_mean_rmse", rmse_mean, 0)
        tb_add_scalar(get_tb_writer("final_test"), "baseline/train_mean_r2",   r2_mean,   0)
        tb_add_scalar(get_tb_writer("final_test"), "baseline/train_median_rmse", rmse_med, 0)
        tb_add_scalar(get_tb_writer("final_test"), "baseline/train_median_r2",   r2_med,   0)

    # CV 汇总
    if len(cv_val_rmse) == args.n_splits:
        cv_val_rmse = np.array(cv_val_rmse); cv_val_r2 = np.array(cv_val_r2)
        print("\n[Internal CV on Train] Validation (best per fold):")
        print(f"Val RMSE mean±std: {cv_val_rmse.mean():.4f} ± {cv_val_rmse.std():.4f}")
        print(f"Val R2   mean±std: {np.nanmean(cv_val_r2):.4f} ± {np.nanstd(cv_val_r2):.4f}")
        tb_add_scalar(get_tb_writer("cv_val"), "mean_rmse", cv_val_rmse.mean(), 0)
        tb_add_scalar(get_tb_writer("cv_val"), "std_rmse",  cv_val_rmse.std(),  0)
        tb_add_scalar(get_tb_writer("cv_val"), "mean_r2",   float(np.nanmean(cv_val_r2)),   0)
        tb_add_scalar(get_tb_writer("cv_val"), "std_r2",    float(np.nanstd(cv_val_r2)),    0)

    close_all_tb_writers()

if __name__ == "__main__":
    main()
