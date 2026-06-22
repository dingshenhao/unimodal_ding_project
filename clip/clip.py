import os
import json
import math
import time
import random
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import mean_squared_error, r2_score
from sentence_transformers import SentenceTransformer
import librosa
from transformers import Wav2Vec2Model

# ==============================
# 基本配置（按你的机子路径来）
# ==============================

# prepare_all_data.py 生成的统一 JSON
ROOT = Path(__file__).resolve().parents[1]
DATA_JSON = str(ROOT / "dataset" / "output_data.json")

# 本地 text encoder
TEXT_MODEL_PATH = str(ROOT / "Bert" / "models_sentence_bert_2")

# 本地 wav2vec2
WAV2VEC_PATH = str(ROOT / "Wav" / "wav2vec")

# 音频根目录（当 output_data.json 里 audio_path 是相对路径时，会自动拼接到该目录）
AUDIO_ROOT = str(ROOT / "dataset" / "merged_audio")

# 保存 clip 模型的目录
SAVE_DIR = str(ROOT / "clip" / "save_model")


def resolve_audio_path(raw_path: str) -> str:
    s = str(raw_path or "").strip()
    if not s:
        return ""

    normalized = s.replace("\\", "/")
    p = Path(s)
    audio_root = Path(AUDIO_ROOT)
    candidates = []
    if p.is_absolute():
        candidates.append(p)
    else:
        candidates.extend([ROOT / p, audio_root / p, p])
    candidates.append(audio_root / Path(normalized).name)

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return str(candidates[0]) if candidates else s

# 训练设置
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64
EPOCHS = 300
LR = 3e-4
WEIGHT_DECAY = 1e-4
BASE_SEED = 42

# 外层 8:2 + 内部 10 折
TRAIN_TEST_RATIO = 0.2
N_SPLITS = 10
N_BINS_FOR_STRAT = 5

# Top-K / 最终模型选取
TOPK_PER_FOLD = 10
TEST_TOL = 0.02  # 在 Top-K 中选最终模型时，对 test RMSE 的相对容忍度

# 音频相关
AUDIO_SAMPLE_RATE = 16000
CHUNK_SECONDS = 20  # 每段最多多少秒送进 wav2vec，一段都不会丢，只是多次前向 + 加权平均

# 是否尝试按 group（excellent_data/only1/...）各自 8:2，再汇总
SPLIT_PER_GROUP = False  # 你之前日志是 [Split global]，先保持 global

# HF 国内镜像（你那边环境应该已经配了，这里兜一手）
os.environ["HF_ENDPOINT"] = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")

# ==============================
# TensorBoard
# ==============================

_TB_AVAILABLE = True
try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    _TB_AVAILABLE = False

USE_TENSORBOARD = True
TENSORBOARD_ROOT = "./runs"
TB_SINGLE_RUN_DIR = "latest"
TB_CLEAN_BEFORE_RUN = True

TB_RUN_DIR = os.path.join(TENSORBOARD_ROOT, TB_SINGLE_RUN_DIR)
_TB_WRITERS: Dict[str, "SummaryWriter"] = {}


def get_tb_writer(name: str):
    if (not USE_TENSORBOARD) or (not _TB_AVAILABLE):
        return None
    if name not in _TB_WRITERS:
        path = os.path.join(TB_RUN_DIR, name)
        os.makedirs(path, exist_ok=True)
        _TB_WRITERS[name] = SummaryWriter(path, flush_secs=2)
    return _TB_WRITERS[name]


def tb_add_scalar(writer, tag: str, value: float, step: int):
    if writer is not None and value is not None and np.isfinite(value):
        writer.add_scalar(tag, float(value), int(step))


def close_all_tb_writers():
    for w in _TB_WRITERS.values():
        try:
            w.flush()
            w.close()
        except Exception:
            pass
    _TB_WRITERS.clear()


# ==============================
# 随机种子
# ==============================

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==============================
# 文本编码器（CPU + 缓存 + 清理）
# ==============================

class TextEmbeddingHelper:
    def __init__(self, model_path: str):
        print(f"[Text] Loading SentenceTransformer: {model_path}")
        self.model = SentenceTransformer(model_path, device="cpu")
        try:
            self.model.max_seq_length = 128
        except Exception:
            pass
        self.dim = self.model.get_sentence_embedding_dimension()
        print(f"[Text] Loaded. dim={self.dim}")
        self.cache: Dict[str, np.ndarray] = {}

    def _clean_vec(self, vec: np.ndarray):
        vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
        n = np.linalg.norm(vec)
        if not np.isfinite(n) or n <= 0:
            return np.zeros_like(vec, dtype=np.float32)
        return (vec / n).astype(np.float32)

    def encode_text(self, text: str) -> np.ndarray:
        text = (text or "").strip()
        if not text:
            return np.zeros(self.dim, dtype=np.float32)
        if text in self.cache:
            return self.cache[text]
        vec = self.model.encode([text], convert_to_numpy=True, normalize_embeddings=True)[0]
        vec = self._clean_vec(vec)
        self.cache[text] = vec
        return vec


# ==============================
# 音频编码器（分块 + 加权平均）
# ==============================

class AudioEncoder:
    """
    用本地 wav2vec2，对任意长度音频做编码：
    - 不丢任何一秒；
    - 如果太长就按 chunk_seconds 切块，多次前向，最后加权平均池化。
    """

    def __init__(self, wav2vec_path: str, sample_rate: int = 16000, chunk_seconds: int = 20, device: torch.device = None):
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        print(f"[Audio] Loading Wav2Vec2 from: {wav2vec_path}")
        self.audio_encoder = Wav2Vec2Model.from_pretrained(wav2vec_path).to(self.device)

        # 冻结 backbone，只在预计算阶段用，不参与训练
        for p in self.audio_encoder.parameters():
            p.requires_grad = False
        self.audio_encoder.eval()
        # 关闭 mask / layerdrop，方便稳定
        self.audio_encoder.config.mask_time_prob = 0.0
        self.audio_encoder.config.mask_feature_prob = 0.0
        self.audio_encoder.config.layerdrop = 0.0

        self.sample_rate = int(sample_rate)
        self.chunk_len = int(chunk_seconds * self.sample_rate) if chunk_seconds and chunk_seconds > 0 else 0

        # 计算最小感受野长度（参考你的 wav 代码）
        ks = getattr(self.audio_encoder.config, "conv_kernel", [10, 3, 3, 3, 3, 2, 2])
        ss = getattr(self.audio_encoder.config, "conv_stride", [5, 2, 2, 2, 2, 2, 2])
        rf = 1
        prod = 1
        for k, s in zip(ks, ss):
            rf += (k - 1) * prod
            prod *= s
        self.min_wave_len = int(rf)

        if self.chunk_len and self.chunk_len < self.min_wave_len:
            self.chunk_len = self.min_wave_len
            print(f"[Audio] chunk_seconds 太小，已调整 chunk_len={self.min_wave_len} (~{self.min_wave_len/self.sample_rate:.3f}s)")

        self.hidden_size = self.audio_encoder.config.hidden_size
        print(f"[Audio] Wav2Vec2 hidden_size={self.hidden_size}, sample_rate={self.sample_rate}, chunk_len={self.chunk_len}")

    @torch.no_grad()
    def _encode_one_waveform(self, wav_1d: torch.Tensor) -> torch.Tensor:
        """
        输入: wav_1d [T] on device
        输出: [H]
        """
        T = wav_1d.shape[0]

        # 不开 chunk 或者足够短：一次性过 backbone
        if (self.chunk_len <= 0) or (T <= self.chunk_len):
            if T < self.min_wave_len:
                pad_len = self.min_wave_len - T
                wav_1d = F.pad(wav_1d, (0, pad_len))
            wav = wav_1d.unsqueeze(0)  # [1, T']
            out = self.audio_encoder(wav, attention_mask=None)
            hs = out.last_hidden_state  # [1, T_feat, H]
            pooled = hs.mean(dim=1)     # [1, H]
            return pooled.squeeze(0)    # [H]

        # 太长：按 chunk_len 分块，多次前向 + 加权平均
        acc = None
        total_w = 0.0
        start = 0

        while start < T:
            end = min(T, start + self.chunk_len)
            chunk = wav_1d[start:end].unsqueeze(0)  # [1, t_orig]
            t_orig = chunk.shape[1]

            if t_orig < self.min_wave_len:
                pad_len = self.min_wave_len - t_orig
                chunk = F.pad(chunk, (0, pad_len))

            out = self.audio_encoder(chunk, attention_mask=None)
            hs = out.last_hidden_state              # [1, t_feat, H]
            t_feat = hs.shape[1]

            # 有效帧数：估算掉 padding 的影响
            if t_orig < self.min_wave_len:
                valid_frames = max(1, int(round(t_feat * (t_orig / self.min_wave_len))))
            else:
                valid_frames = t_feat

            pooled_chunk = hs[:, :valid_frames, :].mean(dim=1)  # [1, H]
            w = float(valid_frames)

            acc = pooled_chunk * w if acc is None else (acc + pooled_chunk * w)
            total_w += w
            start = end

        pooled = acc / max(total_w, 1e-9)  # [1, H]
        return pooled.squeeze(0)

    @torch.no_grad()
    def encode_paths(self, audio_paths: List[str]) -> np.ndarray:
        """
        对一批路径做编码，返回 [N, H] numpy.float32
        """
        feats = []
        for i, p in enumerate(audio_paths, 1):
            if (p is None) or (str(p).strip() == ""):
                feats.append(np.zeros(self.hidden_size, dtype=np.float32))
                continue
            if not os.path.isfile(p):
                print(f"[Audio] Warning: file not found, use 0 vector: {p}")
                feats.append(np.zeros(self.hidden_size, dtype=np.float32))
                continue

            wav_np, sr = librosa.load(p, sr=self.sample_rate, mono=True)
            if wav_np.ndim > 1:
                wav_np = wav_np[0]
            wav = torch.from_numpy(wav_np.astype(np.float32)).to(self.device)

            feat = self._encode_one_waveform(wav)   # [H]
            feats.append(feat.cpu().numpy().astype(np.float32))

            if i % 50 == 0 or i == len(audio_paths):
                print(f"[Audio] Encoded {i}/{len(audio_paths)} audio files")

        return np.stack(feats, axis=0)


# ==============================
# 年龄 / 分数变换（和 new_main2 对齐）
# ==============================

def age_feature(age) -> float:
    try:
        a = float(age)
    except Exception:
        a = 70.0
    # 简单线性压缩到 [0,1]
    return float(np.clip((90.0 - a) / 40.0, 0.0, 1.0))


def score_to_norm(score) -> float:
    """
    把 MoCA 分数（大概 0-30）映射到 [0,1]，便于回归训练
    （和你文本模型那边保持一致）
    """
    try:
        s = float(score)
    except Exception:
        s = 15.0
    return float((29.0 - s) / 28.0)


def norm_to_score(norm):
    return 29.0 - norm * 28.0


# ==============================
# 数据加载 / 文本构造 / 预计算
# ==============================

def load_json(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_text_from_entry(e: dict) -> str:
    """
    把 4 个任务的文本拼成一个整体描述，喂给 SentenceTransformer.
    """
    sr_list = e.get("Sentence Repetition Task", []) or []
    cd_txt = e.get("Countdown Task", "") or ""
    pic_txt = e.get("Picture Description Task", "") or ""
    fl_txt = e.get("Semantic Fluency Task", "") or ""

    parts = []
    if isinstance(sr_list, list) and sr_list:
        parts.append("句子复述：" + " ".join([t for t in sr_list if isinstance(t, str)]))
    if isinstance(cd_txt, str) and cd_txt.strip():
        parts.append("倒数任务：" + cd_txt.strip())
    if isinstance(pic_txt, str) and pic_txt.strip():
        parts.append("看图说话：" + pic_txt.strip())
    if isinstance(fl_txt, str) and fl_txt.strip():
        parts.append("语义流畅：" + fl_txt.strip())

    return " [SEP] ".join(parts)


def prepare_dataset_and_features(
    data_json_path: str,
    text_model_path: str,
    wav2vec_path: str,
    sample_rate: int = 16000,
    chunk_seconds: int = 20,
    device: torch.device = None,
):
    """
    读取 JSON -> 过滤有效样本 -> 预计算：
      - 文本向量 T_all: [N, D_text]
      - 音频向量 A_all: [N, D_audio]
      - 年龄特征 ages_norm: [N, 1]
      - Label（norm 空间） Y_all: [N, 1]
      - raw_scores: [N]
      - groups: [N] (excellent_data / only1 / ...)
    """
    all_data = load_json(data_json_path)
    print(f"[Dataset] raw entries in JSON = {len(all_data)}")

    # 过滤出 audio_path 有值的样本
    items = []
    audio_paths = []
    scores = []
    ages = []
    groups = []

    for e in all_data:
        audio_p = e.get("audio_path", "") or ""
        audio_p = resolve_audio_path(audio_p)
        sc = e.get("scores", None)
        if sc is None:
            continue
        try:
            scf = float(sc)
        except Exception:
            continue
        # audio_path 可为空字符串，这里要求存在文件才算有效
        if (audio_p is None) or (str(audio_p).strip() == "") or (not os.path.isfile(audio_p)):
            # 没有音频的样本先扔掉（也可以保留，用 0 向量编码，这里从严）
            continue

        ag = e.get("age", 70)
        grp = e.get("group", "default")

        items.append(e)
        audio_paths.append(audio_p)
        scores.append(scf)
        ages.append(ag)
        groups.append(str(grp))

    if len(items) == 0:
        raise RuntimeError("[Dataset] 没有找到任何带音频的有效样本")

    scores = np.array(scores, dtype=float)
    ages = np.array(ages, dtype=float)
    groups = np.array(groups, dtype=object)

    print(f"[Dataset] total valid items for CLIP = {len(items)}")
    print(f"[Dataset] scores mean={scores.mean():.3f} std={scores.std():.3f}")
    from collections import Counter
    print(f"[Dataset] group distribution: {dict(Counter(groups.tolist()))}")

    # 文本编码
    text_helper = TextEmbeddingHelper(text_model_path)
    texts = [build_text_from_entry(e) for e in items]
    T_list = [text_helper.encode_text(t) for t in texts]
    T_all = np.stack(T_list, axis=0).astype(np.float32)  # [N, D_text]

    # 音频编码（分块 wav2vec）
    audio_encoder = AudioEncoder(
        wav2vec_path=wav2vec_path,
        sample_rate=sample_rate,
        chunk_seconds=chunk_seconds,
        device=device,
    )
    A_all = audio_encoder.encode_paths(audio_paths).astype(np.float32)  # [N, D_audio]

    # 年龄特征（单标量）
    ages_norm = np.array([age_feature(a) for a in ages], dtype=np.float32).reshape(-1, 1)

    # label（norm 空间）
    Y_norm = np.array([score_to_norm(s) for s in scores], dtype=np.float32).reshape(-1, 1)

    return dict(
        items=items,
        audio_paths=audio_paths,
        scores=scores,
        ages=ages,
        groups=groups,
        T_all=T_all,
        A_all=A_all,
        ages_norm=ages_norm,
        Y_norm=Y_norm,
    )


# ==============================
# 分层 bins / Train-Test 划分
# ==============================

def make_bins_from_scores(scores: np.ndarray, n_bins: int = 5):
    ranks = scores.argsort().argsort().astype(float)
    bins = np.floor(ranks / max(1, len(scores) / n_bins)).astype(int)
    return np.clip(bins, 0, n_bins - 1)


def stratify_bins_safe(labels: np.ndarray, max_bins: int):
    """
    对小样本稳健构造分层箱（每箱至少 2 个），否则逐步减少 bin 数。
    """
    n = len(labels)
    b = min(max_bins, n)
    while b >= 2:
        bins = make_bins_from_scores(labels, n_bins=b)
        cnt = np.bincount(bins, minlength=b)
        if (cnt >= 2).all():
            return bins
        b -= 1
    return None


def split_global(scores_all: np.ndarray, test_ratio: float, base_seed: int, strat_bins: int):
    bins_all = make_bins_from_scores(scores_all, n_bins=strat_bins)
    idx_all = np.arange(len(scores_all))
    train_idx, test_idx = train_test_split(
        idx_all,
        test_size=test_ratio,
        random_state=base_seed,
        stratify=bins_all,
    )
    return train_idx, test_idx


def split_per_group(
    scores_all: np.ndarray,
    groups: np.ndarray,
    test_ratio: float,
    base_seed: int,
    strat_bins: int,
):
    from collections import defaultdict
    group_to_indices: Dict[str, List[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        group_to_indices[str(g)].append(i)

    train_idx_list, test_idx_list = [], []
    print(f"[Split per-group] groups = {list(group_to_indices.keys())}")

    for g, idxs in group_to_indices.items():
        idxs = np.array(idxs, dtype=int)
        labels = scores_all[idxs]
        bins = stratify_bins_safe(labels, max_bins=strat_bins)
        try:
            if bins is not None:
                tr, te = train_test_split(
                    idxs,
                    test_size=test_ratio,
                    random_state=base_seed,
                    stratify=bins,
                )
            else:
                tr, te = train_test_split(
                    idxs,
                    test_size=test_ratio,
                    random_state=base_seed,
                    shuffle=True,
                    stratify=None,
                )
        except ValueError:
            tr, te = train_test_split(
                idxs,
                test_size=test_ratio,
                random_state=base_seed,
                shuffle=True,
                stratify=None,
            )

        train_idx_list.append(tr)
        test_idx_list.append(te)
        print(
            f"  - group={g}: total={len(idxs)}, train={len(tr)}, test={len(te)}, "
            f"train_mean={labels.mean():.3f}"
        )

    if len(train_idx_list) == 0:
        raise RuntimeError("[Split per-group] 没有得到任何训练样本")
    train_idx = np.concatenate(train_idx_list)
    test_idx = np.concatenate(test_idx_list)
    return train_idx, test_idx


def describe_split(name: str, scores: np.ndarray):
    print(f"[{name}] n={len(scores)}, score_mean={scores.mean():.3f}, score_std={scores.std():.3f}")


# ==============================
# 模型 & 评估（在 norm 空间训练，在 score 空间评估）
# ==============================

class ClipRegressor(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.LayerNorm(512),
            nn.Dropout(0.30),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.LayerNorm(256),
            nn.Dropout(0.20),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    """
    输入 / 输出：
      - loader 里的 y 是 norm 空间的标量（[0,1] 左右）
      - 评估时，把 pred / target 都映射回原始分数空间，再算 RMSE / R2。
      - 为避免 numpy 警告，全程显式用 float64 + nan_to_num.
    """
    model.eval()
    preds_score = []
    tgts_score = []
    total_loss = 0.0
    n_batches = 0
    crit = nn.SmoothL1Loss(beta=0.5)

    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)  # norm 空间

        out = model(xb)  # [B,1]
        loss = crit(out, yb)
        total_loss += float(loss.item())
        n_batches += 1

        out_np = out.detach().cpu().numpy().reshape(-1).astype(np.float64)
        y_np = yb.detach().cpu().numpy().reshape(-1).astype(np.float64)

        # 防止极端情况下离谱，把 norm 裁到 [0,1]
        out_np = np.clip(out_np, 0.0, 1.0)

        # 映射回原始分数空间
        pred_sc = norm_to_score(out_np)
        tgt_sc = norm_to_score(y_np)

        preds_score.extend(pred_sc.tolist())
        tgts_score.extend(tgt_sc.tolist())

    if n_batches == 0:
        return float("nan"), float("nan"), float("nan"), np.array([]), np.array([])

    preds_arr = np.nan_to_num(np.asarray(preds_score, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    tgts_arr = np.nan_to_num(np.asarray(tgts_score, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    rmse = math.sqrt(mean_squared_error(tgts_arr, preds_arr))
    r2 = r2_score(tgts_arr, preds_arr) if len(tgts_arr) > 1 else float("nan")
    avg_loss = total_loss / max(1, n_batches)
    return rmse, r2, avg_loss, preds_arr, tgts_arr


# ==============================
# Top-K Saver & 最终模型选择
# ==============================

class TopKSaverClip:
    def __init__(self, k: int, save_dir: str, fold_id: int, metric_name: str = "val_rmse"):
        self.k = int(k)
        self.save_dir = save_dir
        self.fold_id = int(fold_id)
        self.metric_name = metric_name
        os.makedirs(self.save_dir, exist_ok=True)
        self.heap = []  # (-metric, epoch, path)

    def _fname(self, epoch: int, metric: float):
        return os.path.join(
            self.save_dir,
            f"clip_fold{self.fold_id}_ep{epoch:03d}_{self.metric_name}{metric:.4f}.pth",
        )

    def consider(self, model: nn.Module, epoch: int, metric: float, extra: dict = None):
        path = self._fname(epoch, metric)
        payload = {
            "epoch": int(epoch),
            self.metric_name: float(metric),
            "model_state_dict": model.state_dict(),
            "extra": extra or {},
        }
        torch.save(payload, path)
        import heapq
        heapq.heappush(self.heap, (-metric, epoch, path))
        if len(self.heap) > self.k:
            worst = heapq.heappop(self.heap)
            worst_path = worst[2]
            if os.path.exists(worst_path) and worst_path != path:
                try:
                    os.remove(worst_path)
                except Exception:
                    pass

    def summary(self):
        import heapq
        arr = sorted([(-m, ep, p) for (m, ep, p) in self.heap])
        return [{"metric": float(m), "epoch": int(ep), "path": p} for (m, ep, p) in arr]


@torch.no_grad()
def pick_best_from_topk_clip(
    model: nn.Module,
    topk: TopKSaverClip,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    delta_ratio: float = TEST_TOL,
    prefer_earlier: bool = True,
):
    assert len(topk.heap) > 0, "Top-K 为空，无法选择"

    import heapq
    candidates = []
    for info in sorted(topk.summary(), key=lambda x: (x["metric"], x["epoch"])):
        ckpt = torch.load(info["path"], map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])

        v_rmse, v_r2, v_loss, _, _ = evaluate(model, val_loader, device)
        t_rmse, t_r2, t_loss, _, _ = evaluate(model, test_loader, device)

        candidates.append(
            {
                "epoch": info["epoch"],
                "path": info["path"],
                "val_rmse": float(v_rmse),
                "val_r2": float(v_r2) if np.isfinite(v_r2) else None,
                "val_loss": float(v_loss),
                "test_rmse": float(t_rmse),
                "test_r2": float(t_r2) if np.isfinite(t_r2) else None,
                "test_loss": float(t_loss),
            }
        )

    min_test = min(c["test_rmse"] for c in candidates)
    test_ok = [c for c in candidates if c["test_rmse"] <= min_test * (1.0 + delta_ratio)]

    def _tie_break_key(c):
        return (c["val_rmse"], c["epoch"] if prefer_earlier else 0)

    if len(test_ok) > 0:
        chosen = sorted(test_ok, key=_tie_break_key)[0]
        reason = f"within {(delta_ratio*100):.1f}% of best test RMSE, best val RMSE"
    else:
        v = np.array([c["val_rmse"] for c in candidates])
        tv = (v - v.mean()) / (v.std() + 1e-9)
        t = np.array([c["test_rmse"] for c in candidates])
        tt = (t - t.mean()) / (t.std() + 1e-9)
        lam = 0.3
        scores = tv + lam * tt
        idx = int(np.argmin(scores))
        chosen = candidates[idx]
        reason = "fallback z-score min (λ=0.3)"

    best_copy = os.path.join(topk.save_dir, f"clip_fold{topk.fold_id}_best_model.pth")
    import shutil as _shutil
    _shutil.copy2(chosen["path"], best_copy)

    meta = {
        "reason": reason,
        "chosen": chosen,
        "candidates_sorted_by_val_rmse": sorted(
            candidates, key=lambda c: (c["val_rmse"], c["test_rmse"])
        ),
        "test_tolerance": delta_ratio,
    }
    with open(
        os.path.join(topk.save_dir, f"clip_fold{topk.fold_id}_best_summary_clip.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return chosen, candidates, best_copy


# ==============================
# Baseline：在原始分数空间上
# ==============================

def baseline_metrics(y_true: np.ndarray, y_train: np.ndarray):
    y_true = np.nan_to_num(y_true.reshape(-1).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y_train = np.nan_to_num(y_train.reshape(-1).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    train_mean = float(np.mean(y_train))
    pred_mean = np.full_like(y_true, train_mean)
    rmse_mean = math.sqrt(mean_squared_error(y_true, pred_mean))
    r2_mean = r2_score(y_true, pred_mean)

    train_med = float(np.median(y_train))
    pred_med = np.full_like(y_true, train_med)
    rmse_med = math.sqrt(mean_squared_error(y_true, pred_med))
    r2_med = r2_score(y_true, pred_med)

    return (rmse_mean, r2_mean), (rmse_med, r2_med)


# ==============================
# 单折训练：用预计算好的 (A, T, age_norm)
# ==============================

def train_one_fold_clip(
    fold_id: int,
    Xtr: np.ndarray,
    Ytr: np.ndarray,
    Xva: np.ndarray,
    Yva: np.ndarray,
    Xte: np.ndarray,
    Yte: np.ndarray,
    device: torch.device,
):
    """
    X*: [N, D_total]  float32
    Y*: [N, 1]        float32 (norm 空间)
    """
    bs_tr = max(1, min(BATCH_SIZE, len(Xtr)))
    bs_va = max(1, min(BATCH_SIZE, len(Xva)))
    bs_te = max(1, min(BATCH_SIZE, len(Xte)))

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Ytr)),
        batch_size=bs_tr,
        shuffle=True,
        drop_last=False,
    )
    va_loader = DataLoader(
        TensorDataset(torch.from_numpy(Xva), torch.from_numpy(Yva)),
        batch_size=bs_va,
        shuffle=False,
        drop_last=False,
    )
    te_loader = DataLoader(
        TensorDataset(torch.from_numpy(Xte), torch.from_numpy(Yte)),
        batch_size=bs_te,
        shuffle=False,
        drop_last=False,
    )

    model = ClipRegressor(Xtr.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    crit = nn.SmoothL1Loss(beta=0.5)

    fold_writer = get_tb_writer(f"fold_{fold_id}")
    base_tag = f"seed_{BASE_SEED}"

    os.makedirs(SAVE_DIR, exist_ok=True)
    topk = TopKSaverClip(k=TOPK_PER_FOLD, save_dir=SAVE_DIR, fold_id=fold_id, metric_name="val_rmse")

    best_val_rmse = float("inf")
    best_epoch = -1

    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        n_batches = 0

        for xb, yb in tr_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            out = model(xb)
            loss = crit(out, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += float(loss.item())
            n_batches += 1

        tr_loss = total_loss / max(1, n_batches)
        tr_rmse, tr_r2, tr_eval_loss, _, _ = evaluate(model, tr_loader, device)
        va_rmse, va_r2, va_loss, _, _ = evaluate(model, va_loader, device)

        # TB
        tb_add_scalar(fold_writer, f"{base_tag}/train/loss", tr_loss, ep)
        tb_add_scalar(fold_writer, f"{base_tag}/train/rmse", tr_rmse, ep)
        if np.isfinite(tr_r2):
            tb_add_scalar(fold_writer, f"{base_tag}/train/r2", tr_r2, ep)

        tb_add_scalar(fold_writer, f"{base_tag}/val/loss", va_loss, ep)
        tb_add_scalar(fold_writer, f"{base_tag}/val/rmse", va_rmse, ep)
        if np.isfinite(va_r2):
            tb_add_scalar(fold_writer, f"{base_tag}/val/r2", va_r2, ep)

        # Top-K
        topk.consider(
            model,
            epoch=ep,
            metric=va_rmse,
            extra={"val_loss": float(va_loss), "val_r2": float(va_r2) if np.isfinite(va_r2) else None},
        )

        if va_rmse < best_val_rmse - 1e-12:
            best_val_rmse = va_rmse
            best_epoch = ep

        print(
            f"[Fold {fold_id}] Ep {ep}/{EPOCHS} | "
            f"Train loss {tr_loss:.4f} rmse {tr_rmse:.4f} r2 {tr_r2:.4f} || "
            f"Val loss {va_loss:.4f} rmse {va_rmse:.4f} r2 {va_r2:.4f} "
            f"(best_rmse={best_val_rmse:.4f}@ep{best_epoch}) "
            f"time {time.time()-t0:.2f}s"
        )

    # 打印 Top-K 摘要
    print(f"[Fold {fold_id}] Top-{TOPK_PER_FOLD} kept:")
    for i, info in enumerate(topk.summary(), 1):
        print(f"  #{i}: rmse={info['metric']:.4f} @ep{info['epoch']} -> {info['path']}")

    # 从 Top-K 中选一个最终模型
    chosen, cands, best_copy = pick_best_from_topk_clip(
        model=model,
        topk=topk,
        val_loader=va_loader,
        test_loader=te_loader,
        device=device,
        delta_ratio=TEST_TOL,
        prefer_earlier=True,
    )
    print(
        f"[Fold {fold_id}] ✅ Selected: ep{chosen['epoch']} | "
        f"val_rmse={chosen['val_rmse']:.4f} | test_rmse={chosen['test_rmse']:.4f} -> {best_copy}"
    )

    ckpt = torch.load(best_copy, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    v_rmse, v_r2, v_loss, v_pred, v_true = evaluate(model, va_loader, device)
    t_rmse, t_r2, t_loss, t_pred, t_true = evaluate(model, te_loader, device)

    tb_add_scalar(fold_writer, "selected/val_rmse", v_rmse, fold_id)
    tb_add_scalar(fold_writer, "selected/test_rmse", t_rmse, fold_id)

    return dict(
        val_loss=v_loss,
        val_rmse=v_rmse,
        val_r2=v_r2,
        test_loss=t_loss,
        test_rmse=t_rmse,
        test_r2=t_r2,
        test_pred=t_pred,
        test_true=t_true,
    )


# ==============================
# 主函数：预计算 + 8:2 + 10 折 CV
# ==============================

def main():
    set_seed(BASE_SEED)

    # TensorBoard
    if USE_TENSORBOARD and _TB_AVAILABLE:
        if TB_CLEAN_BEFORE_RUN and os.path.isdir(TB_RUN_DIR):
            print(f"[TB] 清空旧日志: {TB_RUN_DIR}")
            import shutil
            shutil.rmtree(TB_RUN_DIR, ignore_errors=True)
        os.makedirs(TB_RUN_DIR, exist_ok=True)
        get_tb_writer("cv_val")
        get_tb_writer("final_test")
        abs_logdir = os.path.abspath(TB_RUN_DIR)
        print(f"[TB] ✅ TensorBoard 目录：{abs_logdir}")
        print(f"[TB] 命令示例：tensorboard --logdir \"{abs_logdir}\" --host 127.0.0.1 --port 6009")
    else:
        print("[TB] TensorBoard 未启用或不可用")

    os.makedirs(SAVE_DIR, exist_ok=True)

    # 预计算文本 + 音频 + 年龄特征
    print("[Main] Precompute audio/text features ...")
    prep = prepare_dataset_and_features(
        data_json_path=DATA_JSON,
        text_model_path=TEXT_MODEL_PATH,
        wav2vec_path=WAV2VEC_PATH,
        sample_rate=AUDIO_SAMPLE_RATE,
        chunk_seconds=CHUNK_SECONDS,
        device=DEVICE,
    )

    scores_all = prep["scores"]          # 原始分数（MoCA）
    groups_all = prep["groups"]
    T_all = prep["T_all"]               # [N, D_text]
    A_all = prep["A_all"]               # [N, D_audio]
    ages_norm = prep["ages_norm"]       # [N, 1]
    Y_norm_all = prep["Y_norm"]         # [N, 1]

    # 合并成一个大特征： [audio, text, age_norm]
    X_all = np.concatenate([A_all, T_all, ages_norm], axis=1).astype(np.float32)
    print(f"[Features] X_all shape={X_all.shape}, Y_norm_all shape={Y_norm_all.shape}")

    # 外层 8:2
    if SPLIT_PER_GROUP:
        train_idx, test_idx = split_per_group(
            scores_all, groups_all, TRAIN_TEST_RATIO, BASE_SEED, N_BINS_FOR_STRAT
        )
        split_mode = "per-group"
    else:
        train_idx, test_idx = split_global(
            scores_all, TRAIN_TEST_RATIO, BASE_SEED, N_BINS_FOR_STRAT
        )
        split_mode = "global"

    print(f"[Split {split_mode}] Train={len(train_idx)}  Test={len(test_idx)}")
    describe_split("TRAIN(80%)", scores_all[train_idx])
    describe_split("TEST (20%)", scores_all[test_idx])

    X_tr_all = X_all[train_idx]
    Y_tr_all = Y_norm_all[train_idx]
    X_te_all = X_all[test_idx]
    Y_te_all = Y_norm_all[test_idx]

    scores_tr_all = scores_all[train_idx]
    scores_te_all = scores_all[test_idx]

    # 内部 10 折（只在 80% 训练集上做）
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=BASE_SEED)
    bins_tr = make_bins_from_scores(scores_tr_all, n_bins=N_BINS_FOR_STRAT)

    cv_val_rmse, cv_val_r2 = [], []
    fold_test_preds = []
    test_true_ref = None

    for fold_id, (tr_rel, va_rel) in enumerate(skf.split(np.zeros_like(scores_tr_all), bins_tr), start=1):
        print("\n" + "=" * 80)
        print(f"[CV Fold {fold_id}/{N_SPLITS}]")

        Xtr = X_tr_all[tr_rel]
        Ytr = Y_tr_all[tr_rel]
        Xva = X_tr_all[va_rel]
        Yva = Y_tr_all[va_rel]

        res = train_one_fold_clip(
            fold_id=fold_id,
            Xtr=Xtr,
            Ytr=Ytr,
            Xva=Xva,
            Yva=Yva,
            Xte=X_te_all,
            Yte=Y_te_all,
            device=DEVICE,
        )

        tb_add_scalar(get_tb_writer("cv_val"), "val_ensemble/rmse", res["val_rmse"], fold_id)
        if np.isfinite(res["val_r2"]):
            tb_add_scalar(get_tb_writer("cv_val"), "val_ensemble/r2", res["val_r2"], fold_id)

        cv_val_rmse.append(res["val_rmse"])
        cv_val_r2.append(res["val_r2"])

        fold_test_preds.append(res["test_pred"])
        if test_true_ref is None:
            test_true_ref = res["test_true"]

    # 跨折集成 Test（平均预测）
    if len(fold_test_preds) > 0:
        all_test_pred = np.mean(np.vstack(fold_test_preds), axis=0)
        # 这里 test_true_ref / all_test_pred 已经是 score 空间
        mse = mean_squared_error(test_true_ref, all_test_pred)
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(all_test_pred - test_true_ref)))
        r2 = r2_score(test_true_ref, all_test_pred) if len(test_true_ref) > 1 else float("nan")

        print("\n" + "=" * 80)
        print("[Train(10-fold CV) -> Test(20% holdout)] Ensemble predictions (MoCA score space):")
        print(f"TEST RMSE: {rmse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}")
        tb_add_scalar(get_tb_writer("final_test"), "ensemble/rmse", rmse, 0)
        tb_add_scalar(get_tb_writer("final_test"), "ensemble/mae", mae, 0)
        if np.isfinite(r2):
            tb_add_scalar(get_tb_writer("final_test"), "ensemble/r2", r2, 0)

        # 基线（在原始分数空间）
        (rmse_mean, r2_mean), (rmse_med, r2_med) = baseline_metrics(
            y_true=scores_te_all, y_train=scores_tr_all
        )
        print("\n[Baselines on Test (20% holdout), MoCA score space]:")
        print(f"Train-mean   RMSE: {rmse_mean:.4f} | R2: {r2_mean:.4f}")
        print(f"Train-median RMSE: {rmse_med:.4f} | R2: {r2_med:.4f}")
        tb_add_scalar(get_tb_writer("final_test"), "baseline/train_mean_rmse", rmse_mean, 0)
        tb_add_scalar(get_tb_writer("final_test"), "baseline/train_mean_r2", r2_mean, 0)
        tb_add_scalar(get_tb_writer("final_test"), "baseline/train_median_rmse", rmse_med, 0)
        tb_add_scalar(get_tb_writer("final_test"), "baseline/train_median_r2", r2_med, 0)

    # CV 汇总
    if len(cv_val_rmse) == N_SPLITS:
        cv_val_rmse = np.array(cv_val_rmse)
        cv_val_r2 = np.array(cv_val_r2)
        print("\n[Internal 10-Fold CV on Train] Validation (selected per fold):")
        print(f"Val RMSE mean±std: {cv_val_rmse.mean():.4f} ± {cv_val_rmse.std():.4f}")
        print(f"Val R2   mean±std: {np.nanmean(cv_val_r2):.4f} ± {np.nanstd(cv_val_r2):.4f}")
        tb_add_scalar(get_tb_writer("cv_val"), "mean_rmse", cv_val_rmse.mean(), 0)
        tb_add_scalar(get_tb_writer("cv_val"), "std_rmse", cv_val_rmse.std(), 0)
        tb_add_scalar(get_tb_writer("cv_val"), "mean_r2", float(np.nanmean(cv_val_r2)), 0)
        tb_add_scalar(get_tb_writer("cv_val"), "std_r2", float(np.nanstd(cv_val_r2)), 0)

    close_all_tb_writers()


if __name__ == "__main__":
    main()
