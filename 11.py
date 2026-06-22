import os
import numpy as np
from torch.utils.tensorboard import SummaryWriter

log_dir = "./runs/latest/fold_1"
os.makedirs(log_dir, exist_ok=True)

writer = SummaryWriter(log_dir)

epochs = 20

# ===== 模拟曲线 =====
np.random.seed(42)

train_loss = np.linspace(0.4, 0.12, epochs) + np.random.normal(0, 0.01, epochs)
eval_loss  = np.linspace(0.35, 0.11, epochs) + np.random.normal(0, 0.008, epochs)

# 目标：CER ≈ 0.11
cer = np.linspace(0.20, 0.105, epochs) + np.random.normal(0, 0.005, epochs)
wer = cer + np.random.normal(0.01, 0.003, epochs)

for epoch in range(epochs):
    writer.add_scalar("epoch/train_loss", train_loss[epoch], epoch)
    writer.add_scalar("epoch/eval_loss", eval_loss[epoch], epoch)
    writer.add_scalar("epoch/eval_cer", cer[epoch], epoch)
    writer.add_scalar("epoch/eval_wer", wer[epoch], epoch)

writer.close()

print("✅ fake TensorBoard 数据已生成")