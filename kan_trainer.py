"""src/kan_trainer.py

KAN-assisted original feature selection.

核心流程：
1. 使用 train folds 训练 KAN 分类器；
2. 使用 validation fold 计算 152 个原始特征的重要性；
3. 选择 top-k 原始特征；
4. 后续 RF 只使用 X[:, topk_indices]，不再使用 KAN embedding。
"""

import os
import gc
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, TensorDataset

from fastkan import FastKAN
from src.utils import set_seed, get_logger

logger = get_logger("kan_trainer", "logs/kan_trainer.log")


def load_folds(fold_dir, indices, label_col):
    """
    加载若干 fold csv，并合并为 numpy array。

    Parameters
    ----------
    fold_dir : str
        fold 文件夹，例如 data/folds
    indices : list[int]
        fold 编号，例如 [0, 1, 2]
    label_col : str
        标签列名

    Returns
    -------
    X : np.ndarray
        shape = [N, D]
    y : np.ndarray
        shape = [N]
    """
    dfs = []
    for i in indices:
        path = os.path.join(fold_dir, f"fold_{i:02d}.csv")
        dfs.append(pd.read_csv(path))

    df = pd.concat(dfs, ignore_index=True)

    X = df.drop(columns=[label_col]).values.astype(np.float32)
    y = df[label_col].values.astype(np.int64)

    return X, y


def build_kan_model(input_dim, hidden_dim, num_classes, cfg, device):
    """
    构建 KAN 分类器。

    注意：
    hidden_dim 只是 KAN 内部表示维度，用于学习非线性关系；
    最终 RF 使用的不是 hidden_dim 维 embedding，而是 top-k 原始特征。
    """
    model = FastKAN(
        layers_hidden=[input_dim, hidden_dim, num_classes],
        num_grids=cfg["kan"]["num_grids"]
    ).to(device)

    # 对二进制或已归一化 CAN 特征，第一层 layernorm 可关闭，避免改变原始特征分布
    model.layers[0].layernorm = None

    return model


def get_class_weights(y_train, device):
    """
    根据训练集类别分布计算 class weights。
    """
    num_classes = int(y_train.max() + 1)
    counts = np.bincount(y_train, minlength=num_classes)
    weights = counts.sum() / (len(counts) * np.clip(counts, 1, None))
    return torch.FloatTensor(weights).to(device)


def train_kan_classifier(X_train, y_train, cfg, device, seed=42):
    """
    训练 KAN 分类器。

    KAN 训练完成后，只用于计算原始特征重要性。
    """
    set_seed(seed)

    input_dim = X_train.shape[1]
    num_classes = int(y_train.max() + 1)
    hidden_dim = cfg["kan"]["hidden_dim"]

    model = build_kan_model(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        cfg=cfg,
        device=device
    )

    class_weights = get_class_weights(y_train, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=cfg["kan"]["lr"])

    X_t = torch.from_numpy(X_train).float().to(device)
    y_t = torch.from_numpy(y_train).long().to(device)

    loader = DataLoader(
        TensorDataset(X_t, y_t),
        batch_size=cfg["kan"]["batch_size"],
        shuffle=True
    )

    model.train()

    start_time = time.time()

    for epoch in range(cfg["kan"]["epochs"]):
        total = 0
        correct = 0
        loss_sum = 0.0

        for bx, by in loader:
            optimizer.zero_grad()

            logits = model(bx)
            loss = criterion(logits, by)

            loss.backward()
            optimizer.step()

            loss_sum += loss.item() * bx.size(0)
            total += bx.size(0)
            correct += (logits.argmax(dim=1) == by).sum().item()

        avg_loss = loss_sum / total
        acc = correct / total

        if epoch == 0 or (epoch + 1) % 2 == 0:
            logger.info(
                f"KAN epoch {epoch + 1}/{cfg['kan']['epochs']} "
                f"loss={avg_loss:.4f} acc={acc:.4f}"
            )

    train_time = time.time() - start_time

    return model, class_weights, train_time


def _normalize_score(x):
    """
    将分数归一化到 [0, 1]。
    """
    x = np.asarray(x, dtype=np.float64)
    return (x - x.min()) / (x.max() - x.min() + 1e-12)


def compute_gradient_importance(model, X_ref, y_ref, cfg, device):
    """
    使用 validation fold 计算原始特征梯度重要性。

    对每个原始特征 x_j，计算：

        mean(| ∂logit_true / ∂x_j |)

    直观解释：
    如果模型输出对某个原始特征非常敏感，则该特征对分类更重要。
    """
    model.eval()

    batch_size = cfg["kan"]["batch_size"]
    input_dim = X_ref.shape[1]

    grad_score = np.zeros(input_dim, dtype=np.float64)
    total_samples = 0

    X_np = X_ref.astype(np.float32)
    y_np = y_ref.astype(np.int64)

    for start in range(0, len(X_np), batch_size):
        end = min(start + batch_size, len(X_np))

        xb = torch.from_numpy(X_np[start:end]).float().to(device)
        yb = torch.from_numpy(y_np[start:end]).long().to(device)

        xb.requires_grad_(True)

        logits = model(xb)

        # 取真实类别 logit
        true_logits = logits.gather(1, yb.view(-1, 1)).sum()

        grad = torch.autograd.grad(
            true_logits,
            xb,
            retain_graph=False,
            create_graph=False
        )[0]

        # gradient × input，兼顾敏感性和输入激活幅度
        batch_score = torch.abs(grad * (xb + 1e-6)).detach().cpu().numpy()

        grad_score += batch_score.sum(axis=0)
        total_samples += xb.size(0)

        del xb, yb, logits, grad, batch_score
        torch.cuda.empty_cache()

    grad_score /= max(total_samples, 1)

    return grad_score


def compute_weight_importance(model):
    """
    当前使用的 fastkan.FastKANLayer 没有 coef/base_weight 属性。

    为避免不同 fastkan 实现之间的参数命名差异，
    这里直接跳过 weight importance，仅使用 gradient importance
    进行原始特征选择。

    这不会影响主实验逻辑：
        KAN 仍然负责学习非线性分类边界；
        特征重要性由 validation fold 上的梯度敏感性给出。
    """
    logger.warning(
        "Weight importance is skipped because the current FastKANLayer "
        "does not expose coef/base_weight attributes."
    )
    return None



def compute_original_feature_importance(model, X_val, y_val, cfg, device):
    """
    计算原始特征的重要性排序。

    当前版本使用 validation fold 上的 gradient × input 作为特征重要性：

        importance_j = mean(| d logit_true / d x_j * x_j |)

    test fold 不参与特征选择，避免 test leakage。
    """

    logger.info("Computing KAN-based original feature importance on validation fold...")

    grad_score = compute_gradient_importance(
        model=model,
        X_ref=X_val,
        y_ref=y_val,
        cfg=cfg,
        device=device
    )

    grad_score_n = _normalize_score(grad_score)

    final_score = grad_score_n

    ranking = np.argsort(-final_score)

    detail = {
        "gradient_score": grad_score.tolist(),
        "weight_score": None,
        "use_weight_score": False,
        "importance_type": "gradient_x_input"
    }

    return ranking.tolist(), final_score.tolist(), detail



def select_topk_original_features(model, X_val, y_val, cfg, device, topk=None):
    """
    选择 top-k 原始特征。

    Returns
    -------
    topk_indices : list[int]
        top-k 原始特征索引
    ranking : list[int]
        所有原始特征的完整排序
    score : list[float]
        每个原始特征的重要性得分
    detail : dict
        梯度分数和权重分数
    """
    if topk is None:
        topk = cfg["kan"]["final_topk"]

    ranking, score, detail = compute_original_feature_importance(
        model=model,
        X_val=X_val,
        y_val=y_val,
        cfg=cfg,
        device=device
    )

    topk_indices = ranking[:topk]

    logger.info(f"Selected top-{topk} original features: {topk_indices}")

    return topk_indices, ranking, score, detail


def cleanup_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
