"""src/preprocess.py
读取 CIC-IoV2024 binary CSV，保留 ID*/DATA_* 数值特征，
生成 6-class label，并拆分为 10 个 fold csv。
"""

import os
import glob
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import StratifiedKFold

from src.utils import load_config, ensure_dir, set_seed, get_logger

logger = get_logger("preprocess", "logs/preprocess.log")

# 6-class 标签映射
LABEL_MAP = {
    "BENIGN": 0,
    "DOS": 1,
    "GAS": 2,
    "RPM": 3,
    "SPEED": 4,
    "STEERING_WHEEL": 5,
    "STEERING": 5,
    "SW": 5,
}


def infer_label_from_filename(file_path):
    """
    如果 CSV 内部标签不可用，则从文件名推断 6-class 标签。
    """
    name = os.path.basename(file_path).lower()

    if "benign" in name:
        return 0
    elif "dos" in name:
        return 1
    elif "gas" in name:
        return 2
    elif "rpm" in name:
        return 3
    elif "speed" in name:
        return 4
    elif "steering" in name or "wheel" in name or "sw" in name:
        return 5
    else:
        return None


def normalize_specific_class(value):
    """
    将 specific_class 中的字符串统一成标准标签。
    """
    s = str(value).strip().upper()

    if s in ["BENIGN", "NORMAL"]:
        return "BENIGN"
    if s in ["DOS", "DOs".upper()]:
        return "DOS"
    if s in ["GAS", "SPOOFING-GAS", "SPOOFING_GAS"]:
        return "GAS"
    if s in ["RPM", "SPOOFING-RPM", "SPOOFING_RPM"]:
        return "RPM"
    if s in ["SPEED", "SPOOFING-SPEED", "SPOOFING_SPEED"]:
        return "SPEED"
    if s in [
        "STEERING",
        "STEERING_WHEEL",
        "STEERING-WHEEL",
        "SW",
        "SPOOFING-STEERING_WHEEL",
        "SPOOFING_STEERING_WHEEL",
    ]:
        return "STEERING_WHEEL"

    return s


def load_raw(raw_dir):
    """
    读取 raw_dir 下所有 CSV。
    优先使用 CSV 内部的 specific_class 作为 6-class 标签；
    如果没有 specific_class，则从文件名推断标签。
    """
    abs_dir = os.path.abspath(raw_dir)
    logger.info(f"Reading raw_dir: {abs_dir}")

    files = glob.glob(os.path.join(raw_dir, "*.csv")) + glob.glob(os.path.join(raw_dir, "*.CSV"))

    logger.info(f"Found CSV files: {len(files)}")
    for f in files:
        logger.info(f"  file: {os.path.basename(f)}")

    if len(files) == 0:
        raise FileNotFoundError(f"No CSV files found in: {abs_dir}")

    dfs = []

    for f in files:
        df = pd.read_csv(f)
        name = os.path.basename(f).lower()

        # 只保留 ID* 和 DATA_* 作为特征列
        feature_cols = [
            c for c in df.columns
            if c.startswith("ID") or c.startswith("DATA_")
        ]

        if len(feature_cols) == 0:
            raise ValueError(f"No feature columns found in file: {f}")

        # 优先使用 specific_class 作为 6-class 标签
        if "specific_class" in df.columns:
            labels = (
                df["specific_class"]
                .apply(normalize_specific_class)
                .map(LABEL_MAP)
            )

            if labels.isna().any():
                bad_values = df.loc[labels.isna(), "specific_class"].unique()
                raise ValueError(
                    f"Unknown values in specific_class from file {f}: {bad_values}"
                )

            df_out = df[feature_cols].copy()
            df_out["label"] = labels.astype(np.int64).values

        else:
            # 如果没有 specific_class，则从文件名推断
            lbl = infer_label_from_filename(f)
            if lbl is None:
                logger.warning(f"Skipped unrecognized file: {name}")
                continue

            df_out = df[feature_cols].copy()
            df_out["label"] = lbl

        dfs.append(df_out)

        logger.info(
            f"Loaded {name}: original_shape={df.shape}, "
            f"features={len(feature_cols)}, output_shape={df_out.shape}"
        )

    if len(dfs) == 0:
        raise ValueError(
            "CSV files were found, but no valid data was loaded."
        )

    full = pd.concat(dfs, ignore_index=True)

    logger.info(f"Merged dataset shape: {full.shape}")
    logger.info(f"Label distribution:\n{full['label'].value_counts().sort_index()}")

    return full


def extract_features_and_labels(df):
    """
    从合并后的 DataFrame 中提取 X, y。
    这里只使用 ID* 和 DATA_* 特征，排除 label/category/specific_class 等字符串列。
    """
    feature_cols = [
        c for c in df.columns
        if c.startswith("ID") or c.startswith("DATA_")
    ]

    X = df[feature_cols].astype(np.float32).values
    y = df["label"].astype(np.int64).values

    return X, y, feature_cols


def main():
    cfg = load_config()
    set_seed(cfg["seed"])

    raw_dir = cfg["data"].get("raw_dir", "data/raw")
    logger.info(f"Using raw_dir: {raw_dir}")

    df = load_raw(raw_dir)

    X, y, feature_cols = extract_features_and_labels(df)

    # 你的数据已经是 binary 版本，理论上不需要 bit 展开。
    # 这里仍保留 MinMaxScaler，保证所有特征在 [0, 1]。
    X = MinMaxScaler().fit_transform(X).astype(np.float32)

    logger.info(f"Final feature dim = {X.shape[1]}")
    logger.info(f"Feature columns example: {feature_cols[:10]}")

    out_dir = cfg["data"]["fold_dir"]
    ensure_dir(out_dir)

    skf = StratifiedKFold(
        n_splits=cfg["data"]["total_folds"],
        shuffle=True,
        random_state=cfg["seed"]
    )

    cols = [f"f{i}" for i in range(X.shape[1])]

    for fid, (_, idx) in enumerate(skf.split(X, y), start=1):
        df_fold = pd.DataFrame(X[idx], columns=cols)
        df_fold["label"] = y[idx]

        out_path = os.path.join(out_dir, f"fold_{fid:02d}.csv")
        df_fold.to_csv(out_path, index=False)

        logger.info(
            f"fold_{fid:02d}: {len(idx)} rows, "
            f"label_dist={dict(pd.Series(y[idx]).value_counts().sort_index())}"
        )

    logger.info("Preprocessing finished.")


if __name__ == "__main__":
    main()
