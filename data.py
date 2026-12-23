"""Data loading, view construction, normalisation and feature dropping.

Fixes with respect to the previous version of this code:
  * feature dropping ranks the *feature* axis of each view and deletes that
    same axis (the public code ranked one axis and deleted another);
  * the first left singular vector is used in absolute value (the public
    code clamped negatives to zero);
  * dropping is applied to both views as described in the paper;
  * the data path, dictionary keys, ROI count and number of frames are
    configurable instead of hard-coded to ADNI/90/90.
"""

import random

import numpy as np
import torch


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def _to_series(obj, key):
    arr = np.asarray(obj[key])
    if arr.dtype == object:
        return [np.asarray(a, dtype=np.float64) for a in arr.reshape(-1)]
    if arr.ndim == 3:
        return [np.asarray(arr[i], dtype=np.float64) for i in range(arr.shape[0])]
    if arr.ndim == 2:
        return [np.asarray(arr, dtype=np.float64)]
    raise ValueError(f"unexpected time-series array shape {arr.shape}")


def _prepare(ts, max_frames, roi):
    """Return a (frames, rois) array, trimming or zero-padding as requested."""
    if ts.ndim != 2:
        raise ValueError(f"expected a 2-D time series, got shape {ts.shape}")
    if roi > 0:
        if ts.shape[1] != roi and ts.shape[0] == roi:      # (roi, time)
            ts = ts.T
        if ts.shape[1] < roi:
            raise ValueError(f"subject has {ts.shape[1]} ROIs, --roi asks for {roi}")
        ts = ts[:, :roi]
    if max_frames > 0:
        if ts.shape[0] > max_frames:
            ts = ts[:max_frames]
        elif ts.shape[0] < max_frames:
            ts = np.pad(ts, [(0, max_frames - ts.shape[0]), (0, 0)],
                        mode="constant")
    return ts


def _pad_to_common(series):
    t_max = max(s.shape[0] for s in series)
    out = []
    for s in series:
        if s.shape[0] < t_max:
            s = np.pad(s, [(0, t_max - s.shape[0]), (0, 0)], mode="constant")
        out.append(s)
    return out


# --------------------------------------------------------------------------
# split (same logic as the public code, so `--shuffle-seed 2` reproduces it)
# --------------------------------------------------------------------------
def generate_partition(labels, train_ratio, val_ratio, test_ratio, seed):
    random.seed(seed)
    indices = np.arange(len(labels))
    random.shuffle(indices)
    labels_shuffled = labels[indices]
    train_idx, val_idx, test_idx = [], [], []
    for label in np.unique(labels):
        class_idx = indices[labels_shuffled == label]
        n = len(class_idx)
        n_train = int(train_ratio * n)
        n_val = int(val_ratio * n)
        train_idx.extend(class_idx[:n_train].tolist())
        val_idx.extend(class_idx[n_train:n_train + n_val].tolist())
        test_idx.extend(class_idx[n_train + n_val:].tolist())
    return np.array(train_idx), np.array(val_idx), np.array(test_idx)


# --------------------------------------------------------------------------
# feature dropping (paper Sec. III-C / Algorithm 1)
# --------------------------------------------------------------------------
def common_indices(x_train, n_remove):
    """Per-node SVD over the feature axis; return the top-n feature indices.

    x_train : (subjects, nodes, features)
    score   : mean over nodes of |first left singular vector| per feature.
    """
    m, n_nodes, d = x_train.shape
    n_remove = max(0, min(n_remove, d - 1))
    if n_remove == 0:
        return np.empty(0, dtype=int)
    scores = np.zeros(d, dtype=np.float64)
    for node in range(n_nodes):
        mat = x_train[:, node, :].T          # features x subjects
        u, _, _ = np.linalg.svd(mat, full_matrices=False)
        scores += np.abs(u[:, 0])
    scores /= max(n_nodes, 1)
    order = np.argsort(-scores, kind="stable")
    return np.sort(order[:n_remove])


# --------------------------------------------------------------------------
# main entry
# --------------------------------------------------------------------------
def load_data(args, device, split_seed):
    obj = np.load(args.data, allow_pickle=True).item()
    series = _to_series(obj, args.timeseries_key)
    labels = np.asarray(obj[args.label_key]).reshape(-1)
    if len(labels) != len(series):
        raise ValueError(f"{len(series)} series but {len(labels)} labels")
    labels = labels - labels.min()
    labels = labels.astype(np.int64)

    series = [_prepare(s, args.max_frames, args.roi) for s in series]
    if args.max_frames <= 0:
        series = _pad_to_common(series)
    data = np.stack(series)                       # (M, frames, rois)
    n_frames, n_rois = data.shape[1], data.shape[2]
    if args.ts_node_axis == "time" and n_frames != n_rois:
        raise ValueError(
            f"with --ts-node-axis time the two views must have the same number "
            f"of nodes; got {n_frames} frames and {n_rois} ROIs. Use "
            f"--ts-node-axis roi (ROIs as nodes of both views), or "
            f"--roi {n_frames} / --max-frames {n_rois}.")

    idx_train, idx_val, idx_test = generate_partition(
        labels, args.train_ratio, args.val_ratio,
        1.0 - args.train_ratio - args.val_ratio, split_seed)

    # normalise time series per time point with training statistics
    train_ts = data[idx_train]
    train_ts_t = train_ts.transpose(0, 2, 1)      # (M, roi, time)
    flat = train_ts_t.reshape(-1, train_ts_t.shape[-1])
    mean_ts, std_ts = flat.mean(0), flat.std(0)
    std_ts[std_ts == 0] = 1.0
    norm_ts = ((data.transpose(0, 2, 1) - mean_ts) / std_ts).transpose(0, 2, 1)
    if args.ts_node_axis == "roi":
        norm_ts = norm_ts.transpose(0, 2, 1)      # (M, rois, frames)

    # Pearson functional connectivity as the second view
    fc = np.stack([np.nan_to_num(np.corrcoef(s.T)) for s in data])
    train_fc = fc[idx_train]
    mean_fc, std_fc = train_fc.mean(), train_fc.std()
    std_fc = 1.0 if std_fc == 0 else std_fc
    norm_fc = (fc - mean_fc) / std_fc

    if args.use_common_feature_removal:
        ts_idx = common_indices(norm_ts[idx_train], args.n_remove_features)
        fc_idx = common_indices(norm_fc[idx_train], args.n_remove_features)
        norm_ts = np.delete(norm_ts, ts_idx, axis=2)
        norm_fc = np.delete(norm_fc, fc_idx, axis=2)
        print(f"[feature dropping] TS removed {ts_idx.tolist()}, "
              f"FC removed {fc_idx.tolist()}")

    feature_list = [
        torch.as_tensor(norm_ts, dtype=torch.float32, device=device),
        torch.as_tensor(norm_fc, dtype=torch.float32, device=device),
    ]
    labels_t = torch.as_tensor(labels, dtype=torch.long, device=device)
    return feature_list, labels_t, idx_train, idx_val, idx_test
