# -*- coding: utf-8 -*-
"""Train + leave-one-session-out (LOSO) evaluation for the gait-phase models.

Runs the headline ablation in one command::

    python processing/recognition/train.py --model cross_attn
    python processing/recognition/train.py --model imu_only
    python processing/recognition/train.py --model pof_only
    python processing/recognition/train.py --model concat

For every held-out session it: standardises features on the training fold only,
trains with inverse-frequency class weights + early stopping, predicts the
held-out session, and accumulates predictions. Finally it reports macro-F1 /
per-phase F1 / confusion matrix via ``evaluate.py``.

Device-agnostic: uses CUDA if available, else CPU (the original cross-LSTM code
hard-coded ``.cuda()``; here it runs on a laptop too).
"""
import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))  # project root for config
import config as pof_config  # noqa: E402

import dataset as ds          # noqa: E402
from models import build_model  # noqa: E402
import evaluate as ev          # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _scale(train_x, *others):
    """Fit StandardScaler on train windows, apply to all. x: (N, T, C)."""
    n, t, c = train_x.shape
    scaler = StandardScaler().fit(train_x.reshape(-1, c))
    out = [scaler.transform(train_x.reshape(-1, c)).reshape(n, t, c).astype(np.float32)]
    for x in others:
        m = x.shape[0]
        out.append(scaler.transform(x.reshape(-1, c)).reshape(m, t, c).astype(np.float32))
    return out


def _batches(xp, xi, y, bs, shuffle):
    idx = np.arange(len(y))
    if shuffle:
        np.random.shuffle(idx)
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        yield (torch.from_numpy(xp[b]).to(DEVICE),
               torch.from_numpy(xi[b]).to(DEVICE),
               torch.from_numpy(y[b]).to(DEVICE))


def train_one_fold(model_name, tr, va, pof_dim, imu_dim, args, cls_w):
    model = build_model(model_name, pof_dim, imu_dim,
                        hidden_dim=args.hidden_dim, dropout_rate=args.dropout).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(cls_w).to(DEVICE))
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)

    Xp_tr, Xi_tr, y_tr = tr
    Xp_va, Xi_va, y_va = va
    best_f1, best_state, stale = -1.0, None, 0
    for epoch in range(args.epochs):
        model.train()
        for bp, bi, by in _batches(Xp_tr, Xi_tr, y_tr, args.batch_size, True):
            optim.zero_grad()
            loss = criterion(model(bp, bi), by)
            loss.backward()
            optim.step()
        # validate (held-out session)
        preds = predict(model, Xp_va, Xi_va, args.batch_size)
        f1 = ev.macro_f1(y_va, preds)
        if f1 > best_f1:
            best_f1, best_state, stale = f1, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            stale += 1
            if stale > args.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict(model, xp, xi, bs=256):
    model.eval()
    out = []
    for s in range(0, len(xp), bs):
        bp = torch.from_numpy(xp[s:s + bs]).to(DEVICE)
        bi = torch.from_numpy(xi[s:s + bs]).to(DEVICE)
        out.append(model(bp, bi).argmax(1).cpu().numpy())
    return np.concatenate(out) if out else np.empty((0,), dtype=np.int64)


def main():
    ap = argparse.ArgumentParser(description="LOSO training for gait-phase recognition")
    ap.add_argument("--model", default="cross_attn", choices=["pof_only", "imu_only", "concat", "cross_attn"])
    ap.add_argument("--window_size", type=int, default=50, help="samples @100Hz (50 = 0.5s)")
    ap.add_argument("--stride", type=int, default=25)
    ap.add_argument("--ipsi_only", action="store_true", help="use only left foot (POF+L-IMU)")
    ap.add_argument("--hidden_dim", type=int, default=50)
    ap.add_argument("--dropout", type=float, default=0.4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch_size", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=None,
                    help="dataset dir of <session>/merged.csv (default: config.SESSIONS_DIR; "
                         "e.g. data/_stage_crop built by the one-click pipeline)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    print(f"device = {DEVICE}")

    data_dir = args.data or pof_config.SESSIONS_DIR
    print(f"data = {data_dir}")
    Xp, Xi, y, groups, (pc, ic) = ds.build_windows(
        data_dir, window_size=args.window_size,
        stride=args.stride, ipsi_only=args.ipsi_only)
    pof_dim, imu_dim = Xp.shape[2], Xi.shape[2]
    sessions = sorted(set(groups))
    print(f"model={args.model}  sessions={len(sessions)}  windows={len(y)}  "
          f"pof_dim={pof_dim} imu_dim={imu_dim}")

    all_true, all_pred = [], []
    for held in sessions:
        te = groups == held
        tr = ~te
        cls_w = ds.class_weights(y[tr])
        (Xp_tr, Xp_te) = _scale(Xp[tr], Xp[te])
        (Xi_tr, Xi_te) = _scale(Xi[tr], Xi[te])
        model = train_one_fold(
            args.model,
            (Xp_tr, Xi_tr, y[tr]),
            (Xp_te, Xi_te, y[te]),
            pof_dim, imu_dim, args, cls_w)
        preds = predict(model, Xp_te, Xi_te, args.batch_size)
        f1 = ev.macro_f1(y[te], preds)
        print(f"  [LOSO] held={held}  macroF1={f1:.3f}  (n={te.sum()})")
        all_true.append(y[te])
        all_pred.append(preds)

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    ev.report(y_true, y_pred, title=f"{args.model} (LOSO)",
              save_dir=os.path.join(pof_config.FIGURES_DIR, "recognition"))


if __name__ == "__main__":
    main()
