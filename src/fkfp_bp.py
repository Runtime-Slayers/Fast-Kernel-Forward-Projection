"""BP reference baselines (backpropagation), matching base paper protocol:
Adam lr=1e-3, early stopping on validation loss, patience 5 (10 few-shot), batch norm in convnets."""
import time
import numpy as np
import torch
import torch.nn as nn
from fkfp_core import compute_metrics, set_seed


class MLPBP(nn.Module):
    def __init__(self, in_d, out_d, hidden=(1000, 1000, 1000)):
        super().__init__()
        dims = [in_d] + list(hidden) + [out_d]
        self.fcs = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])

    def forward(self, x):
        for fc in self.fcs[:-1]:
            x = torch.relu(fc(x))
        return self.fcs[-1](x)


class Conv1dBP(nn.Module):
    def __init__(self, in_c, seq_len, out_d, hidden_dim=32, n_blocks=4):
        super().__init__()
        dims = [round(hidden_dim * 2 ** (i // 2)) for i in range(n_blocks * 2)]
        mods = []
        cur_c = in_c
        cur_len = seq_len
        for i, c_out in enumerate(dims):
            stride = 2 - ((i + 1) % 2)
            mods.append(nn.Conv1d(cur_c, c_out, kernel_size=3, stride=stride, padding=1))
            mods.append(nn.BatchNorm1d(c_out))
            mods.append(nn.ReLU())
            cur_c = c_out
            cur_len = (cur_len + 2 * 1 - 3) // stride + 1
        self.conv = nn.Sequential(*mods)
        self.fc = nn.Linear(cur_c, out_d)

    def forward(self, x):
        return self.fc(self.conv(x).mean(dim=2))


class Conv2dBP(nn.Module):
    def __init__(self, in_c, out_d, hidden_dim=16, n_blocks=4):
        super().__init__()
        dims = [round(hidden_dim * 2 ** (i // 2)) for i in range(n_blocks * 2)]
        mods = []
        cur_c = in_c
        for i, c_out in enumerate(dims):
            stride = 2 - ((i + 1) % 2)
            mods.append(nn.Conv2d(cur_c, c_out, kernel_size=3, stride=stride, padding=1))
            mods.append(nn.BatchNorm2d(c_out))
            mods.append(nn.ReLU())
            cur_c = c_out
        self.conv = nn.Sequential(*mods)
        self.fc = nn.Linear(cur_c, out_d)

    def forward(self, x):
        return self.fc(self.conv(x).mean(dim=(2, 3)))


def _train_bp(model, X_tr, Y_tr, X_va, Y_va, X_te, Y_te, lr=1e-3, patience=5,
              max_epochs=40, batch_size=128, weight_decay=0.0):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    lossf = nn.BCEWithLogitsLoss()
    best_va, best_state, bad, ep = float("inf"), None, 0, 0
    N = X_tr.shape[0]
    t0 = time.perf_counter()
    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(N)
        for s in range(0, N, batch_size):
            idx = perm[s:s + batch_size]
            xb, yb = X_tr[idx], Y_tr[idx]
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            va_sum, va_n = 0.0, 0
            for vs in range(0, X_va.shape[0], 256):
                xb, yb = X_va[vs:vs + 256], Y_va[vs:vs + 256]
                va_sum += float(lossf(model(xb), yb).item()) * xb.shape[0]
                va_n += xb.shape[0]
            va_loss = va_sum / max(va_n, 1)
        sched.step(va_loss)
        if va_loss < best_va - 1e-5:
            best_va, bad = va_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                ep = epoch + 1
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    train_time = time.perf_counter() - t0
    model.eval()

    def _predict(Xm):
        outs = []
        with torch.no_grad():
            for vs in range(0, Xm.shape[0], 256):
                outs.append(model(Xm[vs:vs + 256]))
        return torch.cat(outs, dim=0).numpy()

    logits_te = _predict(X_te)
    logits_tr = _predict(X_tr[:4096])
    return compute_metrics(logits_tr, Y_tr[:4096]), compute_metrics(logits_te, Y_te), train_time, ep


def bp_mlp(X_tr, Y_tr, X_va, Y_va, X_te, Y_te, hidden=(1000, 1000, 1000), lr=1e-3,
           patience=5, max_epochs=40, batch_size=128, seed=0):
    set_seed(seed)
    model = MLPBP(X_tr.shape[1], Y_tr.shape[1], hidden)
    return _train_bp(model, X_tr, Y_tr, X_va, Y_va, X_te, Y_te, lr, patience, max_epochs, batch_size)


def bp_conv1d(X_tr, Y_tr, X_va, Y_va, X_te, Y_te, hidden_dim=32, n_blocks=4, lr=1e-3,
              patience=5, max_epochs=30, batch_size=64, seed=0):
    set_seed(seed)
    model = Conv1dBP(X_tr.shape[2], X_tr.shape[1], Y_tr.shape[1], hidden_dim, n_blocks)
    xt = X_tr.permute(0, 2, 1)
    xvt = X_va.permute(0, 2, 1)
    xet = X_te.permute(0, 2, 1)
    return _train_bp(model, xt, Y_tr, xvt, Y_va, xet, Y_te, lr, patience, max_epochs, batch_size)


def bp_conv2d(X_tr, Y_tr, X_va, Y_va, X_te, Y_te, hidden_dim=16, n_blocks=4, lr=1e-3,
              patience=5, max_epochs=30, batch_size=128, seed=0, channels_last=True):
    set_seed(seed)
    if not channels_last:
        X_tr = X_tr.permute(0, 3, 1, 2)
        X_va = X_va.permute(0, 3, 1, 2)
        X_te = X_te.permute(0, 3, 1, 2)
    model = Conv2dBP(X_tr.shape[1], Y_tr.shape[1], hidden_dim, n_blocks)
    return _train_bp(model, X_tr, Y_tr, X_va, Y_va, X_te, Y_te, lr, patience, max_epochs, batch_size)
