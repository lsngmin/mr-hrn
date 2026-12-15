# -*- coding: utf-8 -*-
"""
기존 방식 비교군 - 계층도 교차 어텐션도 없는 단일 시퀀스 모델
====================================================================
논문이 비판한 접근을 그대로 구현한다. 전처리 단계에서 주기를 하나로
맞춘 뒤, 평평한 시퀀스 하나를 시계열 모델에 넣는다.

    집계  환경을 구간 통계로 줄이고, 저빈도를 같은 축에 채워 넣는다
          -> 이산화 구간 길이와 집계 함수를 사용자가 지정해야 한다
    보간  환경은 원 해상도 그대로 두고, 저빈도를 매 시점으로 채워 넣는다
          -> 관측되지 않은 값을 만들어 넣는다
    mTAN  전체 시퀀스를 학습되는 참조 시점 집합으로 재표현한다

MR-HAN 과의 차이는 두 가지 모두다.
    계층 구조가 없다 - 관측 / 중간 척도 / 상위 척도로 나누지 않는다
    교차 어텐션이 없다 - 저빈도가 질의가 아니라 입력 채널로 합류한다
"""
import math

import numpy as np
import torch
import torch.nn as nn

from .mrhan import MultiTimeAttention


class PositionalEncoding(nn.Module):
    def __init__(self, d, max_len=4096):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(1e4) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[:pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:x.shape[1]]


class FlatSeq(nn.Module):
    """평평한 시퀀스 하나를 인코딩해 예측한다.

    encoder
        gru / lstm      순환 신경망
        transformer     표준 인코더 (시점을 토큰으로)
        patchtst        시퀀스를 패치로 나눠 토큰화 (Nie et al., ICLR 2023)
        itransformer    변수를 토큰으로 (Liu et al., ICLR 2024)
        mtan            학습되는 참조 시점으로 재표현 (Shukla & Marlin 2021)

    어느 것도 서로 다른 측정 주기를 그대로 받지 못한다. 전부 하나의
    정규 격자를 전제하므로 집계나 보간이 선행되어야 한다.
    """

    def __init__(self, n_in, d_model=64, dropout=0.3, encoder="gru",
                 n_ref=16, n_head=4, n_layer=2, patch=16):
        super().__init__()
        self.encoder, self.patch = encoder, patch
        d_out = d_model
        if encoder in ("gru", "lstm"):
            cls = nn.GRU if encoder == "gru" else nn.LSTM
            self.rnn = cls(n_in, d_model, batch_first=True)
        elif encoder == "mtan":
            self.mtan = MultiTimeAttention(n_in, d_model, n_ref=n_ref)
        else:
            if encoder == "transformer":
                self.embed = nn.Linear(n_in, d_model)
            elif encoder == "patchtst":
                # 채널마다 따로 패치를 만들어 토큰화한다 (채널 독립)
                self.embed = nn.Linear(patch, d_model)
            else:                                   # itransformer
                self.embed = nn.LazyLinear(d_model)  # 변수별 전체 시계열
            self.pos = PositionalEncoding(d_model)
            layer = nn.TransformerEncoderLayer(
                d_model, n_head, d_model * 4, dropout, batch_first=True,
                norm_first=True)
            self.tr = nn.TransformerEncoder(layer, n_layer)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(d_out, d_model), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(d_model, 1))

    def forward(self, x, mask):
        if self.encoder in ("gru", "lstm"):
            out = self.rnn(x)[1]
            z = (out[0] if self.encoder == "lstm" else out)[-1]
        elif self.encoder == "mtan":
            z = self.mtan(x, mask)
        elif self.encoder == "transformer":
            z = self.tr(self.pos(self.embed(x))).mean(1)
        elif self.encoder == "patchtst":
            B, T, C = x.shape
            p = self.patch
            T2 = T - T % p
            xp = x[:, :T2].transpose(1, 2).reshape(B * C, T2 // p, p)
            z = self.tr(self.pos(self.embed(xp))).mean(1)
            z = z.reshape(B, C, -1).mean(1)
        else:                                       # itransformer
            z = self.tr(self.embed(x.transpose(1, 2))).mean(1)
        return self.head(z).squeeze(-1)


class FlatModel:
    """fit / predict 규약을 지키는 기존 방식 비교군.

    grid : "daily" | "slot"
        daily 는 하루를 구간 통계로 줄인 축(집계), slot 은 원 해상도 축(보간).
    agg : "mean" | "stats"
        daily 격자에서 쓸 집계 함수. 사용자가 지정해야 하는 값이다.
    n_bins : int
        하루를 몇 구간으로 나눌지. 이것도 사용자가 지정해야 한다.
    encoder : "gru" | "mtan"
    """
    name = "flat"

    def __init__(self, grid="daily", agg="mean", n_bins=1, encoder="gru",
                 d_model=64, dropout=0.3, lr=1e-3, weight_decay=1e-2,
                 epochs=100, batch_size=64, patience=12, seed=0, L=4,
                 growth="resid", slot_stride=1, n_ref=16, n_head=4,
                 n_layer=2, patch=16, device=None, verbose=True):
        self.grid, self.agg, self.n_bins = grid, agg, n_bins
        self.encoder, self.n_ref = encoder, n_ref
        self.n_head, self.n_layer, self.patch = n_head, n_layer, patch
        self.d_model, self.dropout = d_model, dropout
        self.lr, self.weight_decay = lr, weight_decay
        self.epochs, self.batch_size, self.patience = epochs, batch_size, patience
        self.seed, self.L, self.growth = seed, L, growth
        self.slot_stride, self.verbose = slot_stride, verbose
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu"))

    # ---- 입력 구성 ----
    def _tensors(self, split):
        hi = split.hist_idx[:, -self.L:]
        Xh = split.X[hi]                                   # (n, L, N, T, C)
        Mh = split.mask[hi]
        if self.slot_stride > 1:
            Xh = Xh[:, :, :, ::self.slot_stride]
            Mh = Mh[:, :, :, ::self.slot_stride]
        n, L, N, T, C = Xh.shape

        # 저빈도를 같은 축에 채워 넣는다 (전방 채움 = 계단 보간)
        # 이력은 그 해 전체 배열에서 가져온다 (hist_idx 가 그 안을 가리킴)
        g = split.Gr_all[hi].copy()
        obs = split.g_mask_all[hi][:, :, 0].copy()
        for j in range(1, L):
            f = ~obs[:, j]
            g[f, j] = g[f, j - 1]
            obs[f, j] = obs[f, j - 1]

        if self.grid == "daily":
            k = self.n_bins
            x = Xh.reshape(n, L, N, k, T // k, C)
            m = Mh.reshape(n, L, N, k, T // k, 1).astype(np.float32)
            cnt = np.maximum(m.sum(4), 1e-6)
            mean = (x * m).sum(4) / cnt
            if self.agg == "mean":
                feat = mean
            else:
                var = ((x - mean[:, :, :, :, None]) ** 2 * m).sum(4) / cnt
                lo = np.where(m.astype(bool), x, np.inf).min(4)
                hi_ = np.where(m.astype(bool), x, -np.inf).max(4)
                feat = np.concatenate([mean, np.sqrt(var), lo, hi_], axis=-1)
            env = feat.reshape(n, L * N, -1)               # 하루 = 한 시점
            gseq = np.repeat(g[:, :, None, :], N, axis=2).reshape(n, L * N, -1)
            msk = np.ones(env.shape[:2], dtype=bool)
        else:                                              # slot 격자
            env = Xh.reshape(n, L * N * T, C)
            gseq = np.repeat(g[:, :, None, :], N * T, axis=2)
            gseq = gseq.reshape(n, L * N * T, -1)
            msk = Mh.reshape(n, L * N * T)

        x = np.concatenate([np.nan_to_num(env, nan=0.0), gseq], axis=-1)
        return (torch.from_numpy(np.ascontiguousarray(x)).float(),
                torch.from_numpy(np.ascontiguousarray(msk)),
                torch.from_numpy(split.y).float())

    # ---- 학습 ----
    def fit(self, train, val=None):
        Xt, Mt, yt = self._tensors(train)
        torch.manual_seed(self.seed)
        self.model = FlatSeq(Xt.shape[-1], self.d_model, self.dropout,
                             self.encoder, self.n_ref, self.n_head,
                             self.n_layer, self.patch).to(self.device)
        if any(p.is_meta for p in self.model.parameters()):   # LazyLinear 초기화
            with torch.no_grad():
                self.model(Xt[:2].to(self.device), Mt[:2].to(self.device))
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr,
                                weight_decay=self.weight_decay)
        n = len(yt)
        rng = np.random.default_rng(self.seed)
        best, best_state, bad = np.inf, None, 0
        if val is not None:
            Xv, Mv, yv = self._tensors(val)

        for ep in range(self.epochs):
            self.model.train()
            perm = rng.permutation(n)
            for i in range(0, n, self.batch_size):
                b = perm[i:i + self.batch_size]
                opt.zero_grad()
                p = self.model(Xt[b].to(self.device), Mt[b].to(self.device))
                loss = nn.functional.mse_loss(p, yt[b].to(self.device))
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
            if val is None:
                continue
            vl = float(np.mean((self._infer(Xv, Mv) - yv.numpy()) ** 2))
            if vl < best - 1e-5:
                best, bad = vl, 0
                best_state = {k: v.detach().clone()
                              for k, v in self.model.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def _infer(self, X, M, bs=128):
        self.model.eval()
        out = []
        for i in range(0, len(X), bs):
            out.append(self.model(X[i:i + bs].to(self.device),
                                  M[i:i + bs].to(self.device)).cpu().numpy())
        return np.concatenate(out)

    def predict(self, split):
        X, M, _ = self._tensors(split)
        return self._infer(X, M).astype(np.float32)
