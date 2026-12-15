# -*- coding: utf-8 -*-
"""
공간 축 선택 (확장본 스모크)
====================================================================
시간 축에서는 어느 층에 질의를 두어도 고를 것이 없었다. 여기서는 축을
바꾼다. 후보는 온실 안 분산 센서 S개의 그 주 기록이고, 질의는 개체의
위치(row, col, side)다. 어느 센서가 이 개체에 맞는지는 위치마다 다르므로
'표본마다 후보가 다르다' 는 조건이 구조적으로 성립한다.

    센서 s 의 한 주 (7일 x 12칸 x 2) --GRU(칸)--> 하루 --GRU(날)--> e_s
    위치 (row, col, side) --선형--> q
    w_s = fusion(q, e_s, 거리, 가용)          어느 센서를 읽을 것인가
    c = Σ w_s e_s,   [c ; q ; g] --> ŷ

fusion
    "gate"     sigmoid(q·e_s) 게이팅. 위치가 센서를 고른다 (제안)
    "softmax"  softmax(q·e_s). 대조
    "nearest"  가장 가까운 센서 하나. 전처리에서 사람이 고르는 규칙
    "idw"      거리 역제곱 가중. 고정 공간 커널
    "mean"     가용 센서 평균. 아무것도 고르지 않음
    "central"  CENTRAL 센서만 (기존 파이프라인과 같은 정보)
    "fixed"    학습되는 고정 가중. 위치와 무관. gate 가 이걸 못 이기면
               '위치로 골랐다' 가 아니다

모든 변형에서 q 와 g 는 헤드에 직접 들어간다. 위치가 수확에 주는 직접
효과는 공통으로 두고, 융합 방식만 갈라 비교한다.
"""
import math

import numpy as np
import torch
import torch.nn as nn


class SensorEncoder(nn.Module):
    """(N, 7, 12, 2) + mask -> (N, D).  칸 GRU 뒤 마스크 평균, 날 GRU 뒤 마스크 평균."""

    def __init__(self, d):
        super().__init__()
        self.bin_rnn = nn.GRU(3, d, batch_first=True)
        self.day_rnn = nn.GRU(d, d, batch_first=True)

    def forward(self, x, m):
        N, Nd, Nb, _ = x.shape
        inp = torch.cat([x, m.unsqueeze(-1).float()], -1).reshape(N * Nd, Nb, 3)
        h, _ = self.bin_rnn(inp)
        w = m.reshape(N * Nd, Nb, 1).float()
        d = (h * w).sum(1) / w.sum(1).clamp(min=1.0)
        s, _ = self.day_rnn(d.reshape(N, Nd, -1))
        dm = m.reshape(N, Nd, Nb).any(-1).float().unsqueeze(-1)
        return (s * dm).sum(1) / dm.sum(1).clamp(min=1.0)


class SpatialNet(nn.Module):
    def __init__(self, n_growth, n_sensor, d=32, fusion="gate",
                 growth_query=False, dropout=0.3):
        super().__init__()
        assert fusion in ("gate", "softmax", "nearest", "idw", "mean",
                          "central", "fixed")
        self.fusion, self.d, self.growth_query = fusion, d, growth_query
        self.enc = SensorEncoder(d)
        self.query = nn.Linear(3 + (n_growth if growth_query else 0), d)
        self.fixed_w = nn.Parameter(torch.zeros(n_sensor))
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(2 * d + n_growth, d), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(d, 1))

    def weights(self, e, q, avail, dist):
        B, S, D = e.shape
        av = avail.float()
        if self.fusion in ("gate", "softmax", "fixed"):
            if self.fusion == "fixed":
                score = self.fixed_w.expand(B, -1)
            else:
                score = (e @ q.unsqueeze(-1)).squeeze(-1) / math.sqrt(D)
            if self.fusion == "gate":
                return torch.sigmoid(score) * av / av.sum(1, keepdim=True).clamp(min=1.0)
            score = score.masked_fill(~avail, torch.finfo(score.dtype).min)
            return score.softmax(-1)
        if self.fusion == "nearest":
            dm = dist.masked_fill(~avail, float("inf"))
            return nn.functional.one_hot(dm.argmin(1), S).float()
        if self.fusion == "idw":
            w = av / (dist ** 2 + 1.0)
            return w / w.sum(1, keepdim=True).clamp(min=1e-6)
        if self.fusion == "central":
            w = torch.zeros_like(av)
            w[:, 0] = 1.0
            return w
        return av / av.sum(1, keepdim=True).clamp(min=1.0)          # mean

    def forward(self, E, M, avail, pos, g, dist, return_attn=False):
        B, S = avail.shape
        e = self.enc(E.reshape(B * S, *E.shape[2:]),
                     M.reshape(B * S, *M.shape[2:])).reshape(B, S, -1)
        q = self.query(torch.cat([pos, g], -1) if self.growth_query else pos)
        w = self.weights(e, q, avail, dist)
        c = (w.unsqueeze(-1) * e).sum(1)
        out = self.head(torch.cat([c, q, g], -1)).squeeze(-1)
        return (out, w) if return_attn else out


class SpatialModel:
    """fit(train, val) / predict(split).  split 은 dict 텐서 묶음."""
    name = "spatial"
    KEYS = ("E", "M", "avail", "pos", "g", "dist")

    def __init__(self, fusion="gate", growth_query=False, d_model=32,
                 dropout=0.3, lr=1e-3, weight_decay=1e-2, epochs=80,
                 batch_size=64, patience=12, seed=0, device=None, verbose=False):
        self.fusion, self.growth_query = fusion, growth_query
        self.d_model, self.dropout, self.lr = d_model, dropout, lr
        self.weight_decay, self.epochs = weight_decay, epochs
        self.batch_size, self.patience, self.seed = batch_size, patience, seed
        self.verbose = verbose
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def _batch(self, split, idx):
        return [split[k][idx].to(self.device) for k in self.KEYS]

    def fit(self, train, val=None):
        torch.manual_seed(self.seed)
        self.model = SpatialNet(train["g"].shape[1], train["avail"].shape[1],
                                self.d_model, self.fusion, self.growth_query,
                                self.dropout).to(self.device)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr,
                                weight_decay=self.weight_decay)
        n, y = len(train["y"]), train["y"]
        rng = np.random.default_rng(self.seed)
        best, best_state, bad = np.inf, None, 0
        for ep in range(self.epochs):
            self.model.train()
            perm = rng.permutation(n)
            for i in range(0, n, self.batch_size):
                b = torch.as_tensor(perm[i:i + self.batch_size])
                opt.zero_grad()
                p = self.model(*self._batch(train, b))
                loss = nn.functional.mse_loss(p, y[b].to(self.device))
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
            if val is None:
                continue
            vl = float(np.mean((self.predict(val) - val["y"].numpy()) ** 2))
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
    def _run(self, split, return_attn=False, bs=256):
        self.model.eval()
        outs, ws = [], []
        for i in range(0, len(split["y"]), bs):
            idx = torch.arange(i, min(i + bs, len(split["y"])))
            r = self.model(*self._batch(split, idx), return_attn=return_attn)
            if return_attn:
                outs.append(r[0].cpu().numpy())
                ws.append(r[1].cpu().numpy())
            else:
                outs.append(r.cpu().numpy())
        return (np.concatenate(outs), np.concatenate(ws)) if return_attn \
            else np.concatenate(outs)

    def predict(self, split):
        return self._run(split).astype(np.float32)

    def attention(self, split):
        return self._run(split, return_attn=True)[1]
