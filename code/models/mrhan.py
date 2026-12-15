# -*- coding: utf-8 -*-
"""
MR-HAN (Multi-Rate Hierarchical Attention Network)
====================================================================
고빈도 관측을 관측 수준과 중간 척도 수준의 두 단계 어텐션으로 상위
척도까지 압축한 뒤, 저빈도 관측을 질의로 하는 교차 어텐션으로 두 계층을
결합한다.

    x_t (관측)  --GRU--> h_t  --어텐션 α--> d_i (중간 척도, 하루)
    d_i         --GRU--> s_i  --어텐션 β--> e_w (상위 척도, 한 주)
    g_w --> q_w,   γ_j = softmax(q_w^T e_j / sqrt(D)),   c_w = Σ γ_j e_j
    [c_w ; q_w] --> ŷ

비교 대상 (compress 인자) - 고빈도 압축 방식만 바꾸고 나머지는 동일
    compress="learned"  양방향 GRU 로 인코딩한 뒤 어텐션으로 집약 (제안)
    compress="mean"     원 관측의 구간 평균 (집계 기반 전처리)
    compress="stats"    구간별 평균/최소/최대/표준편차 (더 강한 집계)
    n_bins              한 중간 척도를 몇 구간으로 나눌지. 집계 방식에서는
                        사용자가 지정해야 하는 값이며, 제안 구조에는 없다.

절제 변형 (fusion / pooling 인자)
    fusion="cross"   교차 어텐션 (제안 구조). 질의에 따라 샘플마다 다른 가중
    fusion="fixed"   학습되는 고정 가중. 모든 샘플에 같은 γ 를 쓴다
    fusion="gate"    질의 기반 게이팅. softmax 대신 sigmoid 를 쓴다
    fusion="concat"  과거 상위 척도를 균등 평균
    fusion="noquery" 저빈도 관측을 아예 쓰지 않음
    pooling="mean"   두 단계 어텐션을 평균으로 대체

gate 를 둔 이유
    softmax 는 합이 1 인 가중치이므로 '어느 구간이 중요한가' 를 고르는
    연산이다. 그런데 K 주 누적 수확량은 특정 한 주가 월등해서 결정되는
    것이 아니라 여러 주의 조건이 쌓여 만들어진다. softmax 로 한 곳에
    집중할수록 '몇 주나 좋았는가' 라는 정보가 정규화에서 지워진다.

    게이팅은 각 상위 척도를 독립적으로 판단하므로 기여한 구간이 많을수록
    융합 표현의 크기가 커진다. 누적형 목표에는 이쪽이 맞다.

fixed 를 둔 이유
    cross 가 concat 을 이기더라도 그것이 '질의 기반 선택' 때문인지
    '최근 구간에 더 가중' 같은 고정 규칙 때문인지 구분되지 않는다.
    fixed 가 cross 와 같으면 질의는 기여하지 않은 것이다.

    fixed 의 γ 도 샘플마다 완전히 같지는 않다. 이력이 없는 슬롯은
    마스킹되므로 사용 가능한 슬롯 수에 따라 달라진다. 따라서 cross 와
    fixed 의 γ 표준편차가 같다면, cross 의 변동도 질의가 아니라 마스킹에서
    온 것이다.
"""
import math

import numpy as np
import torch
import torch.nn as nn


# =============================================================
# 구성 요소
# =============================================================
class Attention(nn.Module):
    """u_t = tanh(W h_t + b),  α_t = softmax(u_t^T u_c),  d = Σ α_t h_t"""

    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.ctx = nn.Parameter(torch.randn(dim) * 0.1)

    def forward(self, h, mask=None):
        a = torch.tanh(self.proj(h)) @ self.ctx
        if mask is not None:
            a = a.masked_fill(~mask, torch.finfo(a.dtype).min)
        a = a.softmax(-1)
        return (a.unsqueeze(-1) * h).sum(-2), a


class MeanPool(nn.Module):
    """어텐션을 평균으로 대체한 절제 변형."""

    def forward(self, h, mask=None):
        if mask is None:
            return h.mean(-2), None
        w = mask.float()
        w = w / w.sum(-1, keepdim=True).clamp(min=1e-6)
        return (w.unsqueeze(-1) * h).sum(-2), w


class MultiTimeAttention(nn.Module):
    """mTAN 의 다중 시간 어텐션 (Shukla & Marlin, ICLR 2021).

    관측을 학습되는 참조 시점 집합으로 재표현한다. 시간을 주기 함수로
    임베딩하고, 참조 시점의 임베딩을 질의로 삼아 관측에 어텐션을 건다.
    논문 서론이 언급한 "공통의 참조 시점으로 재표현하는" 방식이다.

    본 구조와의 차이: mTAN 은 관측을 고정된 참조 시점 격자로 옮기고,
    본 구조는 격자를 두지 않고 어텐션으로 직접 집약한다.
    """

    def __init__(self, n_ch, d_out, n_ref=8, d_time=16, n_head=2):
        super().__init__()
        self.n_ref, self.d_time, self.n_head = n_ref, d_time, n_head
        self.w = nn.Parameter(torch.randn(d_time) * 0.1)
        self.b = nn.Parameter(torch.randn(d_time) * 0.1)
        self.ref = nn.Parameter(torch.linspace(0, 1, n_ref))
        self.q_proj = nn.Linear(d_time, d_time * n_head)
        self.k_proj = nn.Linear(d_time, d_time * n_head)
        self.out = nn.Linear(n_ref * n_ch * n_head, d_out)

    def embed(self, t):
        """t: (..., ) -> (..., d_time).  선형 항 하나 + 주기 항."""
        z = t.unsqueeze(-1) * self.w + self.b
        return torch.cat([z[..., :1], torch.sin(z[..., 1:])], dim=-1)

    def forward(self, x, mask):
        # x (B, T, C),  mask (B, T)
        B, T, C = x.shape
        H, D = self.n_head, self.d_time
        t = torch.linspace(0, 1, T, device=x.device)
        k = self.k_proj(self.embed(t)).view(T, H, D)              # (T, H, D)
        q = self.q_proj(self.embed(self.ref)).view(self.n_ref, H, D)
        score = torch.einsum("rhd,thd->hrt", q, k) / math.sqrt(D)
        score = score.unsqueeze(0).expand(B, -1, -1, -1)
        score = score.masked_fill(~mask[:, None, None, :],
                                  torch.finfo(score.dtype).min)
        a = score.softmax(-1)                                     # (B,H,R,T)
        v = torch.einsum("bhrt,btc->bhrc", a, x)
        return self.out(v.reshape(B, -1))


class MRHAN(nn.Module):
    def __init__(self, n_ch=2, n_growth=6, d_model=32, L=4, dropout=0.3,
                 fusion="cross", pooling="attention",
                 compress="learned", n_bins=1, lag_embed=False):
        super().__init__()
        self.L, self.fusion = L, fusion
        self.compress, self.n_bins = compress, n_bins
        pool = Attention if pooling == "attention" else (lambda d: MeanPool())

        if compress == "learned":
            # 관측 수준은 양방향, 중간 척도 수준은 단방향.
            # 논문 2.1: 관측 인코딩에만 "양방향"이 명시되어 있다.
            self.obs_rnn = nn.GRU(n_ch, d_model, batch_first=True,
                                  bidirectional=True)
            self.obs_pool = pool(2 * d_model)
            mid_in = 2 * d_model
        elif compress == "mtan":
            self.obs_mtan = MultiTimeAttention(n_ch, 2 * d_model, n_ref=n_bins)
            mid_in = 2 * d_model
        else:
            # 집계 기반 전처리. 원 관측을 구간 통계로 줄인 뒤 선형 사상만
            # 거친다. 구간 내부의 변동 형태는 여기서 사라진다.
            n_stat = 1 if compress == "mean" else 4
            self.obs_proj = nn.Linear(n_ch * n_stat * n_bins, 2 * d_model)
            mid_in = 2 * d_model
        # 보간 기반 비교군은 저빈도 관측을 고빈도 축에 채워 넣는다.
        # 질의로 쓰지 않고 입력 채널로 합류시키므로 교차 어텐션이 없다.
        if fusion == "interp":
            mid_in += n_growth
        self.mid_rnn = nn.GRU(mid_in, d_model, batch_first=True)
        self.mid_pool = pool(d_model)
        self.to_upper = nn.Linear(d_model, d_model)

        # 논문 2.2: "저빈도 관측 g_w 를 선형 변환하여 질의 q_w 를 얻고".
        # 비선형 층을 쌓지 않는다.
        self.query = nn.Linear(n_growth, d_model)
        # 지연 임베딩. 교차 어텐션이 '몇 개 상위 척도 이전인가' 를 키에서
        # 직접 읽을 수 있게 한다. 없으면 지연 정보를 e_j 내용으로만
        # 추론해야 하고, 그 결과 가중치가 균등에 가까워진다.
        self.lag_emb = (nn.Parameter(torch.zeros(L, d_model))
                        if lag_embed else None)
        # g_w 가 결측일 때 쓰는 학습되는 표현. 관측되지 않은 값을 만들어
        # 채우는 대신, 결측이라는 사실 자체를 하나의 표현으로 둔다.
        self.missing_q = nn.Parameter(torch.zeros(d_model))
        # 질의 없이 학습되는 고정 가중 (fusion="fixed" 대조군)
        self.fixed_w = nn.Parameter(torch.zeros(L))

        head_in = d_model if fusion in ("noquery", "interp") else 2 * d_model
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(head_in, d_model), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(d_model, 1))
        self.d_model = d_model

    def upper(self, X, obs_mask, g_seq=None):
        """(B, L, N, T, C) -> (B, L, D).  고빈도 계층의 단계적 압축.

        어텐션 가중치 α(관측 수준)와 β(중간 척도 수준)를 함께 돌려준다.
        논문 3장이 이 둘을 해석 경로로 제시하므로 밖에서 꺼낼 수 있어야
        한다.
        """
        B, L, N, T, C = X.shape
        if self.compress == "learned":
            h, _ = self.obs_rnn(X.reshape(B * L * N, T, C))
            d, alpha = self.obs_pool(h, obs_mask.reshape(B * L * N, T))
        elif self.compress == "mtan":
            d = self.obs_mtan(X.reshape(B * L * N, T, C),
                              obs_mask.reshape(B * L * N, T))
            alpha = None
        else:
            d, alpha = self._aggregate(X, obs_mask), None
        d = d.reshape(B * L, N, -1)
        if g_seq is not None:                     # 보간된 저빈도 관측 합류
            d = torch.cat([d, g_seq.reshape(B * L, 1, -1).expand(-1, N, -1)],
                          dim=-1)
        s, _ = self.mid_rnn(d)
        e, beta = self.mid_pool(s)
        e = self.to_upper(e).reshape(B, L, self.d_model)
        a = None if alpha is None else alpha.reshape(B, L, N, T)
        b = None if beta is None else beta.reshape(B, L, N)
        return e, a, b

    def _aggregate(self, X, obs_mask):
        """집계 기반 전처리. 구간을 나누고 지정된 통계로 줄인다."""
        B, L, N, T, C = X.shape
        k = self.n_bins
        x = X.reshape(B * L * N, k, T // k, C)
        m = obs_mask.reshape(B * L * N, k, T // k, 1).float()
        cnt = m.sum(2).clamp(min=1e-6)
        mean = (x * m).sum(2) / cnt
        if self.compress == "mean":
            feat = mean
        else:
            var = ((x - mean.unsqueeze(2)) ** 2 * m).sum(2) / cnt
            big = torch.finfo(x.dtype).max
            lo = torch.where(m.bool(), x, torch.full_like(x, big)).amin(2)
            hi = torch.where(m.bool(), x, torch.full_like(x, -big)).amax(2)
            feat = torch.cat([mean, var.sqrt(), lo, hi], dim=-1)
        return self.obs_proj(feat.reshape(B * L * N, -1))

    def forward(self, X, obs_mask, g, g_obs, hist_mask, g_seq=None,
                return_attn=False):
        # 보간 기반: 저빈도 관측을 상위 척도마다 채워 넣어 입력에 합류시킨다
        e, alpha, beta = self.upper(
            X, obs_mask, g_seq if self.fusion == "interp" else None)

        # g_w 가 결측이면 학습되는 결측 표현으로 대체한다
        q = torch.where(g_obs.unsqueeze(-1), self.query(g),
                        self.missing_q.expand(len(g), -1))

        if self.fusion in ("cross", "fixed", "gate"):
            if self.fusion == "fixed":          # 질의를 쓰지 않는 고정 가중
                score = self.fixed_w.expand(len(e), -1)
            else:
                k = e if self.lag_emb is None else e + self.lag_emb
                score = (k @ q.unsqueeze(-1)).squeeze(-1)
                score = score / math.sqrt(self.d_model)
            if self.fusion == "gate":
                # 정규화하지 않는다. 기여한 구간이 많을수록 c_w 가 커진다.
                gamma = torch.sigmoid(score) * hist_mask.float() / self.L
            else:
                score = score.masked_fill(~hist_mask,
                                          torch.finfo(score.dtype).min)
                gamma = score.softmax(-1)
        else:
            gamma = hist_mask.float()
            gamma = gamma / gamma.sum(-1, keepdim=True).clamp(min=1e-6)
        c = (gamma.unsqueeze(-1) * e).sum(1)

        z = c if self.fusion in ("noquery", "interp") else torch.cat([c, q], -1)
        out = self.head(z).squeeze(-1)
        return (out, dict(alpha=alpha, beta=beta, gamma=gamma)) if return_attn \
            else out


# =============================================================
# 학습 래퍼 - fit / predict 규약을 지킨다
# =============================================================
class MRHANModel:
    name = "mrhan"

    def __init__(self, d_model=32, L=4, dropout=0.3, lr=1e-3, weight_decay=1e-2,
                 epochs=40, batch_size=64, patience=8, seed=0,
                 fusion="cross", pooling="attention", growth="resid",
                 compress="learned", n_bins=1, lag_embed=False,
                 use_past_yield=False, slot_stride=1, device=None,
                 verbose=True):
        self.d_model, self.L, self.dropout = d_model, L, dropout
        self.lr, self.weight_decay = lr, weight_decay
        self.epochs, self.batch_size, self.patience = epochs, batch_size, patience
        self.seed, self.fusion, self.pooling = seed, fusion, pooling
        self.growth, self.slot_stride, self.verbose = growth, slot_stride, verbose
        self.compress, self.n_bins = compress, n_bins
        self.lag_embed, self.use_past_yield = lag_embed, use_past_yield
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu"))

    # ---- 텐서 준비 ----
    def _tensors(self, split):
        hi = split.hist_idx[:, -self.L:]
        hm = split.hist_mask[:, -self.L:]
        Xh = split.X[hi]                                  # (n, L, N, T, C)
        Mh = split.mask[hi]
        if self.slot_stride > 1:
            Xh = Xh[:, :, :, ::self.slot_stride]
            Mh = Mh[:, :, :, ::self.slot_stride]
        g = split.Gr if self.growth == "resid" else split.G
        if self.use_past_yield:
            # 과거 수확 이력을 저빈도 관측에 합류시킨다. 주 1회 기록이므로
            # 저빈도 계층에 속하며, 예측 시점에 이미 관측된 값이다.
            yp = split.y_past[:, -(self.L - 1):] if self.L > 1                 else np.zeros((len(g), 0), np.float32)
            g = np.concatenate([g, yp], axis=1)
        # 보간 기반 비교군용: 과거 L개 상위 척도의 저빈도 관측.
        # 관측이 없는 주는 직전 관측을 이어 쓴다 (전방 채움 = 계단 보간).
        # 이력은 그 해 전체 배열에서 가져온다 (hist_idx 가 그 안을 가리킴)
        gs = split.Gr_all[hi] if self.growth == "resid" else split.G[hi]
        obs = split.g_mask_all[hi][:, :, 0]
        for j in range(1, gs.shape[1]):
            fill = ~obs[:, j]
            gs[fill, j] = gs[fill, j - 1]
            obs[fill, j] = obs[fill, j - 1]
        return (torch.from_numpy(np.ascontiguousarray(Xh)).float(),
                torch.from_numpy(np.ascontiguousarray(Mh)),
                torch.from_numpy(g).float(),
                torch.from_numpy(split.g_mask[:, 0].copy()),
                torch.from_numpy(hm),
                torch.from_numpy(np.ascontiguousarray(gs)).float(),
                torch.from_numpy(split.y).float())

    def _build(self, n_growth):
        torch.manual_seed(self.seed)
        return MRHAN(n_growth=n_growth, d_model=self.d_model, L=self.L,
                     dropout=self.dropout, fusion=self.fusion,
                     pooling=self.pooling, compress=self.compress,
                     n_bins=self.n_bins,
                     lag_embed=self.lag_embed).to(self.device)

    # ---- 학습 ----
    def fit(self, train, val=None):
        Xt, Mt, gt, ot, ht, gst, yt = self._tensors(train)
        self.model = self._build(gt.shape[1])
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr,
                                weight_decay=self.weight_decay)
        n = len(yt)
        rng = np.random.default_rng(self.seed)
        best, best_state, bad = np.inf, None, 0
        if val is not None:
            Xv, Mv, gv, ov, hv, gsv, yv = self._tensors(val)

        for ep in range(self.epochs):
            self.model.train()
            perm = rng.permutation(n)
            tot = 0.0
            for i in range(0, n, self.batch_size):
                b = perm[i:i + self.batch_size]
                opt.zero_grad()
                p = self.model(Xt[b].to(self.device), Mt[b].to(self.device),
                               gt[b].to(self.device), ot[b].to(self.device),
                               ht[b].to(self.device),
                               gst[b].to(self.device))
                loss = nn.functional.mse_loss(p, yt[b].to(self.device))
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                tot += loss.item() * len(b)
            if val is None:
                continue
            vp = self._infer(Xv, Mv, gv, ov, hv, gsv)
            vl = float(np.mean((vp - yv.numpy()) ** 2))
            if self.verbose and (ep % 5 == 0 or ep == self.epochs - 1):
                print(f"      epoch {ep:3d}   train {tot / n:.4f}   "
                      f"val RMSE {math.sqrt(vl):.4f}")
            if vl < best - 1e-5:
                best, bad = vl, 0
                best_state = {k: v.detach().clone()
                              for k, v in self.model.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    if self.verbose:
                        print(f"      조기 종료 (epoch {ep})")
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def _infer(self, X, M, g, o, h, gs, bs=256):
        self.model.eval()
        out = []
        for i in range(0, len(X), bs):
            out.append(self.model(X[i:i + bs].to(self.device),
                                  M[i:i + bs].to(self.device),
                                  g[i:i + bs].to(self.device),
                                  o[i:i + bs].to(self.device),
                                  h[i:i + bs].to(self.device),
                                  gs[i:i + bs].to(self.device)).cpu().numpy())
        return np.concatenate(out)

    def predict(self, split):
        X, M, g, o, h, gs, _ = self._tensors(split)
        return self._infer(X, M, g, o, h, gs).astype(np.float32)

    @torch.no_grad()
    def attention(self, split, bs=256):
        """세 층의 어텐션 가중치를 돌려준다 (논문 3장의 해석 경로).

        alpha  (n, L, N, T)  중간 척도 안에서 어느 시각이
        beta   (n, L, N)     상위 척도 안에서 어느 구간이
        gamma  (n, L)        몇 개 상위 척도 이전의 관측이

        균등에 가까우면 사실상 평균 풀링이라는 뜻이다.
        """
        X, M, g, o, h, gs, _ = self._tensors(split)
        self.model.eval()
        acc = {}
        for i in range(0, len(X), bs):
            _, w = self.model(X[i:i + bs].to(self.device),
                              M[i:i + bs].to(self.device),
                              g[i:i + bs].to(self.device),
                              o[i:i + bs].to(self.device),
                              h[i:i + bs].to(self.device),
                              gs[i:i + bs].to(self.device), return_attn=True)
            for k, v in w.items():
                if v is not None:
                    acc.setdefault(k, []).append(v.cpu().numpy())
        return {k: np.concatenate(v) for k, v in acc.items()}
