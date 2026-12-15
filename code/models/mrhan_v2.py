# -*- coding: utf-8 -*-
"""
MR-HAN v2 - 주기 안 선택 (확장본)
====================================================================
발표논문 구조의 교차 어텐션은 주 단위 질의 g_w 로 주 요약 L개 중 고르는
'지연 선택' 이었다. 같은 주기끼리의 선택이라 주기 통합이 아니었고, 절제
결과 평균·고정 가중과 구분되지 않았으며 1주 전 단독(L=1)에 졌다.

v2 는 질의가 들어오는 층을 한 단계 내린다.

    x_t --GRU--> h_t --어텐션 α--> d_i          관측 척도 (동일)
    d_i --GRU--> s_i                              중간 척도
    g_w --> q_w,   β_i = sigmoid(q_w^T s_i / sqrt(D)) / N     ← 질의가 여기
    e_w = Σ β_i s_i                               그 주의 날 N개에 가중
    c_w = e_w (L=1)  또는 주 요약 평균 (L>1)      상위 척도: 선택 없음
    [c_w ; q_w] --> ŷ

저빈도 관측 하나가 자기 주기 안의 고빈도 조각(날 7개)을 읽는다. 후보가
덮는 범위가 질의 주기와 같고, 해상도만 더 잘다.

mid_fusion
    "gate"     sigmoid 게이팅 (제안). 누적 목표라 정규화하지 않는다
    "softmax"  softmax 교차 어텐션. gate 와의 대조
    "content"  발표논문의 중간 어텐션 (질의 없음). 원 구조 L=1 과 동일
    "mean"     날 평균. 아무것도 고르지 않는 바닥값
    "uncond"   무조건 sigmoid 게이트. 질의 q_w 대신 학습되는 상수 벡터 u 로
               β_i = sigmoid(u^T s_i / sqrt(D)) / N.  헤드에는 q_w 가 그대로
               들어가므로, gate 와의 차이는 '게이트가 생육을 보는가' 뿐이다.
    "randmask" 무작위 날 제거. 학습 중 날마다 Bernoulli(keep_p) 로 남기고
               (β_i = b_i / N), 추론에서는 기댓값 keep_p / N 을 쓴다.
               드롭아웃과 같은 규약이다. keep_p 는 학습된 gate 의 β 평균에
               맞춘다 (기본 0.42).  gate 가 이것과 같으면 조건부 가중은
               고빈도를 임의로 솎는 것과 다르지 않다는 뜻이다.

판정은 RMSE 보다 β 의 질의 민감도를 먼저 본다. 질의를 섞었을 때 β 가
안 움직이면 성능이 좋아져도 '질의로 골랐다' 가 아니다. uncond 와
randmask 는 설계상 민감도가 0 이어야 한다.
"""
import math

import torch
import torch.nn as nn

from .mrhan import MRHAN, MRHANModel

MID_FUSIONS = ("gate", "softmax", "content", "mean", "uncond", "randmask")


class MRHANv2(MRHAN):
    def __init__(self, n_ch=2, n_growth=6, d_model=32, L=1, dropout=0.3,
                 pooling="attention", compress="learned", n_bins=1,
                 mid_fusion="gate", upper="mean", keep_p=0.42):
        # 상위 척도는 선택하지 않으므로 부모의 fusion 은 concat(균등)으로 둔다
        super().__init__(n_ch=n_ch, n_growth=n_growth, d_model=d_model, L=L,
                         dropout=dropout, fusion="concat", pooling=pooling,
                         compress=compress, n_bins=n_bins, lag_embed=False)
        assert mid_fusion in MID_FUSIONS, mid_fusion
        assert upper in ("mean", "last")
        assert 0.0 < keep_p <= 1.0
        self.mid_fusion, self.upper_mode = mid_fusion, upper
        self.keep_p = keep_p
        # 무조건 게이트의 상수 질의. q_w 와 같은 차원, 같은 스케일로 초기화
        self.uncond_ctx = nn.Parameter(torch.randn(d_model) * 0.1)

    def _mid_weights(self, s, q, L):
        """(B·L, N, D), (B, D) -> β (B·L, N).  중간 척도의 날 가중."""
        N = s.shape[1]
        D = self.d_model
        if self.mid_fusion == "mean":
            return torch.full(s.shape[:2], 1.0 / N, device=s.device)
        if self.mid_fusion == "randmask":
            if self.training:
                b = (torch.rand(s.shape[:2], device=s.device) < self.keep_p)
                return b.float() / N
            return torch.full(s.shape[:2], self.keep_p / N, device=s.device)
        if self.mid_fusion == "uncond":
            qq = self.uncond_ctx.expand(s.shape[0], -1)
        else:
            qq = q.repeat_interleave(L, dim=0)                # (B·L, D)
        score = (s @ qq.unsqueeze(-1)).squeeze(-1) / math.sqrt(D)
        if self.mid_fusion == "softmax":
            return score.softmax(-1)                          # 합이 1
        return torch.sigmoid(score) / N                       # 합이 가변

    def forward(self, X, obs_mask, g, g_obs, hist_mask, g_seq=None,
                return_attn=False):
        B, L, N, T, C = X.shape
        D = self.d_model
        q = torch.where(g_obs.unsqueeze(-1), self.query(g),
                        self.missing_q.expand(len(g), -1))

        # ---- 관측 척도: 부모와 동일 ----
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
        s, _ = self.mid_rnn(d)                                # (B·L, N, D)

        # ---- 중간 척도: 날에 가중 ----
        if self.mid_fusion == "content":
            e, beta = self.mid_pool(s)
        else:
            beta = self._mid_weights(s, q, L)
            e = (beta.unsqueeze(-1) * s).sum(1)
        e = self.to_upper(e).reshape(B, L, D)

        # ---- 상위 척도: 선택 없음 ----
        if self.upper_mode == "last" or L == 1:
            c = e[:, -1]
            gamma = torch.zeros(B, L, device=e.device)
            gamma[:, -1] = 1.0
        else:
            w = hist_mask.float()
            gamma = w / w.sum(-1, keepdim=True).clamp(min=1e-6)
            c = (gamma.unsqueeze(-1) * e).sum(1)

        out = self.head(torch.cat([c, q], -1)).squeeze(-1)
        if not return_attn:
            return out
        return out, dict(
            alpha=None if alpha is None else alpha.reshape(B, L, N, T),
            beta=beta.reshape(B, L, N), gamma=gamma)


class MRHANv2Model(MRHANModel):
    """fit / predict 규약은 부모 그대로. 기본 L=1 (1주 전 단독이 최선이었다)."""
    name = "mrhan_v2"

    def __init__(self, mid_fusion="gate", upper="mean", L=1, keep_p=0.42, **kw):
        super().__init__(L=L, **kw)
        self.mid_fusion, self.upper_mode = mid_fusion, upper
        self.keep_p = keep_p

    def _build(self, n_growth):
        torch.manual_seed(self.seed)
        return MRHANv2(n_growth=n_growth, d_model=self.d_model, L=self.L,
                       dropout=self.dropout, pooling=self.pooling,
                       compress=self.compress, n_bins=self.n_bins,
                       mid_fusion=self.mid_fusion, upper=self.upper_mode,
                       keep_p=self.keep_p).to(self.device)
