# -*- coding: utf-8 -*-
"""
공용 수치 유틸 - 특징 추출, 개체 단위 교차검증, 기준선
====================================================================
s2 검증, s3 데이터로더, analysis/ 가 모두 여기를 쓴다. 같은 계산을
두 곳에서 따로 구현하면 값이 어긋나므로 한 곳에 모은다.
"""
import warnings

import numpy as np

warnings.filterwarnings("ignore")
np.seterr(all="ignore")

ENV_NAMES = ["주평균온도", "주평균습도", "최저온도", "최고온도", "주야간차"]
GRO_NAMES = ["줄기신장", "줄기직경", "최고화방", "d신장", "d직경", "d화방"]


def env_features(X):
    """주간 환경 요약치 (ENV_NAMES 순서)"""
    night = np.concatenate([X[:, :, :24, 0], X[:, :, 72:, 0]], axis=2)
    return np.column_stack([
        np.nanmean(X[..., 0], (1, 2)),
        np.nanmean(X[..., 1], (1, 2)),
        np.nanmin(X[..., 0], (1, 2)),
        np.nanmax(X[..., 0], (1, 2)),
        np.nanmean(X[:, :, 24:72, 0], (1, 2)) - np.nanmean(night, (1, 2)),
    ])


def growth_features(G, plant, week):
    """생육 수준 3개 + 주당 변화율 3개 (GRO_NAMES 순서).

    변화율은 직전 '관측된' 시점과 비교하고 주 간격으로 나눈다. 관측이
    빠진 구간이 있어도 값이 튀지 않게 하기 위함이다. 관측이 없는 행과
    비교 대상이 없는 첫 관측은 NaN 으로 둔다 (s3 가 마스킹 처리).
    """
    lvl = G.astype(float)
    dlt = np.full_like(lvl, np.nan)
    for p in set(plant):
        m = np.where(plant == p)[0]
        o = m[np.argsort(week[m])]
        prev_i = None
        for i in o:
            if np.isnan(lvl[i]).any():
                continue
            if prev_i is not None:
                gap = float(week[i] - week[prev_i])
                if gap > 0:
                    dlt[i] = (lvl[i] - lvl[prev_i]) / gap
            prev_i = i
    return np.column_stack([lvl, dlt])


def z(A):
    return (A - A.mean(0)) / (A.std(0) + 1e-9)


def cross(A, B):
    """두 행렬의 모든 곱 항"""
    return np.column_stack([A[:, i] * B[:, j]
                            for i in range(A.shape[1]) for j in range(B.shape[1])])


def oof_predict(A, y, fold, lam=10.0):
    """개체 단위 폴드로 나눈 능형회귀 out-of-fold 예측.

    정규화 통계는 훈련 폴드에서만 계산한다 (누수 방지).
    """
    pred = np.full(len(y), np.nan)
    for f in np.unique(fold):
        te = fold == f
        tr = ~te
        mu, sd = A[tr].mean(0), A[tr].std(0) + 1e-9
        Atr = np.column_stack([(A[tr] - mu) / sd, np.ones(tr.sum())])
        Ate = np.column_stack([(A[te] - mu) / sd, np.ones(te.sum())])
        I = np.eye(Atr.shape[1])
        I[-1, -1] = 0                       # 절편은 규제하지 않는다
        pred[te] = Ate @ np.linalg.solve(Atr.T @ Atr + lam * I, Atr.T @ y[tr])
    return pred


def cohort_predict(y, fold, week):
    """나이브 기준선 - 같은 주차 다른 개체들의 평균.

    환경은 개체 간 공유되므로 환경만 쓰는 모델의 이론적 상한이기도 하다.
    결과표에 반드시 넣을 것. 이것을 넘지 못하면 저빈도 계층이 작동하지
    않은 것인데, R2 만 보면 그 실패가 드러나지 않는다.
    """
    pred = np.full(len(y), np.nan)
    for f in np.unique(fold):
        te = fold == f
        tr = ~te
        gm = y[tr].mean()
        mp = {w: y[tr & (week == w)].mean()
              for w in np.unique(week) if (tr & (week == w)).sum() > 0}
        pred[te] = [mp.get(w, gm) for w in week[te]]
    return pred


def residualize(g, week):
    """생육에서 주차로 설명되는 부분을 제거.

    최고화방은 주차로 R2=0.97 이 설명되어 사실상 시계다. 잔차를 쓰면
    '같은 시기 다른 개체보다 앞서 있는가'만 남는다.

    주의: 전체 데이터에 적용하면 누수다. 학습에서는 반드시 훈련 폴드
    안에서 계수를 적합할 것 (s3_data 의 책임).
    """
    w = z(week[:, None].astype(float))
    A = np.column_stack([w, w ** 2, np.ones(len(w))])
    return z(g - A @ np.linalg.lstsq(A, g, rcond=None)[0])


def r2(y, pred):
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def skill(y, pred, baseline):
    """기준선 대비 개선율. 0 이면 기준선과 동등."""
    return 1 - ((y - pred) ** 2).mean() / ((y - baseline) ** 2).mean()
