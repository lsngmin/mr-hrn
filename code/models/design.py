# -*- coding: utf-8 -*-
"""Split -> 설계행렬.

어떤 정보를 모델에 줄지 config 의 groups 목록으로 지정한다. 결측
마스크를 반영해 요약치를 계산하므로, s3 가 0 으로 채운 값이 평균을
끌어내리지 않는다.

pipeline/features.py 와 이름이 비슷하지만 역할이 다르다. 저쪽은 원자료
배열을 받아 분석과 기준선에 쓰는 요약치를 만들고, 여기는 Split 을 받아
모델이 먹을 행렬을 만든다. 환경 요약치의 구성도 다르다 - 저쪽은
주야간차를 하나로, 여기는 주간과 야간을 따로 둔다.
"""
import numpy as np

# 사용 가능한 특징 묶음
GROUPS = ("env", "growth", "growth_resid", "growth_mask", "time")

ENV_COLS = ["온도평균", "온도최저", "온도최고", "온도주간", "온도야간",
            "습도평균", "습도최저"]
GRO_COLS = ["줄기신장", "줄기직경", "최고화방", "d신장", "d직경", "d화방"]
TIME_COLS = ["t", "t^2"]
MASK_COLS = ["관측여부"]


def _masked(X, mask, fn, axis=(1, 2)):
    """마스크를 반영한 요약. 관측이 없는 칸은 계산에서 뺀다."""
    Z = np.where(mask[..., None], X, np.nan)
    return fn(Z, axis=axis)


def env_summary(split):
    """주간 환경 요약치 (7개). X 는 이미 정규화되어 있다."""
    X, m = split.X, split.mask
    day = np.where(m[:, :, 24:72, None], X[:, :, 24:72, :], np.nan)
    night_x = np.concatenate([X[:, :, :24, :], X[:, :, 72:, :]], axis=2)
    night_m = np.concatenate([m[:, :, :24], m[:, :, 72:]], axis=2)
    night = np.where(night_m[..., None], night_x, np.nan)
    with np.errstate(all="ignore"):
        return np.column_stack([
            _masked(X, m, np.nanmean)[:, 0],
            _masked(X, m, np.nanmin)[:, 0],
            _masked(X, m, np.nanmax)[:, 0],
            np.nanmean(day, axis=(1, 2))[:, 0],
            np.nanmean(night, axis=(1, 2))[:, 0],
            _masked(X, m, np.nanmean)[:, 1],
            _masked(X, m, np.nanmin)[:, 1],
        ])


def build(split, groups):
    """설계행렬과 열 이름을 만든다."""
    cols, names = [], []
    for g in groups:
        if g == "env":
            cols.append(env_summary(split)); names += ENV_COLS
        elif g == "growth":
            cols.append(split.G); names += GRO_COLS
        elif g == "growth_resid":
            cols.append(split.Gr); names += [f"{c}_잔차" for c in GRO_COLS]
        elif g == "growth_mask":
            # 생육이 관측된 행인지. 결측 자리는 훈련 평균(0)으로 채워져
            # 있으므로, 모델이 '평균으로 채운 값'과 '진짜 평균'을 구별할
            # 수 있게 해준다.
            cols.append(split.g_mask[:, :1].astype(float)); names += MASK_COLS
        elif g == "time":
            t = split.t_rel.astype(float)[:, None]
            cols.append(np.column_stack([t, t ** 2])); names += TIME_COLS
        else:
            raise ValueError(f"알 수 없는 특징 묶음: {g}  (가능: {GROUPS})")
    A = np.column_stack(cols).astype(np.float64)
    return np.nan_to_num(A, nan=0.0), names
