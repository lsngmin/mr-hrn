# -*- coding: utf-8 -*-
"""
s2. 무결성 검증
====================================================================
s1 이 만든 데이터셋이 학습에 쓸 수 있는 상태인지 확인하고, 선형
기준선 성능을 기록한다. 기준선은 이후 단계에서 MR-HAN 이 넘어야 할
하한선이자, 저빈도 계층이 실제로 작동했는지 판별하는 근거다.
"""
import warnings

import numpy as np

from . import config as C
from .features import (env_features, growth_features, z, cross,
                       oof_predict, cohort_predict, residualize, r2, skill)

warnings.filterwarnings("ignore")
np.seterr(all="ignore")


def _checks(d):
    X, G, Y = d["X_train"], d["G_train"], d["Y_train"]
    W, P, F = d["week_train"], d["plant_train"], d["fold_train"]
    GM = d["Gmask_train"]

    print("=" * 74)
    print("1. 무결성")
    print("=" * 74)
    bad = sum(int((Y[m, k + 1] < Y[m, k] - 1e-5).sum())
              for k in range(Y.shape[1] - 1)
              for m in [~np.isnan(Y[:, k]) & ~np.isnan(Y[:, k + 1])])
    rev = int((np.diff((~np.isnan(Y)).astype(int), axis=1) > 0).sum())
    ok = lambda c: "통과" if c else "실패"                        # noqa: E731
    print(f"  누적 단조성 Y_K <= Y_(K+1)      {ok(bad == 0 and rev == 0)}"
          f"   (위반 {bad}, 유효성 역전 {rev})")
    print(f"  음수 타깃 없음                  {ok(np.nanmin(Y) >= 0)}")
    print(f"  생육 관측 행에 NaN 없음          {ok(np.isfinite(G[GM]).all())}")
    print(f"  생육 관측 비율                  {GM.mean() * 100:.1f}%  "
          f"(결측 {int((~GM).sum()):,}행은 마스킹)")
    print(f"  (개체,주) 중복 없음             "
          f"{ok(len(set(zip(P.tolist(), W.tolist()))) == len(P))}")
    print(f"  개체가 한 폴드에만 속함          "
          f"{ok(all(len(set(F[P == p])) == 1 for p in set(P)))}")
    print(f"  train/test 개체 겹침 없음        "
          f"{ok(not (set(P) & set(d['plant_test'])))}")
    t = X[..., 0][~np.isnan(X[..., 0])]
    h = X[..., 1][~np.isnan(X[..., 1])]
    print(f"  온도 {t.min():.1f}~{t.max():.1f}C   습도 {h.min():.1f}~{h.max():.1f}%")
    print(f"  줄기신장 {np.nanmin(G[:, 0]):.1f}~{np.nanmax(G[:, 0]):.1f}cm   "
          f"줄기직경 {np.nanmin(G[:, 1]):.1f}~{np.nanmax(G[:, 1]):.1f}mm   "
          f"최고화방 {np.nanmin(G[:, 2]):.0f}~{np.nanmax(G[:, 2]):.0f}")
    return (bad == 0 and rev == 0 and np.nanmin(Y) >= 0
            and np.isfinite(G[GM]).all())


def _baseline(d):
    """선형 기준선 - K 별 성능. analysis/ 와 같은 방식으로 계산한다."""
    # 기준선은 생육이 관측된 행에서만 계산한다 (설계 근거 분석과 동일 조건)
    GM = d["Gmask_train"]
    X, G, Y = d["X_train"][GM], d["G_train"][GM], d["Y_train"][GM]
    W, P, F = d["week_train"][GM], d["plant_train"][GM], d["fold_train"][GM]
    ENV, GRO = env_features(X), growth_features(G, P, W)
    GRO = np.nan_to_num(GRO, nan=0.0)

    print()
    print("=" * 74)
    print("2. 선형 기준선 (개체 단위 5-fold OOF) - MR-HAN 이 넘어야 할 하한선")
    print("=" * 74)
    print(f"  {'K':>2s} {'n':>6s} | {'환경만R2':>9s} {'전체R2':>8s} | "
          f"{'나이브대비':>10s} {'생육증분':>9s}")
    for k in range(C.K_MAX):
        y = Y[:, k]
        m = ~np.isnan(y) & np.isfinite(ENV).all(1)
        e, g, yy, f, w = z(ENV[m]), z(GRO[m]), y[m], F[m], W[m]
        wz = z(w[:, None].astype(float))
        w2 = np.column_stack([wz, wz ** 2])
        gr = residualize(g, w)
        ctrl = np.column_stack([e, cross(e, e), w2, cross(e, w2)])
        p_env = oof_predict(e, yy, f)
        p_ctrl = oof_predict(ctrl, yy, f)
        p_full = oof_predict(np.column_stack([ctrl, gr, cross(e, gr)]), yy, f)
        nv = cohort_predict(yy, f, w)
        incr = (((yy - p_ctrl) ** 2).mean() - ((yy - p_full) ** 2).mean()) \
            / ((yy - nv) ** 2).mean()
        mark = "  <- 주 설정" if k + 1 == C.K_PRIMARY else ""
        print(f"  {k + 1:>2d} {int(m.sum()):6d} | {r2(yy, p_env):+9.3f} "
              f"{r2(yy, p_full):+8.3f} | {skill(yy, p_full, nv):+10.3f} "
              f"{incr:+9.3f}{mark}")
    print()
    print("  나이브 = 주차 코호트 평균. 이것을 넘지 못하면 저빈도 계층이")
    print("  작동하지 않은 것이며, R2 만 보면 그 실패가 드러나지 않는다.")


def run(baseline=True):
    C.require_dataset()
    d = np.load(C.DATASET_NPZ, allow_pickle=True)
    passed = _checks(d)
    if baseline:
        _baseline(d)
    if not passed:
        raise SystemExit("무결성 검사 실패 - 다음 단계로 진행하지 않는다")
