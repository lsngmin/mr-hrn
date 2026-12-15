# -*- coding: utf-8 -*-
"""
s3. 데이터로더
====================================================================
s1 이 만든 원자료를 학습에 바로 넣을 수 있는 형태로 바꾼다.

이 단계의 존재 이유는 하나다: 모든 변환을 훈련 폴드 안에서만 적합한다.
정규화 평균/표준편차, 생육 잔차화 계수가 전부 여기에 갇혀 있어야
뒤 단계에서 누수 실수가 나오지 않는다.

제공하는 것
  Split   한 덩어리의 입력과 정답 (train / val / test)
  Scaler  훈련 폴드에서 적합된 변환. val 과 test 에 그대로 적용된다
  folds() 개체 단위 5-fold,  test_split() 2019 홀드아웃

시간 축에 대하여
  절대 주차(ISO week)는 연도 간에 의미가 다르다. 2018 입력은 18~37주,
  2019 는 13~32주로 정식 시기가 다르기 때문이다. 따라서 모델 입력과
  잔차화에는 개체별 상대 주차 t_rel 을 쓴다. 절대 주차는 기록용으로만
  남긴다.
"""
from dataclasses import dataclass, field

import numpy as np

from . import config as C
from .features import growth_features


# =============================================================
# 자료 구조
# =============================================================
@dataclass
class Split:
    """한 덩어리의 입력과 정답.

    주의: X 와 mask 는 그 해 전체 샘플에 대한 배열이고, hist_idx 가 그
    안을 가리킨다. y / G / week / plant 만 이 덩어리의 샘플이다. 과거
    환경은 예측 시점에 이미 관측된 값이므로 분할 경계 너머의 이력을
    참조해도 누수가 아니며, 오히려 참조하지 않으면 경계 샘플이 부당하게
    불리해진다. 주차 홀드아웃에서 특히 중요하다.
    """
    X: np.ndarray        # (n_all, 7, 96, 2)  정규화됨, 결측은 0
    mask: np.ndarray     # (n_all, 7, 96)     True = 관측됨
    G: np.ndarray        # (n, 6)         생육 수준 3 + 주당 변화율 3, 정규화됨
    Gr: np.ndarray       # (n, 6)         시간 성분을 제거한 잔차
    g_mask: np.ndarray   # (n, 6)         True = 관측됨. 결측 자리는 0 으로 채움
    y: np.ndarray        # (n,)           누적 수확량 (kg, 원단위 유지)
    week: np.ndarray     # (n,)           절대 ISO 주차
    t_rel: np.ndarray    # (n,)           개체별 상대 주차
    plant: np.ndarray    # (n,)
    # 이력 인덱싱용 전체 배열. hist_idx 가 이 안을 가리킨다.
    Gr_all: np.ndarray = None     # (n_all, 6)
    g_mask_all: np.ndarray = None
    plant_all: np.ndarray = None  # (n_all,)  희소화가 개체 단위로 돌게
    week_all: np.ndarray = None
    y_past: np.ndarray = None     # (n, L-1) 과거 상위 척도의 수확량 (주 w 까지)
    y_past_mask: np.ndarray = None
    hist_idx: np.ndarray = None   # (n, L)  과거 L개 상위 척도의 행 번호
    hist_mask: np.ndarray = None  # (n, L)  True = 그 주가 실제로 존재
    name: str = ""

    def __len__(self):
        return len(self.y)

    def __repr__(self):
        return (f"Split({self.name} n={len(self)} "
                f"개체={len(set(self.plant))} "
                f"y={self.y.mean():.2f}+-{self.y.std():.2f}kg)")


@dataclass
class Scaler:
    """훈련 폴드에서만 적합되는 변환 묶음."""
    x_mean: np.ndarray = None      # (2,)  채널별
    x_std: np.ndarray = None
    g_mean: np.ndarray = None      # (6,)
    g_std: np.ndarray = None
    t_mean: float = 0.0
    t_std: float = 1.0
    beta: np.ndarray = None        # (3, 6)  생육 ~ [t, t^2, 1] 회귀 계수
    r_mean: np.ndarray = None      # (6,)  잔차 정규화
    r_std: np.ndarray = None
    fitted: bool = field(default=False)

    def fit(self, X, G, t_rel):
        v = ~np.isnan(X)
        self.x_mean = np.array([X[..., c][v[..., c]].mean() for c in range(2)])
        self.x_std = np.array([X[..., c][v[..., c]].std() + 1e-9
                               for c in range(2)])
        # 생육 통계와 회귀 계수는 관측된 행에서만 적합한다
        self.g_mean = np.nanmean(G, axis=0)
        self.g_std = np.nanstd(G, axis=0) + 1e-9
        self.t_mean, self.t_std = float(t_rel.mean()), float(t_rel.std() + 1e-9)

        t = (t_rel - self.t_mean) / self.t_std
        A = np.column_stack([t, t ** 2, np.ones(len(t))])
        gz = (G - self.g_mean) / self.g_std
        self.beta = np.zeros((3, gz.shape[1]))
        for j in range(gz.shape[1]):
            ok = ~np.isnan(gz[:, j])
            if ok.sum() > 3:
                self.beta[:, j] = np.linalg.lstsq(A[ok], gz[ok, j], rcond=None)[0]
        r = gz - A @ self.beta
        # 잔차를 자기 표준편차로 다시 나누지 않는다.
        # 최고화방은 시간으로 R2=0.97 이 설명되어 잔차 표준편차가 0.16 에
        # 불과한데, 이것으로 나누면 연도 간 수준 차이가 6배 증폭된다.
        # 2019 는 최고화방이 평균 4.6개 적어 -0.8σ 의 이동이 -5σ 로 커졌다.
        # 잔차를 원변수의 σ 단위로 두면 그 증폭이 사라지고 해석도 쉽다.
        self.r_mean, self.r_std = np.nanmean(r, axis=0), np.ones(r.shape[1])
        self.fitted = True
        return self

    def transform_x(self, X):
        # 두 채널의 결측 위치는 동일하다 (week_tensor 가 함께 채운다)
        mask = ~np.isnan(X[..., 0])
        Z = (X - self.x_mean) / self.x_std
        return np.nan_to_num(Z, nan=0.0).astype(np.float32), mask

    def transform_g(self, G, t_rel):
        """결측은 0(= 훈련 평균)으로 채우고 마스크를 따로 돌려준다."""
        gz = (G - self.g_mean) / self.g_std
        t = (t_rel - self.t_mean) / self.t_std
        A = np.column_stack([t, t ** 2, np.ones(len(t))])
        r = (gz - A @ self.beta - self.r_mean) / self.r_std
        m = ~np.isnan(gz)
        return (np.nan_to_num(gz, nan=0.0).astype(np.float32),
                np.nan_to_num(r, nan=0.0).astype(np.float32),
                m)


# =============================================================
# 조립
# =============================================================
def _relative_week(week, plant):
    """개체별 첫 관측을 0 으로 두는 상대 주차."""
    t = np.zeros(len(week), dtype=np.int16)
    for p in set(plant):
        m = plant == p
        t[m] = week[m] - week[m].min()
    return t


LOWFREQ_NAMES = ["줄기신장", "줄기직경", "최고화방",
                 "d신장", "d직경", "d화방",
                 "과거평균과중", "과거수확량"]


def _past_harvest(HX, W, P, n_back=4):
    """직전 n_back 주의 수확 파생값 평균. 주 w 는 제외한다.

    주 w 의 수확은 예측 시점에 관측되어 있으나, 안전하게 w-1 이하만
    쓴다. 평균 과중(무게/과실수)은 주차 효과를 제거한 개체 간 변동의
    11.6% 를 설명해 생육 3변수 합계(1.7%)의 7배다. 주 1회 기록이므로
    논문의 계층 정의(관측 주기만으로 구분)에 따라 저빈도 계층에 속한다.
    """
    pos = {(p, int(w)): i for i, (p, w) in enumerate(zip(P, W))}
    out = np.full((len(W), 2), np.nan, dtype=np.float32)
    for i, (p, w) in enumerate(zip(P, W)):
        fw, yk = [], []
        for back in range(1, n_back + 1):
            j = pos.get((p, int(w) - back))
            if j is not None and np.isfinite(HX[j, 3]):
                fw.append(HX[j, 3]); yk.append(HX[j, 0])
        if fw:
            out[i] = (np.mean(fw), np.mean(yk))
    return out


def _fruit_target(HX, W, P, K_max):
    """주 w+1..w+K 에 수확한 화방의 화방당 과실 수.  (n, K_max)

    HX 열: [yield_kg, n_truss, n_fruit, fruit_wt].  K 주의 과실 수 합을
    화방 수 합으로 나눈다. 그 K 주 중 수확 기록이 없는 주가 하나라도 있으면
    NaN (누적 무게 목표의 유효성 규칙과 같은 방향).
    """
    pos = {(p, int(w)): i for i, (p, w) in enumerate(zip(P, W))}
    out = np.full((len(W), K_max), np.nan, dtype=np.float32)
    for i, (p, w) in enumerate(zip(P, W)):
        nf = nt = 0.0
        for k in range(1, K_max + 1):
            j = pos.get((p, int(w) + k))
            if j is None or not np.isfinite(HX[j, 1]) or HX[j, 1] <= 0:
                break
            nf += HX[j, 2]
            nt += HX[j, 1]
            out[i, k - 1] = nf / nt
    return out


def _raw(split):
    C.require_dataset()
    d = np.load(C.DATASET_NPZ, allow_pickle=True)
    X = d[f"X_{split}"]
    W = d[f"week_{split}"].astype(int)
    P = d[f"plant_{split}"]
    G = growth_features(d[f"G_{split}"], P, W)
    if C.LOWFREQ_HARVEST:
        G = np.column_stack([G, _past_harvest(d[f"harvest_{split}"], W, P)])
    if C.TARGET == "fruits":
        Y = _fruit_target(d[f"harvest_{split}"], W, P, C.K_MAX)
    elif C.TARGET == "yield":
        Y = d[f"Y_{split}"]
    else:
        raise ValueError(f"MRHAN_TARGET: yield | fruits (got {C.TARGET})")
    F = d["fold_train"] if split == "train" else np.zeros(len(X), np.int8)
    return X, G, Y, W, P, F, _relative_week(W, P)


def history(week, plant, L):
    """교차 어텐션이 참조할 과거 L개 상위 척도의 행 번호.

    j = L-1 이 현재 주이고 j = 0 이 가장 오래된 주다. 그 주가 이 덩어리에
    없으면 자기 자신을 가리키고 마스크를 False 로 둔다. 폴드를 개체 단위로
    나누므로 한 개체의 모든 주는 같은 덩어리 안에 있다.
    """
    pos = {(p, int(w)): i for i, (p, w) in enumerate(zip(plant, week))}
    idx = np.zeros((len(week), L), dtype=np.int64)
    msk = np.zeros((len(week), L), dtype=bool)
    for i, (p, w) in enumerate(zip(plant, week)):
        for j in range(L):
            k = pos.get((p, int(w) - (L - 1 - j)))
            idx[i, j] = i if k is None else k
            msk[i, j] = k is not None
    return idx, msk


def past_yield(Y1, hist_idx, hist_mask):
    """과거 상위 척도의 주간 수확량. 저빈도 관측이며 개체마다 다르다.

    Y1[i] 는 그 행의 주 w_i 의 '다음 주' 수확량이다. 따라서 이력 슬롯
    j = L-1 (현재 주 w) 의 Y1 은 y_{w+1} 로 타깃 구간에 들어간다.
    그 슬롯을 빼고 j = 0..L-2 만 쓴다. 남는 값은 y_{w-L+2}..y_w 로
    모두 주 w 이하이므로 예측 시점에 관측되어 있다.
    """
    idx, msk = hist_idx[:, :-1], hist_mask[:, :-1]
    return Y1[idx].astype(np.float32), msk.copy()


def _make(sc, X, G, Y, W, P, T, sel, K, name, L=4):
    # X 와 이력은 그 해 전체에 대해 만든다. 분할은 y 쪽에만 적용된다.
    Xz, mask = sc.transform_x(X)
    Gz_all, Gr_all, gm_all = sc.transform_g(G, T)
    hi_all, hm_all = history(W, P, L)
    hi, hm = hi_all[sel], hm_all[sel]
    Gz, Gr, gm = Gz_all[sel], Gr_all[sel], gm_all[sel]
    yp, ypm = past_yield(Y[:, 0], hi, hm)
    yp = np.where(ypm[..., None] if yp.ndim == 3 else ypm, yp, 0.0)
    return Split(X=Xz, mask=mask, G=Gz, Gr=Gr, g_mask=gm,
                 Gr_all=Gr_all, g_mask_all=gm_all,
                 plant_all=P, week_all=W,
                 y=Y[sel, K - 1].astype(np.float32),
                 week=W[sel], t_rel=T[sel], plant=P[sel],
                 y_past=yp, y_past_mask=ypm,
                 hist_idx=hi, hist_mask=hm, name=name)


def thin(split, rate, seed=0):
    """저빈도 관측을 rate 비율만 남기고 나머지를 결측으로 돌린다.

    논문의 동기가 '설비마다 측정 주기가 다르다' 이므로, 저빈도 관측이
    드문 조건에서 각 방법이 얼마나 견디는지가 주장의 핵심이다. 집계와
    보간은 없는 값을 만들어 채워야 하고, 제안 구조는 마스킹으로 넘어간다.

    개체마다 따로, 주차 순서대로 일정 간격을 두고 남긴다. 실제 현장에서
    조사 주기가 바뀌면 그 개체의 기록이 고르게 성글어지지 무작위로
    빠지지 않는다. 개체마다 최소 한 번은 남겨 전부 결측인 개체가 생기지
    않게 한다. 시작 위치만 개체별로 흔들어 모든 개체가 같은 주에 몰리지
    않게 한다.
    """
    import copy
    if rate >= 1.0:
        return split
    out = copy.copy(split)
    obs = split.g_mask_all[:, 0]
    keep = np.zeros(len(obs), dtype=bool)
    rng = np.random.default_rng(seed)
    step = max(1, int(round(1.0 / rate)))
    for p in set(split.plant_all.tolist()):
        idx = np.where(obs & (split.plant_all == p))[0]
        if len(idx) == 0:
            continue
        idx = idx[np.argsort(split.week_all[idx])]
        keep[idx[rng.integers(step) % max(len(idx), 1)::step]] = True
        if not keep[idx].any():                 # 최소 한 번은 남긴다
            keep[idx[0]] = True

    gm = split.g_mask_all.copy()
    gm[~keep] = False
    gr = np.where(gm, split.Gr_all, 0.0)
    own = split.hist_idx[:, -1]                 # 각 샘플의 현재 주 행 번호
    out.g_mask_all, out.Gr_all = gm, gr
    out.g_mask, out.Gr = gm[own], gr[own]
    out.G = np.where(gm[own], split.G, 0.0)
    return out


def folds(K=None, L=4, by="plant", buffer=False):
    """2018 을 5-fold 로 나눈다. 변환은 각 훈련 폴드에서만 적합.

    buffer=True (by="week" 에서만 의미)
                시험 블록 [a, b] 와 입력·예측 구간이 겹치는 훈련 표본을 뺀다.
                표본 w 의 입력은 w-L+1..w, 예측은 w+1..w+K 이므로
                w >= a-K (예측이 블록에 닿음) 또는 w <= b+L-1 (입력이 블록에
                닿음) 인 훈련 표본을 제외한다. 즉 블록 앞 K주, 뒤 L-1주가 빠진다.
                버퍼 없이는 경계 근처 훈련 표본의 목표 구간이 시험 블록의
                수확을 포함해 "처음 보는 시기" 가 온전히 성립하지 않는다.

    by="plant"  개체 단위. 처음 보는 포기를 맞히는가.
                20개 주차가 훈련과 검증에 모두 들어가므로, 시기별 평균을
                외운 모델도 높은 점수를 받는다.
    by="week"   주차 단위(연속 블록). 처음 보는 시기를 맞히는가.
                암기 경로가 막힌다. 인접 주는 서로 닮았으므로 무작위가
                아니라 연속 블록으로 나눈다.

    반환: [(fold_idx, train Split, val Split, Scaler), ...]
    """
    K = K or C.K_PRIMARY
    X, G, Y, W, P, F, T = _raw("train")
    valid = ~np.isnan(Y[:, K - 1])
    if by == "week":
        uw = np.array(sorted(set(W.tolist())))
        blocks = np.array_split(uw, C.N_FOLDS)          # 연속 블록
        F = np.zeros(len(W), dtype=np.int8)
        for i, b in enumerate(blocks):
            F[np.isin(W, b)] = i
    elif by != "plant":
        raise ValueError(f"by 는 'plant' 또는 'week' (받은 값: {by})")
    out = []
    for i in range(C.N_FOLDS):
        tr = valid & (F != i)
        va = valid & (F == i)
        if by == "week" and buffer:
            a, b = int(blocks[i].min()), int(blocks[i].max())
            tr &= ~((W >= a - K) & (W <= b + L - 1))
        sc = Scaler().fit(X[tr], G[tr], T[tr])
        out.append((i,
                    _make(sc, X, G, Y, W, P, T, tr, K, f"train f{i}", L),
                    _make(sc, X, G, Y, W, P, T, va, K, f"val f{i}", L),
                    sc))
    return out


def test_split(K=None, L=4):
    """2018 전체로 적합한 변환을 2019 에 적용한다.

    반환: (2018 전체 Split, 2019 Split, Scaler)
    """
    K = K or C.K_PRIMARY
    Xa, Ga, Ya, Wa, Pa, _, Ta = _raw("train")
    tr = ~np.isnan(Ya[:, K - 1])
    sc = Scaler().fit(Xa[tr], Ga[tr], Ta[tr])
    full = _make(sc, Xa, Ga, Ya, Wa, Pa, Ta, tr, K, "train all", L)

    Xb, Gb, Yb, Wb, Pb, _, Tb = _raw("test")
    te = ~np.isnan(Yb[:, K - 1])
    return full, _make(sc, Xb, Gb, Yb, Wb, Pb, Tb, te, K, "test", L), sc


def cohort_baseline(train, target):
    """같은 상대 주차에 있는 훈련 개체들의 평균.

    환경은 개체 간 공유되므로, 이것이 환경만 쓰는 모델의 이론적 상한이다.
    단 같은 해 안에서만 유효하다. 아래 baselines() 주석 참고.
    """
    gm = train.y.mean()
    mp = {t: train.y[train.t_rel == t].mean() for t in np.unique(train.t_rel)}
    return np.array([mp.get(t, gm) for t in target.t_rel], dtype=np.float32)


def constant_baseline(train, target):
    """훈련 전체 평균을 그대로 예측한다."""
    return np.full(len(target), train.y.mean(), dtype=np.float32)


def baselines(train, target):
    """나이브 기준선 묶음. 결과표에 반드시 함께 넣을 것.

    두 개를 모두 보고해야 하는 이유
      같은 해 안(교차검증)에서는 상대 주차 코호트가 상수보다 훨씬 강하다.
      그러나 연도를 건너뛰면(2019 홀드아웃) 코호트가 상수보다 오히려
      나빠진다. 2018 과 2019 의 상대 주차별 수확 곡선 상관이 r = 0.05 에
      불과하기 때문이다 (첫 수확 기준으로 정렬해도 r = 0.11).
      계절 리듬이 해마다 달라 전이되지 않는다.

      따라서 모델이 넘어야 할 기준은 '그 구간에서 더 강한 쪽'이다.
      2019 에서는 상수가 기준이 되며, 이는 시간 축 정보가 연도 간에는
      쓸모없다는 뜻이므로 홀드아웃이 그만큼 엄격한 시험이 된다.
    """
    return {
        "상수": constant_baseline(train, target),
        "코호트": cohort_baseline(train, target),
    }


# =============================================================
# 자체 점검
# =============================================================
def run(K=None):
    K = K or C.K_PRIMARY
    print(f"예측 지평 K={K}\n")
    fs = folds(K)

    print("=" * 74)
    print("1. 폴드 구성")
    print("=" * 74)
    for i, tr, va, sc in fs:
        assert not (set(tr.plant) & set(va.plant)), "폴드 간 개체 누수"
        print(f"  fold {i}   train {len(tr):5d} / 개체 {len(set(tr.plant)):3d}"
              f"    val {len(va):4d} / 개체 {len(set(va.plant)):3d}")

    print()
    print("=" * 74)
    print("2. 누수 점검 - 변환이 훈련 폴드에서만 적합되었는가")
    print("=" * 74)
    i, tr, va, sc = fs[0]
    print(f"  훈련 X  평균 {tr.X.mean():+.4f}  표준편차 {tr.X.std():.4f}"
          f"   (0, 1 에 근접해야 정상)")
    print(f"  검증 X  평균 {va.X.mean():+.4f}  표준편차 {va.X.std():.4f}"
          f"   (정확히 0, 1 이면 누수)")
    print(f"  훈련 G  평균 {tr.G.mean():+.4f}     검증 G  평균 {va.G.mean():+.4f}")
    print(f"  훈련 잔차 평균 {tr.Gr.mean():+.4f}   검증 잔차 평균 {va.Gr.mean():+.4f}")
    assert abs(va.X.mean()) > 1e-6 or abs(va.G.mean()) > 1e-6, \
        "검증 폴드 통계가 정확히 0 - 전체 데이터로 적합했을 가능성"
    print("  통과 - 검증 폴드는 자기 통계로 정규화되지 않았다")

    print()
    print("=" * 74)
    print("3. 결측 처리")
    print("=" * 74)
    print(f"  관측 비율   훈련 {tr.mask.mean() * 100:.2f}%   "
          f"검증 {va.mask.mean() * 100:.2f}%")
    print(f"  X 에 NaN 없음   "
          f"{bool(np.isfinite(tr.X).all() and np.isfinite(va.X).all())}")

    print()
    print("=" * 74)
    print("4. 시간 축 - 절대 주차 대신 상대 주차를 쓰는 이유")
    print("=" * 74)
    full, te, _ = test_split(K)
    print(f"  2018   절대 주차 {full.week.min()}~{full.week.max()}   "
          f"상대 주차 {full.t_rel.min()}~{full.t_rel.max()}")
    print(f"  2019   절대 주차 {te.week.min()}~{te.week.max()}   "
          f"상대 주차 {te.t_rel.min()}~{te.t_rel.max()}")
    print("  -> 절대 주차는 연도 간 겹침이 부분적이라 전이가 안 된다")

    print()
    print("=" * 74)
    print("5. 나이브 기준선 (이후 모든 결과표에 들어가야 함)")
    print("=" * 74)
    rmse = lambda a, b: float(np.sqrt(((a - b) ** 2).mean()))    # noqa: E731
    acc = {k: [0.0, 0] for k in ("상수", "코호트")}
    for i, tr_, va_, _ in fs:
        bs = baselines(tr_, va_)
        for k, b in bs.items():
            acc[k][0] += ((va_.y - b) ** 2).sum()
            acc[k][1] += len(va_)
        print(f"  fold {i}   상수 {rmse(va_.y, bs['상수']):.4f}   "
              f"코호트 {rmse(va_.y, bs['코호트']):.4f} kg")
    print("  " + "-" * 52)
    for k, (se, n) in acc.items():
        print(f"  검증 전체  {k:4s}  RMSE {np.sqrt(se / n):.4f} kg")

    bt = baselines(full, te)
    print()
    for k, b in bt.items():
        print(f"  test       {k:4s}  RMSE {rmse(te.y, b):.4f} kg   n={len(te)}")

    # 연도 간 계절 곡선이 전이되는가
    common = sorted(set(full.t_rel.tolist()) & set(te.t_rel.tolist()))
    ca = np.array([full.y[full.t_rel == t].mean() for t in common])
    cb = np.array([te.y[te.t_rel == t].mean() for t in common])
    print(f"\n  연도 간 상대주차 곡선 상관  r = {np.corrcoef(ca, cb)[0, 1]:+.3f}"
          f"   (겹치는 구간 {len(common)}개)")
    print("  -> 계절 리듬이 해마다 달라 전이되지 않는다. 2019 에서는 코호트가")
    print("     상수보다 나쁘므로, 홀드아웃의 기준선은 상수를 쓴다.")

    print()
    print("=" * 74)
    print("6. 요약")
    print("=" * 74)
    print(f"  {fs[0][1]}")
    print(f"  {fs[0][2]}")
    print(f"  {te}")
    print(f"  X {tr.X.shape}   mask {tr.mask.shape}   G {tr.G.shape}")
