# -*- coding: utf-8 -*-
"""기준선과 선형 모델. numpy 만 쓰므로 서버 없이 돌아간다.

이 값들이 MR-HAN 이 넘어야 할 하한선이다.
"""
import numpy as np

from . import design as D


class Constant:
    """훈련 평균을 그대로 예측한다. 가장 낮은 기준선."""
    name = "constant"

    def fit(self, train, val=None):
        self.mu = float(train.y.mean())
        return self

    def predict(self, split):
        return np.full(len(split), self.mu, dtype=np.float32)


class Cohort:
    """같은 상대 주차에 있는 훈련 개체들의 평균.

    환경은 개체 간 공유되므로 환경만 쓰는 모델의 이론적 상한이다.
    단 같은 해 안에서만 유효하다 (연도 간 곡선 상관 r=0.05).
    """
    name = "cohort"

    def fit(self, train, val=None):
        self.mu = float(train.y.mean())
        self.table = {int(t): float(train.y[train.t_rel == t].mean())
                      for t in np.unique(train.t_rel)}
        return self

    def predict(self, split):
        return np.array([self.table.get(int(t), self.mu) for t in split.t_rel],
                        dtype=np.float32)


class Ridge:
    """능형회귀.

    interactions=True 면 모든 두 열의 곱을 추가한다. 조건부 결합을
    선형 모형으로 흉내 내는 용도이며, 교차 어텐션 없이 어디까지
    가능한지를 보여주는 참조점이다.

    standardize : "train" | "self"
        "train" 은 훈련 자료의 평균/표준편차를 검증·테스트에 그대로 쓴다.
        "self" 는 각 덩어리를 자기 통계로 표준화한다. 연도가 바뀌면 환경
        분포가 통째로 이동하는데(2019 는 온도가 약 -0.5σ), 그 이동을
        없애준다. 정답을 쓰지 않고 입력만 쓰므로 누수는 아니지만
        테스트 입력을 참조하는 전이적 정규화이므로 논문에 명시해야 한다.

    lam
        환경은 개체 간 공유되어 고유 시퀀스가 연도당 20개뿐이다. 규제가
        약하면 그 20개를 외우고 다른 해에서 무너진다. lam=10 에서는
        테스트 RMSE 1.244 였으나 lam=1000 에서 1.124 로 회복된다.
    """
    name = "ridge"

    def __init__(self, groups=("env", "growth_resid", "time"), lam=10.0,
                 interactions=False, standardize="train"):
        self.groups = tuple(groups)
        self.lam = float(lam)
        self.interactions = bool(interactions)
        assert standardize in ("train", "self")
        self.standardize = standardize

    def _design(self, split):
        A, names = D.build(split, self.groups)
        if self.interactions:
            k = A.shape[1]
            ix = [A[:, i] * A[:, j] for i in range(k) for j in range(i, k)]
            A = np.column_stack([A] + ix)
        return A

    def fit(self, train, val=None):
        A = self._design(train)
        self.mu, self.sd = A.mean(0), A.std(0) + 1e-9
        Z = np.column_stack([(A - self.mu) / self.sd, np.ones(len(A))])
        I = np.eye(Z.shape[1])
        I[-1, -1] = 0                       # 절편은 규제하지 않는다
        self.beta = np.linalg.solve(Z.T @ Z + self.lam * I, Z.T @ train.y)
        return self

    def predict(self, split):
        A = self._design(split)
        mu, sd = ((A.mean(0), A.std(0) + 1e-9) if self.standardize == "self"
                  else (self.mu, self.sd))
        Z = np.column_stack([(A - mu) / sd, np.ones(len(A))])
        return (Z @ self.beta).astype(np.float32)
