# -*- coding: utf-8 -*-
"""모델 모음.

공통 규약 - 모든 모델은 아래 두 메서드만 가지면 된다.

    fit(train_split, val_split=None) -> self
    predict(split) -> np.ndarray  (n,)

s4_train 은 이 규약만 보고 학습을 돌리므로, 신경망이든 선형이든
같은 자리에 끼울 수 있다.
"""
from .registry import build, available          # noqa: F401
