# -*- coding: utf-8 -*-
"""모델 이름 -> 객체.

신경망 계열은 torch 가 있어야 하므로 늦게 불러온다. torch 가 없는
환경에서도 선형 기준선은 그대로 돌아가야 하기 때문이다.
"""
from .linear import Constant, Cohort, Ridge

_NUMPY = {
    "constant": Constant,
    "cohort": Cohort,
    "ridge": Ridge,
}

# torch 가 필요한 모델. 절제 변형은 fusion / pooling 인자로 지정한다.
_TORCH = {"mrhan", "mrhan_v2", "flat"}


def available():
    return sorted(_NUMPY) + sorted(_TORCH)


def build(name, **params):
    if name in _NUMPY:
        return _NUMPY[name](**params)
    if name in _TORCH:
        try:
            from .mrhan import MRHANModel
            from .mrhan_v2 import MRHANv2Model
            from .baselines import FlatModel
        except ImportError as e:
            raise NotImplementedError(
                f"'{name}' 은 torch 가 필요합니다 ({e}).\n"
                "이 PC 에서는 conda 환경 'agc' 에 torch 2.6.0 이 있습니다.\n"
                "  ~/miniconda3/envs/agc/python.exe run_pipeline.py --only s4 ...\n"
                f"torch 없이 쓸 수 있는 모델: {', '.join(sorted(_NUMPY))}"
            ) from e
        cls = {"mrhan": MRHANModel, "mrhan_v2": MRHANv2Model,
               "flat": FlatModel}[name]
        return cls(**params)
    raise KeyError(f"모르는 모델: {name}   (가능: {', '.join(available())})")
