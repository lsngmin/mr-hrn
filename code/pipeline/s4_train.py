# -*- coding: utf-8 -*-
"""
s4. 학습
====================================================================
config 하나를 받아 개체 단위 5-fold 로 학습하고, 마지막에 2018 전체로
다시 학습해 2019 를 예측한다. 예측값과 지표를 results/ 에 남기며,
최종 보고는 s5 가 맡는다.

    python run_pipeline.py --only s4 --exp ridge_full
    python run_pipeline.py --only s4 --exp all         # experiments/ 전부

모델은 models/registry 에서 이름으로 꺼낸다. fit / predict 두 메서드만
지키면 선형이든 신경망이든 같은 자리에 들어간다.

평가 기준
  주 지표는 RMSE / MAE / R2 와 기존 방식 대비 상대 개선이다.
  나이브 기준선(상수, 코호트)은 지표로 함께 저장하되 성능 기준으로는
  쓰지 않는다. 나이브의 강도는 데이터의 분산 구조에 좌우되어 데이터셋과
  구간마다 달라지며, 실제로 이 데이터의 2019 홀드아웃에서는 mTAN 을
  포함한 기존 방법이 모두 상수 예측을 넘지 못한다. 그것은 방법의 결함이
  아니라 데이터의 신호 한계를 뜻한다.

주의
  검증 점수는 부풀려져 있다. 폴드를 개체로 나누므로 20개 주차가 훈련과
  검증에 모두 들어가고, 시기별 평균을 외운 모델도 높은 점수를 받는다.
  실제 일반화는 2019 홀드아웃으로 판단할 것.
"""
import json
import time

import numpy as np

from . import config as C
from . import s3_data as s3

import sys
sys.path.insert(0, str(C.CODE_DIR))
from models import build as build_model          # noqa: E402


EXPERIMENT_DIR = C.CODE_DIR / "experiments"


# =============================================================
# 실험 정의
# =============================================================
def load_experiment(name):
    """experiments/<name>.json 하나가 실험 하나다.

    model   models/registry 에서 꺼낼 이름
    params  그 모델 생성자에 그대로 넘어간다
    note    왜 이 실험을 하는지. 결과에 함께 저장된다
    """
    p = EXPERIMENT_DIR / f"{name}.json"
    if not p.exists():
        have = sorted(x.stem for x in EXPERIMENT_DIR.glob("*.json"))
        raise FileNotFoundError(
            f"실험 정의를 찾을 수 없습니다: {p}\n있는 실험: {', '.join(have)}")
    cfg = json.loads(p.read_text(encoding="utf-8"))
    cfg.setdefault("name", name)
    cfg.setdefault("K", C.K_PRIMARY)
    cfg.setdefault("params", {})
    return cfg


def all_experiments():
    return sorted(x.stem for x in EXPERIMENT_DIR.glob("*.json"))


# =============================================================
# 지표
# =============================================================
def metrics(y, pred, base):
    """RMSE / MAE / R2 와 기준선 대비 개선율."""
    se = float(np.mean((y - pred) ** 2))
    out = {
        "rmse": float(np.sqrt(se)),
        "mae": float(np.mean(np.abs(y - pred))),
        "r2": float(1 - se / np.mean((y - y.mean()) ** 2)),
        "n": int(len(y)),
    }
    # 나이브 대비는 데이터 특성 진단용으로만 저장한다 (성능 기준 아님)
    for k, b in base.items():
        out[f"진단_{k}대비"] = float(1 - se / np.mean((y - b) ** 2))
    return out


# =============================================================
# 실행
# =============================================================
def train_one(cfg, verbose=True):
    K = cfg["K"]
    name = cfg["name"]
    L = cfg["params"].get("L", 4)
    t0 = time.time()

    # ---- 교차검증 ----
    yv, pv, foldv = [], [], []
    for i, tr, va, _ in s3.folds(K, L):
        m = build_model(cfg["model"], **cfg["params"]).fit(tr, va)
        p = m.predict(va)
        yv.append(va.y); pv.append(p); foldv.append(np.full(len(va), i))
        if verbose:
            r = metrics(va.y, p, s3.baselines(tr, va))
            print(f"    fold {i}   RMSE {r['rmse']:.4f}   MAE {r['mae']:.4f}")
    yv = np.concatenate(yv); pv = np.concatenate(pv)
    foldv = np.concatenate(foldv)

    # 검증 전체 기준선은 폴드별 기준선을 이어 붙여 만든다
    bv = {k: [] for k in ("상수", "코호트")}
    for i, tr, va, _ in s3.folds(K, L):
        for k, b in s3.baselines(tr, va).items():
            bv[k].append(b)
    bv = {k: np.concatenate(v) for k, v in bv.items()}

    # ---- 홀드아웃 ----
    full, te, _ = s3.test_split(K, L)
    m = build_model(cfg["model"], **cfg["params"]).fit(full)
    pt = m.predict(te)
    bt = s3.baselines(full, te)

    res = {
        "experiment": cfg,
        "val": metrics(yv, pv, bv),
        "test": metrics(te.y, pt, bt),
        "baseline_val": {k: metrics(yv, b, bv)["rmse"] for k, b in bv.items()},
        "baseline_test": {k: metrics(te.y, b, bt)["rmse"] for k, b in bt.items()},
        "seconds": round(time.time() - t0, 2),
    }

    out = C.RESULTS_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "predictions.npz",
                        val_y=yv, val_pred=pv, val_fold=foldv,
                        test_y=te.y, test_pred=pt,
                        test_plant=te.plant, test_week=te.week)
    (out / "metrics.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res


def run(exp="all"):
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    names = all_experiments() if exp == "all" else [exp]
    if not names:
        raise SystemExit(f"실험 정의가 없습니다: {EXPERIMENT_DIR}")

    done = []
    for n in names:
        cfg = load_experiment(n)
        print(f"\n{'=' * 74}\n{n}   모델={cfg['model']}   K={cfg['K']}")
        if cfg.get("note"):
            print(f"  {cfg['note']}")
        print("=" * 74)
        try:
            r = train_one(cfg)
        except NotImplementedError as e:
            print(f"  건너뜀 - {e}".replace("\n", "\n  "))
            continue
        v, t = r["val"], r["test"]
        print(f"  검증   RMSE {v['rmse']:.4f}   MAE {v['mae']:.4f}   "
              f"R2 {v['r2']:+.4f}")
        print(f"  테스트  RMSE {t['rmse']:.4f}   MAE {t['mae']:.4f}   "
              f"R2 {t['r2']:+.4f}   (열화 {t['rmse'] / v['rmse'] - 1:+.1%})")
        print(f"  [{r['seconds']}초]  ->  {C.RESULTS_DIR / n}")
        done.append(n)

    print(f"\n학습 완료 {len(done)}건. 최종 비교는 s5 에서 한다.")
