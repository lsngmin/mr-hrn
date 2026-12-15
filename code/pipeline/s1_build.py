# -*- coding: utf-8 -*-
"""
s1. 데이터셋 생성
====================================================================
s0 이 읽은 세 표를 (year, plant, week) 샘플로 조립하고, 누적 타깃과
개체 단위 분할을 만들어 저장한다.

출력
  dataset/mrhan_dataset.npz     학습용 (환경 원본 시퀀스 포함)
  dataset/samples_summary.csv   확인용 요약 표 (환경은 주간 요약치)
  dataset/meta.json

샘플 정의
  키      (year, plant, week w)      plant = Row_Column_PlantID
  X       주 w 의 환경 시퀀스        (7, 96, 2)  15분 간격
  G       주 w 의 생육 관측          (3)
  Y[K]    주 w+1 ~ w+K 누적 수확량   K = 1..K_MAX, 무효하면 NaN

여기서 하지 않는 것
  정규화와 생육 잔차화는 반영하지 않는다. 훈련 폴드 안에서 계산해야
  누수가 없으므로 s3_data 의 책임이다.
"""
import json

import numpy as np
import pandas as pd

from . import config as C
from . import s0_raw as raw


def build_year(year):
    yl = raw.load_yield(year)
    gr = raw.load_growth(year)
    env = raw.load_env(year)
    w0, w1 = C.INPUT_WEEKS[year]

    side = raw.load_side(year)
    hmap = {(r.plant, r.week): r.yield_kg for r in yl.itertuples()}
    # 주간 수확 파생값. 저빈도 계층에 넣을 후보이며 주 1회 기록이므로
    # 논문의 계층 정의(관측 주기만으로 구분)에 부합한다.
    hextra = {(r.plant, r.week): (r.yield_kg, r.n_truss, r.n_fruit,
                                  r.fruit_wt) for r in yl.itertuples()}
    gmap = {(r.plant, r.week): (r.stem_growth, r.stem_diam, r.highest_truss)
            for r in gr.itertuples()}

    first_h, last_h = {}, {}
    for (p, w), v in hmap.items():
        if v > 0:
            if p not in first_h or w < first_h[p]:
                first_h[p] = w
            if p not in last_h or w > last_h[p]:
                last_h[p] = w

    pool = set(yl["plant"]) & set(last_h)
    if C.REQUIRE_GROWTH:
        pool &= set(gr["plant"])
    plants = sorted(pool)
    envcache = {w: raw.week_tensor(env, w) for w in range(w0, w1 + 1)}

    nan3 = (np.nan, np.nan, np.nan)
    X, G, GM, T, W, P, MISS, SIDE, HX = [], [], [], [], [], [], [], [], []
    nan4 = (np.nan,) * 4
    skip = {"생육없음": 0, "환경결측": 0, "첫수확이전": 0}

    for p in plants:
        for w in range(w0, w1 + 1):
            if w < first_h[p] - 1:
                skip["첫수확이전"] += 1
                continue
            has_g = (p, w) in gmap
            if not has_g:
                skip["생육없음"] += 1
                if C.REQUIRE_GROWTH:
                    continue
            arr, miss = envcache[w]
            if miss > C.MAX_ENV_MISSING:
                skip["환경결측"] += 1
                continue

            # 엄격 규칙: w+K 가 그 개체의 마지막 실제 수확 주 이내일 때만 유효.
            # 재배 종료 이후를 0 으로 학습하는 것을 막는다.
            tg = np.full(C.K_MAX, np.nan, dtype=np.float32)
            for K in range(1, C.K_MAX + 1):
                if w + K <= last_h[p]:
                    tg[K - 1] = sum(hmap.get((p, w + j), 0.0)
                                    for j in range(1, K + 1))
            X.append(arr)
            G.append(gmap[(p, w)] if has_g else nan3)
            GM.append(has_g)
            T.append(tg)
            W.append(w)
            P.append(p)
            MISS.append(miss)
            SIDE.append({"sunny": 1.0, "shadow": 0.0}.get(side.get(p), np.nan))
            HX.append(hextra.get((p, w), nan4))    # 주 w 의 수확 기록

    return (np.stack(X).astype(np.float32),
            np.array(G, dtype=np.float32),
            np.array(GM, dtype=bool),
            np.stack(T),
            np.array(W, dtype=np.int16),
            np.array(P),
            np.array(MISS, dtype=np.float32),
            np.array(SIDE, dtype=np.float32),
            np.array(HX, dtype=np.float32),
            skip)


def make_folds(plants):
    """개체 단위 분할. 같은 개체가 두 폴드에 걸치지 않는다."""
    up = np.array(sorted(set(plants)))
    up = up[np.random.default_rng(C.SEED).permutation(len(up))]
    fold_of = {p: i for i, f in enumerate(np.array_split(up, C.N_FOLDS))
               for p in f}
    return np.array([fold_of[p] for p in plants], dtype=np.int8)


def export_summary(blocks, fold_train):
    """환경을 주간 요약치로 줄여 표 형태 CSV 로 내보낸다 (확인용)."""
    rows = []
    for year, (X, G, GM, T, W, P, MS, SD, HX) in blocks.items():
        fold = fold_train if year == C.TRAIN_YEAR else np.full(len(X), -1)
        night = np.concatenate([X[:, :, :24, 0], X[:, :, 72:, 0]], axis=2)
        df = pd.DataFrame({
            "year": year,
            "split": [f"fold{f}" if f >= 0 else "test" for f in fold],
            "plant": P, "week": W,
            "stem_growth_cm": G[:, 0], "stem_diameter_mm": G[:, 1],
            "highest_truss": G[:, 2],
            "growth_observed": GM.astype(int),
            "side_sunny": SD,
            "harvest_fruit_wt": HX[:, 3],
            "temp_mean": np.nanmean(X[..., 0], (1, 2)),
            "temp_min": np.nanmin(X[..., 0], (1, 2)),
            "temp_max": np.nanmax(X[..., 0], (1, 2)),
            "temp_day": np.nanmean(X[:, :, 24:72, 0], (1, 2)),
            "temp_night": np.nanmean(night, (1, 2)),
            "rh_mean": np.nanmean(X[..., 1], (1, 2)),
            "rh_min": np.nanmin(X[..., 1], (1, 2)),
            "env_missing_pct": MS * 100,
        })
        for k in range(C.K_MAX):
            df[f"yield_K{k + 1}_kg"] = T[:, k]
        rows.append(df)
    out = pd.concat(rows, ignore_index=True)
    num = out.select_dtypes("number").columns
    out[num] = out[num].round(3)
    out.to_csv(C.SUMMARY_CSV, index=False, encoding="utf-8-sig")  # 엑셀 한글 대응
    return out


def run():
    C.require_raw()
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)

    blocks = {}
    for year in (C.TRAIN_YEAR, C.TEST_YEAR):
        print(f"\n{'=' * 66}\n{year}\n{'=' * 66}")
        X, G, GM, T, W, P, MS, SD, HX, skip = build_year(year)
        blocks[year] = (X, G, GM, T, W, P, MS, SD, HX)
        print(f"  샘플 {len(X):,}   개체 {len(set(P))}   주차 {W.min()}~{W.max()}")
        print(f"  X {X.shape}  NaN {np.isnan(X).mean() * 100:.2f}%   "
              f"주당 환경결측 최대 {MS.max() * 100:.1f}%")
        print(f"  생육 관측 {int(GM.sum()):,} / {len(GM):,} "
              f"({GM.mean() * 100:.1f}%)   결측은 마스킹으로 처리")
        print(f"  side      sunny {int(np.nansum(SD)):,}  "
              f"shadow {int((SD == 0).sum()):,}  "
              f"결측 {int(np.isnan(SD).sum()):,}")
        print("  제외  " + "  ".join(f"{k} {v}" for k, v in skip.items()))
        for K in range(1, C.K_MAX + 1):
            v = ~np.isnan(T[:, K - 1])
            print(f"    K={K}  유효 {int(v.sum()):5d}  "
                  f"평균 {np.nanmean(T[v, K - 1]):5.2f}kg  "
                  f"0비율 {(T[v, K - 1] == 0).mean() * 100:4.1f}%")

    # 불변식 - 조립 결과가 학습에 쓸 수 있는 형태인지
    for year, (X, G, GM, T, W, P, MS, SD, HX) in blocks.items():
        assert X.shape[1:] == (C.DAYS_PER_WEEK, C.SLOTS_PER_DAY, 2)
        assert len(X) == len(G) == len(GM) == len(T) == len(W) == len(P)
        assert len({(p, int(w)) for p, w in zip(P, W)}) == len(P), "샘플 중복"
        assert np.isfinite(G[GM]).all(), "생육 관측 행에 NaN"
        assert np.isnan(G[~GM]).all(), "생육 결측 행에 값이 들어있음"
        assert np.nanmin(T) >= 0, "음수 타깃"
        ok = ~np.isnan(T)
        assert ((np.diff(np.where(ok, T, np.inf), axis=1) >= -1e-5)
                | ~ok[:, 1:]).all(), "누적 타깃 단조성 위반"
        assert (np.diff(ok.astype(int), axis=1) <= 0).all(), "유효성 역전"
        assert MS.max() <= C.MAX_ENV_MISSING + 1e-9

    X18, G18, GM18, T18, W18, P18, M18, SD18, HX18 = blocks[C.TRAIN_YEAR]
    X19, G19, GM19, T19, W19, P19, M19, SD19, HX19 = blocks[C.TEST_YEAR]
    fold18 = make_folds(P18)
    assert not (set(P18) & set(P19)), "연도 간 개체 중복"

    print(f"\n{'=' * 66}\n분할  (개체 단위)\n{'=' * 66}")
    for i in range(C.N_FOLDS):
        m = fold18 == i
        print(f"  fold {i}   개체 {len(set(P18[m])):3d}   샘플 {int(m.sum()):5d}")
    print(f"  test({C.TEST_YEAR}) 개체 {len(set(P19)):3d}   샘플 {len(X19):5d}")

    np.savez_compressed(
        C.DATASET_NPZ,
        X_train=X18, G_train=G18, Gmask_train=GM18, Y_train=T18,
        week_train=W18, plant_train=P18, envmiss_train=M18, fold_train=fold18,
        side_train=SD18, side_test=SD19,
        harvest_train=HX18, harvest_test=HX19,
        harvest_vars=np.array(["yield_kg", "n_truss", "n_fruit", "fruit_wt"]),
        X_test=X19, G_test=G19, Gmask_test=GM19, Y_test=T19,
        week_test=W19, plant_test=P19, envmiss_test=M19,
        K_values=np.arange(1, C.K_MAX + 1),
        channels=np.array(["temperature_C", "relative_humidity_pct"]),
        growth_vars=np.array(["stem_growth_cm", "stem_diameter_mm",
                              "highest_truss"]),
    )
    csv = export_summary(blocks, fold18)
    C.META_JSON.write_text(json.dumps({
        "source": "Salagovic et al. (2024), Mendeley tkbkzdt5nr v2, CC BY 4.0",
        "train_year": C.TRAIN_YEAR, "test_year": C.TEST_YEAR,
        "n_train": int(len(X18)), "n_test": int(len(X19)),
        "n_plants_train": int(len(set(P18))), "n_plants_test": int(len(set(P19))),
        "shape_X": list(X18.shape[1:]), "resample": C.RESAMPLE,
        "K_values": list(range(1, C.K_MAX + 1)), "primary_K": C.K_PRIMARY,
        "n_folds": C.N_FOLDS, "seed": C.SEED,
        "unique_env_sequences_per_year": int(len(set(W18.tolist()))),
        "require_growth": C.REQUIRE_GROWTH,
        "growth_observed_train": float(GM18.mean()),
        "growth_observed_test": float(GM19.mean()),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n저장  {C.DATASET_NPZ}  ({C.DATASET_NPZ.stat().st_size / 1e6:.1f} MB)")
    print(f"저장  {C.SUMMARY_CSV}  ({len(csv):,}행 x {csv.shape[1]}열)")
    print(f"저장  {C.META_JSON}")
