# -*- coding: utf-8 -*-
"""
s0. 원본 로더
====================================================================
Šalagovič et al. (2024) 온실 토마토 데이터셋의 엑셀 파일을 읽어
수확 / 생육 / 환경 세 표로 정규화한다. 여기서는 읽기와 정제만 하고,
샘플 조립은 s1_build 가 맡는다.

핵심 결정
  - 주차는 파일의 week 컬럼이 아니라 Date 에서 ISO 기준으로 재계산한다.
    파일 값을 그대로 쓰면 환경(ISO 주차로 묶임)과 어긋난다.
  - 개체 식별자는 (Row, Column, PlantID) 다. PlantID 단독으로는 안 갈린다.
  - 환경은 CENTRAL 센서만 쓴다. 분산 센서 42개는 2시간마다 3건씩 버스트
    기록이라 균일 격자화가 불가능하다.
"""
import numpy as np
import pandas as pd

from . import config as C


# =============================================================
# 공통
# =============================================================
def excel_to_dt(s):
    """엑셀 날짜 -> datetime.

    openpyxl 이 이미 datetime 으로 읽어오는 경우와 일련번호(숫자)로
    남아 있는 경우를 모두 처리한다.
    """
    if pd.api.types.is_datetime64_any_dtype(s):
        return pd.to_datetime(s)
    num = pd.to_numeric(s, errors="coerce")
    return pd.to_datetime(num, unit="D", origin=C.EXCEL_EPOCH)


def norm_cols(df):
    """2018 / 2019 의 컬럼명 차이를 흡수"""
    ren = {
        "Week of year": "week",        "WOY": "week",
        "Row": "row",                  "X": "row",
        "Column": "col",               "Y": "col",
        "Plant ID": "pid",             "Plant": "pid",
        "Truss Weight [kg]": "weight", "Truss Weight": "weight",
        "Number of fruits": "fruits",
        "Stem growth": "stem_growth",
        "Stem diameter": "stem_diam",
        "Highest truss": "highest_truss",
        "Date": "date", "Side": "side", "Branch": "branch",
        "shadowide": "side",          # Yield 파일의 Side 컬럼 (오타 그대로)
        "Truss number": "truss", "Truss": "truss",
        "Timestep": "ts", "TimeStep": "ts",
        "Temperature": "temp", "RelativeHumidity": "rh",
    }
    return df.rename(columns={c: ren.get(str(c).strip(), str(c).strip())
                              for c in df.columns})


def plant_key(df):
    """개체 식별자 = Row_Column_PlantID"""
    return (df["row"].astype(int).astype(str) + "_"
            + df["col"].astype(int).astype(str) + "_"
            + df["pid"].astype(int).astype(str))


def to_num(df, cols):
    """엑셀에 문자열이 섞인 수치 컬럼을 숫자로 강제 변환"""
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def add_week(df, label):
    """주차를 Date 로부터 ISO 기준으로 다시 계산한다.

    실측 불일치율: Yield_2018 2.6%, Yield_2019 10.2%.
    세 소스(환경/생육/수확)를 모두 날짜에서 유도하면 정합이 보장된다.
    """
    dt = excel_to_dt(df["date"])
    ok = dt.notna() & (dt.dt.year >= 2017) & (dt.dt.year <= 2021)
    n_bad = int((~ok).sum())
    if n_bad:
        print(f"  [날짜] {label}: 사용 불가 날짜 {n_bad} 행 제외")
    df = df[ok].copy()
    dt = dt[ok]
    iso = dt.dt.isocalendar()
    if "week" in df.columns:
        filew = pd.to_numeric(df["week"], errors="coerce")
        mism = int((filew != iso.week.astype(int).to_numpy()).sum())
        print(f"  [주차] {label}: 파일 week 와 ISO 불일치 {mism}/{len(df)} 행 "
              f"({mism / max(len(df), 1) * 100:.1f}%) - ISO 기준으로 통일")
    df["week"] = iso.week.astype(int).to_numpy()
    df["isoyear"] = iso.year.astype(int).to_numpy()
    return df


# =============================================================
# 1. 수확 (예측 대상)
# =============================================================
def load_yield(year):
    df = norm_cols(pd.read_excel(C.RAW_DIR / "PlantData" / f"Yield_{year}.xlsx"))
    df = to_num(df, ["row", "col", "pid", "weight", "fruits", "truss"])
    df = add_week(df, f"Yield_{year}")
    df = df.dropna(subset=["row", "col", "pid", "weight"])
    df["plant"] = plant_key(df)

    # 무게와 과실수가 모두 0 인 기록은 입력 오류 (2018 기준 4건)
    if "fruits" in df.columns:
        df = df[~((df["weight"] <= 0) & (df["fruits"] <= 0))]
    else:
        df = df[df["weight"] > 0]

    # 화방 단위 -> (개체, 주) 합산
    # 과실 수도 함께 모은다. 평균 과중(무게/과실수)은 개체의 동화산물
    # 배분을 직접 반영하며, 주차 효과를 제거한 개체 간 변동의 11.6% 를
    # 설명한다. 생육 3변수를 다 합친 1.7% 의 7배다.
    agg = (df.groupby(["plant", "week"], as_index=False)
             .agg(yield_kg=("weight", "sum"), n_truss=("weight", "size"),
                  n_fruit=("fruits", "sum")))
    agg["fruit_wt"] = agg["yield_kg"] / agg["n_fruit"].clip(lower=1)

    # 관측 주가 너무 적은 개체 제외 (2018 기준 41개체)
    cnt = agg.groupby("plant")["week"].size()
    keep = cnt[cnt >= C.MIN_YIELD_WEEKS].index
    return agg[agg["plant"].isin(keep)].copy()


# =============================================================
# 2. 생육 (저빈도 입력)
# =============================================================
def repair_truss(df, label):
    """최고화방의 단조성을 복원한다.

    최고화방은 누적 개수이므로 한 개체 안에서 감소할 수 없다. 원본에는
    두 종류의 입력 오류가 있다.

    끝자리 0 절삭 (2019). 파일 전체에서 10 과 20 이 단 한 번도 나오지
    않는 반면 1 은 40회, 2 는 38회로 이웃 값의 두 배다. 무작위가 아니라
    파일 전체에 걸친 체계적 절삭이다.

    자릿수 오입력 (2018). 10 이 70 으로 적힌 기록이 3개체에 있다.

    이웃과 하나씩 비교해서는 고칠 수 없다. 오른쪽 이웃이 절삭된 값이면
    멀쩡한 값이 오류로 판정되고(9 옆에 1 이 있으면 9 가 틀린 것이 된다),
    왼쪽에 복원값을 쓰면 오류가 뒤로 번진다.

    그래서 개체마다 전체 수열을 한 번에 푼다. 각 지점의 후보는 원본,
    열 배, 앞뒤 원본의 중간값, 직전 값 이어가기이며, 비감소를 만족하면서
    총비용이 최소인 조합을 동적계획법으로 고른다. 절삭 복원만 작은 고정
    비용(0.5)이고 나머지는 변경 크기를 비용으로 쓴다. 절삭은 한 글자
    오류이자 체계적 오류라 크기로 재면 과소평가되기 때문이다.

    복원 후 2018 은 0~32, 2019 는 1~28 범위에 단조성 위반 0건, 주간 최대
    증가 4~5 화방으로 정리된다.
    """
    n = 0
    for _, idx in df.groupby("plant").groups.items():
        s = df.loc[idx].sort_values("week")
        v = s["highest_truss"].to_numpy(dtype=float)
        m = len(v)
        if m == 0:
            continue

        # 그 개체의 규모 상한. 중앙값 기준이라 이상치에 흔들리지 않는다.
        bound = float(np.median(v)) * 3 + 5

        cand = []
        for i in range(m):
            opts = {float(v[i]): 0.0}
            # 절삭 복원은 한 글자 오류이고 파일 전체에 걸친 체계적 오류이므로
            # 변경 크기가 아니라 작은 고정 비용으로 둔다. 다만 그 개체의
            # 규모를 크게 벗어나는 값(23 -> 230)은 후보로 두지 않는다.
            if v[i] * 10 <= bound:
                opts.setdefault(float(v[i]) * 10, 0.5)
            if 0 < i < m - 1:
                mid = float(round((v[i - 1] + v[i + 1]) / 2))
                opts.setdefault(mid, abs(mid - v[i]))
            cand.append(sorted(opts.items()))

        dp = [{} for _ in range(m)]
        for val, cost in cand[0]:
            dp[0][val] = (cost, None)
        for i in range(1, m):
            for pv, (pc, _) in dp[i - 1].items():
                moves = [(val, cost) for val, cost in cand[i] if val >= pv]
                # 직전 값을 그대로 이어가는 선택지. 이것이 없으면 끝자락의
                # 1 차이 감소를 고치려고 열 배를 골라 버린다 (23 -> 230).
                moves.append((pv, abs(pv - v[i])))
                for val, cost in moves:
                    tot = pc + cost
                    if val not in dp[i] or tot < dp[i][val][0]:
                        dp[i][val] = (tot, pv)

        cur = min(dp[m - 1], key=lambda k: dp[m - 1][k][0])
        out = np.empty(m)
        out[m - 1] = cur
        for i in range(m - 1, 0, -1):
            cur = dp[i][cur][1]
            out[i - 1] = cur

        n += int((out != v).sum())
        df.loc[s.index, "highest_truss"] = out
    if n:
        print(f"  [최고화방] {label}: 이웃과 어긋난 기록 {n}행 복원 "
              f"({n / max(len(df), 1) * 100:.1f}%)")

    # 불변식. 복원 코드가 잘못되면 여기서 멈춘다.
    # 이 검사가 없어서 위쪽 이상치(70)를 만난 복원이 뒤따르는 57행을
    # 조용히 오염시킨 적이 있다.
    v = df["highest_truss"]
    assert v.max() <= C.TRUSS_MAX, f"최고화방 최대 {v.max():.0f} > {C.TRUSS_MAX}"
    for _, g in df.groupby("plant"):
        a = g.sort_values("week")["highest_truss"].to_numpy()
        d = np.diff(a)
        assert (d >= 0).all(), f"최고화방 감소가 남음 ({label})"
        assert d.max(initial=0) <= C.TRUSS_STEP_MAX,             f"주간 증가 {d.max():.0f} > {C.TRUSS_STEP_MAX} ({label})"
    return df


def load_growth(year):
    df = norm_cols(pd.read_excel(C.RAW_DIR / "PlantData" / f"Growth_{year}.xlsx"))
    df = to_num(df, ["row", "col", "pid", "stem_growth", "stem_diam",
                     "highest_truss"])
    # 2018 기준 Date 가 깨진 행 96개가 여기서 걸러진다
    df = add_week(df, f"Growth_{year}")
    df = df.dropna(subset=["row", "col", "pid"])
    df["plant"] = plant_key(df)

    # 곁가지(extra)는 줄기 측정이 없다 -> 본줄기만
    df = df[df["branch"].astype(str).str.strip().str.lower() == "main"]

    # 줄기 직경 입력 오류 제거
    df = df[df["stem_diam"].isna() | (df["stem_diam"] <= C.DIAM_MAX)]

    # 개체별 첫 측정은 '누적 길이'라 척도가 다르다 -> 제외
    first = df.groupby("plant")["week"].transform("min")
    df = df[df["week"] > first]

    df = df.dropna(subset=["stem_growth", "stem_diam", "highest_truss"])
    assert not df.duplicated(["plant", "week"]).any(), "(개체, 주) 중복"

    df = repair_truss(df, f"Growth_{year}")

    return df[["plant", "week", "stem_growth", "stem_diam",
               "highest_truss", "side"]].copy()


def load_side(year):
    """개체별 광 노출 위치. 같은 줄 안에서 햇빛을 더 받는 쪽(sunny)과
    덜 받는 쪽(shadow)을 구분한다 (Info.xlsx).

    주기가 없는 정적 속성이지만 개체마다 다른 광 환경을 나타내므로,
    개체 간 수확 변동의 상당 부분을 설명한다. CENTRAL 센서는 개체 간
    공유되어 이 차이를 담지 못한다.

    생육과 수확 두 파일에 모두 있으므로 합쳐서 결측을 줄인다.
    """
    out = {}
    for name, cols in (("Growth", ["row", "col", "pid", "side"]),
                       ("Yield", ["row", "col", "pid", "side"])):
        df = norm_cols(pd.read_excel(
            C.RAW_DIR / "PlantData" / f"{name}_{year}.xlsx"))
        if "side" not in df.columns:
            continue
        df = to_num(df, ["row", "col", "pid"]).dropna(
            subset=["row", "col", "pid", "side"])
        df["plant"] = plant_key(df)
        v = df["side"].astype(str).str.strip().str.lower()
        for p_, s_ in zip(df["plant"], v):
            if s_ in ("sunny", "shadow"):
                out.setdefault(p_, s_)
    return out


# =============================================================
# 3. 환경 (고빈도 입력) - CENTRAL 만 사용
# =============================================================
def load_env(year):
    p = C.RAW_DIR / "Environment" / "T&RH" / str(year) / "CENTRAL.xlsx"
    df = norm_cols(pd.read_excel(p))
    df["dt"] = excel_to_dt(df["ts"])
    df = df.set_index("dt")[["temp", "rh"]].sort_index()

    df = df.resample(C.RESAMPLE).mean()          # 5분 -> 15분 평균

    iso = df.index.isocalendar()
    df["week"] = iso.week.astype(int)
    df["dow"] = df.index.dayofweek               # 0 = 월요일
    df["slot"] = df.index.hour * 4 + df.index.minute // 15
    return df


def week_tensor(env, week):
    """한 주의 환경을 (7, 96, 2) 로. 결측은 NaN."""
    sub = env[env["week"] == week]
    arr = np.full((C.DAYS_PER_WEEK, C.SLOTS_PER_DAY, 2), np.nan, dtype=np.float32)
    if sub.empty:
        return arr, 1.0
    d = sub["dow"].to_numpy()
    s = sub["slot"].to_numpy()
    arr[d, s, 0] = sub["temp"].to_numpy()
    arr[d, s, 1] = sub["rh"].to_numpy()
    return arr, float(np.isnan(arr).mean())


def run():
    """원본이 제대로 읽히는지만 빠르게 확인한다 (s1 전 사전 점검)."""
    C.require_raw()
    print(f"원본  {C.RAW_DIR}")
    for year in (C.TRAIN_YEAR, C.TEST_YEAR):
        print(f"\n{'=' * 66}\n{year}\n{'=' * 66}")
        y = load_yield(year)
        g = load_growth(year)
        e = C.RAW_DIR / "Environment" / "T&RH" / str(year) / "CENTRAL.xlsx"
        print(f"  수확  {len(y):5,}행  개체 {y['plant'].nunique():3d}  "
              f"주차 {y['week'].min()}~{y['week'].max()}")
        print(f"  생육  {len(g):5,}행  개체 {g['plant'].nunique():3d}  "
              f"주차 {g['week'].min()}~{g['week'].max()}")
        print(f"  환경  {'있음' if e.exists() else '없음'}  {e.name}")
        if not e.exists():
            raise FileNotFoundError(e)
