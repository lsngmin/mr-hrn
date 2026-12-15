# -*- coding: utf-8 -*-
"""
s1_spatial. 분산 센서 조립 (공간 축 스모크용)
====================================================================
CENTRAL 하나만 쓰던 고빈도 계층을 분산 센서 42개로 바꾼다. 개체마다 어느
센서가 맞는지는 위치로 정해지므로, '표본마다 후보가 다르다' 는 조건이
구조적으로 성립하는 유일한 축이다.

분산 센서는 2시간마다 15분 간격 3건을 버스트로 기록한다. 15분 격자화는
불가능하므로 2시간 평균으로 줄여 하루 12칸으로 둔다. CENTRAL 도 같은
격자로 줄여 후보 0번에 넣는다 (기존 파이프라인과의 대조).

좌표: Info.xlsx 의 (Start_row, Start_column) 은 식물의 (Column, Row) 와
축이 바뀌어 있다. Start_row 값 {9, 17, 30} 이 식물 Column 값과 정확히
일치하고 Start_column 2~19 가 식물 Row 범위다. 여기서 식물 좌표계
(row, col) 로 맞춰 저장한다.

기간: 분산 센서 대부분이 7월 말(30주)부터 기록을 시작하고 9월 중순(37주)
부터 빠진다. 커버리지 0.5 이상 센서가 30개 넘는 31~36주만 쓴다.

    python -m pipeline.s1_spatial      ->  dataset/mrhan_spatial_2018.npz
"""
import numpy as np
import pandas as pd

from . import config as C

YEAR = 2018
WEEKS = list(range(30, 38))           # 조립 범위. 실제 사용은 커버리지로 고른다
BINS_PER_DAY = 12                     # 2시간
MIN_COVER = 0.5                       # 그 주에 후보로 쓸 최소 커버리지


def load_sensor(path):
    s = pd.read_excel(path)
    s["dt"] = pd.to_datetime(s["Timestep"], errors="coerce")
    s = s.dropna(subset=["dt"]).set_index("dt").sort_index()
    s = s[["Temperature", "RelativeHumidity"]].astype(float)
    b = s.resample("2h").mean()
    iso = b.index.isocalendar()
    b["week"] = iso.week.astype(int).to_numpy()
    b["dow"] = b.index.dayofweek
    b["bin"] = b.index.hour // 2
    return b


def week_tensor(b, week):
    arr = np.full((C.DAYS_PER_WEEK, BINS_PER_DAY, 2), np.nan, np.float32)
    sub = b[b["week"] == week]
    if len(sub):
        arr[sub["dow"].to_numpy(), sub["bin"].to_numpy(), 0] = sub["Temperature"].to_numpy()
        arr[sub["dow"].to_numpy(), sub["bin"].to_numpy(), 1] = sub["RelativeHumidity"].to_numpy()
    return arr


def run():
    C.require_raw()
    E = C.RAW_DIR / "Environment" / "T&RH" / str(YEAR)
    pos = pd.read_excel(E / "Info.xlsx", sheet_name="Position")
    pos = pos.set_index("ID_sensor")

    # 파일 이름과 위치표 이름이 어긋난다 (S65_23 파일 <-> S65 행). 숫자
    # 접두로 맞추고, 위치가 없는 센서(S66~S71)는 후보가 될 수 없어 뺀다.
    def position(stem):
        for key in (stem, stem.split("_")[0]):
            if key in pos.index:
                return pos.loc[key]
        return None

    ids, files = ["CENTRAL"], [E / "CENTRAL.xlsx"]
    for f in sorted(E.glob("S*.xlsx")):
        if position(f.stem) is None:
            print(f"  {f.stem:8s}  위치 없음 -> 제외")
            continue
        ids.append(f.stem)
        files.append(f)
    xy, static = [], []
    tensors = np.full((len(WEEKS), len(ids), C.DAYS_PER_WEEK, BINS_PER_DAY, 2),
                      np.nan, np.float32)
    for j, (sid, f) in enumerate(zip(ids, files)):
        b = load_sensor(f)
        for i, w in enumerate(WEEKS):
            tensors[i, j] = week_tensor(b, w)
        r = position(sid)
        # 센서 좌표 -> 식물 좌표계 (row, col). 축이 바뀌어 있다.
        xy.append((float(r["Start_column"]), float(r["Start_row"])))
        static.append(bool(r["Static"]))
        print(f"  {sid:8s}  식물좌표 (row {xy[-1][0]:.0f}, col {xy[-1][1]:.0f})  "
              f"커버 " + " ".join(f"{np.isfinite(tensors[i, j, ..., 0]).mean():.2f}"
                                for i in range(len(WEEKS))))

    cover = np.isfinite(tensors[..., 0]).mean((2, 3))          # (weeks, S)
    avail = cover >= MIN_COVER
    print("\n주별 후보 센서 수:", dict(zip(WEEKS, avail.sum(1).tolist())))
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = C.DATA_DIR / f"mrhan_spatial_{YEAR}.npz"
    np.savez_compressed(out, E=tensors, avail=avail, cover=cover,
                        weeks=np.array(WEEKS), sensor_ids=np.array(ids),
                        sensor_xy=np.array(xy, np.float32),
                        sensor_static=np.array(static),
                        bins_per_day=BINS_PER_DAY)
    print(f"저장  {out}   E {tensors.shape}")


if __name__ == "__main__":
    C.utf8_stdout()
    run()
