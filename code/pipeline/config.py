# -*- coding: utf-8 -*-
"""파이프라인 전역 설정 - 경로와 상수를 여기 한 곳에서만 정한다."""
import io
import os
import sys
from pathlib import Path

# =============================================================
# 경로
# =============================================================
CODE_DIR = Path(__file__).resolve().parent.parent

# 원본 데이터 (Mendeley tkbkzdt5nr v2 압축 해제 폴더)
#   PowerShell :  $env:MRHAN_RAW = "D:\data\tomato"
#   bash       :  export MRHAN_RAW=/data/tomato
_DEFAULT_RAW = (
    Path.home() / "Downloads" /
    ("Microclimate monitoring in commercial tomato (Solanum Lycopersicum L.)"
     " greenhouse production and its effect on plant growth, yield and fruit"
     " quality dataset")
)
RAW_DIR = Path(os.environ.get("MRHAN_RAW", _DEFAULT_RAW))

# 처리된 데이터셋. GPU 서버에서는 코드 밖에 두는 것이 규약이므로
# MRHAN_DATA 로 덮어쓸 수 있게 한다 (기본값은 저장소 안).
DATA_DIR = Path(os.environ.get("MRHAN_DATA", CODE_DIR / "dataset"))
RESULTS_DIR = Path(os.environ.get("MRHAN_RESULTS", CODE_DIR / "results"))
LOG_DIR = Path(os.environ.get("MRHAN_LOGS", CODE_DIR / "logs"))

DATASET_NPZ = DATA_DIR / "mrhan_dataset.npz"
SUMMARY_CSV = DATA_DIR / "samples_summary.csv"
META_JSON = DATA_DIR / "meta.json"

# =============================================================
# 표본 격자
# =============================================================
SLOTS_PER_DAY = 96          # 15분 x 96 = 24시간   -> 관측 척도 길이 T
DAYS_PER_WEEK = 7           #                      -> 중간 척도 개수 N
RESAMPLE = "15min"
EXCEL_EPOCH = "1899-12-30"

# =============================================================
# 정제 기준
# =============================================================
MIN_YIELD_WEEKS = 5         # 관측 주가 이보다 적은 개체 제외
DIAM_MAX = 20.0             # mm. 초과는 입력 오류 (140.85 1건)
MAX_ENV_MISSING = 0.20      # 주간 환경 결측률 상한

# 최고화방 복원 결과가 지켜야 할 불변식. 누적 개수이므로 감소할 수 없고,
# 주당 증가에도 생물학적 상한이 있다. 복원 코드의 버그를 조용히 넘기지
# 않기 위한 값이라 넉넉하게 잡되 자릿수 오류는 반드시 걸리게 둔다.
TRUSS_MAX = 40              # 관측 최대는 32
TRUSS_STEP_MAX = 8          # 관측 최대는 5

# 저빈도(생육) 관측이 없는 샘플을 쓸 것인가.
#   False 면 생육이 있는 주만 남긴다 (2018 102개체 / 2019 18개체).
#   True  면 결측을 마스킹으로 처리해 그대로 쓴다. 수확 기록만 있고
#   생육 조사가 없는 개체까지 들어오므로 표본이 늘고, 저빈도 결측에
#   모델이 얼마나 견디는지도 함께 측정할 수 있다.
REQUIRE_GROWTH = False

# 저빈도 계층에 과거 수확 파생값(평균 과중, 수확량)을 포함할 것인가.
# 논문은 "계층의 구분은 항목의 종류나 기록 방식과 무관하게 관측 주기만으로
# 이루어진다" 고 했고 수확은 주 1회 기록이므로 정의상 저빈도 계층이다.
# 생육 3변수만으로는 개체 간 변동의 1.7% 밖에 설명하지 못해 교차 어텐션의
# 질의가 될 정보가 부족했다. 평균 과중 하나가 11.6% 를 설명한다.
# 누수 방지: 주 w-1 이하만 쓴다 (타깃은 w+1 ~ w+K).
LOWFREQ_HARVEST = True

# 입력 주차 범위 = 환경과 생육이 모두 존재하는 구간
#   타깃 주차는 수확 기록이 있는 데까지 쓴다 (2018 ~46주, 2019 ~41주)
#   2018  CENTRAL 17~46,  Growth 2~37,  Yield 14~46
#   2019  CENTRAL  1~40,  Growth 1~34,  Yield 13~41
INPUT_WEEKS = {2018: (17, 37), 2019: (12, 34)}

# =============================================================
# 예측 목표와 분할
# =============================================================
# 예측 목표. 환경변수 MRHAN_TARGET 으로 바꾼다 (실행 중인 다른 작업에 영향 없음).
#   "yield"   K주 누적 수확 무게 (발표논문). 적분형 목표
#   "fruits"  w+1..w+K 주에 수확한 화방의 화방당 과실 수 (확장본 후보).
#             착과는 개화기 며칠에 정해지므로 사건형 목표
TARGET = os.environ.get("MRHAN_TARGET", "yield")

K_MAX = 6                   # 누적 주 수를 1..K_MAX 까지 만들어 둔다
K_PRIMARY = 4               # 주 설정. 근거는 analysis/a2_horizon_selection.py
N_FOLDS = 5
SEED = 42
TRAIN_YEAR = 2018
TEST_YEAR = 2019


def require_raw():
    """원본 폴더가 없으면 안내와 함께 중단한다."""
    if not (RAW_DIR / "PlantData").is_dir():
        raise FileNotFoundError(
            f"원본 데이터를 찾을 수 없습니다: {RAW_DIR}\n"
            "Mendeley Data tkbkzdt5nr v2 를 내려받아 압축을 푼 뒤,\n"
            "환경변수 MRHAN_RAW 에 그 폴더 경로를 지정하세요."
        )


def require_dataset():
    """데이터셋이 없으면 어느 단계를 먼저 돌려야 하는지 알려준다."""
    if not DATASET_NPZ.exists():
        raise FileNotFoundError(
            f"데이터셋이 없습니다: {DATASET_NPZ}\n"
            "먼저 `python run_pipeline.py --to s1` 을 실행하세요."
        )


# =============================================================
# 예비 실행 공용 설정
# =============================================================
# 표 1(기존 방식 비교)과 표 2(절제 실험)가 같은 조건에서 나와야 한 장에
# 놓고 비교할 수 있으므로 여기서 한 번만 정한다.
PRELIM = dict(d_model=16, L=3, epochs=15, batch_size=64,
              slot_stride=4, patience=5, verbose=False)


def utf8_stdout():
    """한글이 깨지지 않게 하고, 버퍼링을 끈다.

    두 번 호출해도 안전하다. 래퍼를 두 번 씌우면 먼저 만든 래퍼가
    수거되면서 원본 버퍼를 닫아 'I/O operation on closed file' 이 난다.

    write_through 로 버퍼링을 끄는 이유: 학습은 몇 시간 걸리는데
    출력이 버퍼에 갇히면 끝날 때까지 진행 상황을 볼 수 없다.
    파이프나 파일로 리다이렉트할 때 특히 그렇다.
    """
    if getattr(sys, "_mrhan_utf8", False):
        return
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  line_buffering=True, write_through=True)
    sys._mrhan_utf8 = True
