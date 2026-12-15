# -*- coding: utf-8 -*-
"""
MR-HAN 파이프라인 실행기
====================================================================
원본 -> 데이터셋 -> 검증 -> 로더 -> 학습 -> 평가 순서로 단계를 잇는다.
각 단계의 출력이 다음 단계의 입력이므로, 순서를 건너뛰면 앞 단계가
없다는 안내와 함께 멈춘다.

    python run_pipeline.py                 # 전체
    python run_pipeline.py --only s2       # 한 단계만
    python run_pipeline.py --from s1 --to s2
    python run_pipeline.py --only s4 --exp ridge_full     # 실험 하나
    python run_pipeline.py --list          # 단계 목록과 구현 여부

경로는 환경변수로 덮어쓴다 (GPU 서버에서는 데이터를 코드 밖에 둔다).
    MRHAN_RAW   원본 엑셀 폴더
    MRHAN_DATA  처리된 데이터셋 폴더   (기본: ./dataset)
    MRHAN_RESULTS / MRHAN_LOGS
"""
import argparse
import sys
import time

from pipeline import config as C           # noqa: E402

C.utf8_stdout()
from pipeline import s0_raw, s1_build, s2_verify, s3_data, s4_train   # noqa: E402

STAGES = [
    ("s0", "원본 확인", "원본 엑셀이 읽히는지 점검", s0_raw.run),
    ("s1", "데이터셋 생성", "샘플 조립 + 누적 타깃 + 개체 단위 분할", s1_build.run),
    ("s2", "무결성 검증", "값 점검 + 선형 기준선 기록", s2_verify.run),
    ("s3", "데이터로더", "폴드 내 정규화·잔차화", s3_data.run),
    ("s4", "학습", "모델 학습 (--exp)", s4_train.run),
    ("s5", "평가", "검증 -> 테스트 -> 최종 보고", None),
]
ORDER = [s[0] for s in STAGES]


def show_list():
    print("단계")
    for k, name, desc, fn in STAGES:
        print(f"  {k}  {name:12s} {'구현' if fn else '미구현':6s}  {desc}")
    print()
    print("경로")
    print(f"  원본      {C.RAW_DIR}")
    print(f"  데이터셋   {C.DATA_DIR}")
    print(f"  결과      {C.RESULTS_DIR}")
    print()
    print(f"주 설정   K={C.K_PRIMARY}   폴드 {C.N_FOLDS}   시드 {C.SEED}")


def main():
    ap = argparse.ArgumentParser(description="MR-HAN 파이프라인")
    ap.add_argument("--from", dest="start", choices=ORDER, default="s0")
    ap.add_argument("--to", dest="end", choices=ORDER, default=ORDER[-1])
    ap.add_argument("--only", choices=ORDER)
    ap.add_argument("--list", action="store_true", help="단계 목록만 출력")
    ap.add_argument("--skip-baseline", action="store_true",
                    help="s2 에서 선형 기준선 계산을 건너뛴다")
    ap.add_argument("--exp", "--config", dest="exp", default="all",
                    help="s4 에서 돌릴 실험 이름 (experiments/*.json). 기본 all")
    a = ap.parse_args()

    if a.list:
        show_list()
        return

    lo, hi = (ORDER.index(a.only),) * 2 if a.only else \
        (ORDER.index(a.start), ORDER.index(a.end))
    if lo > hi:
        raise SystemExit("--from 이 --to 보다 뒤입니다")

    for k, name, desc, fn in STAGES[lo:hi + 1]:
        print(f"\n{'#' * 74}\n#  {k}  {name} - {desc}\n{'#' * 74}")
        if fn is None:
            print(f"\n  아직 구현되지 않았습니다. 여기서 멈춥니다.")
            print(f"  남은 단계: {' -> '.join(ORDER[ORDER.index(k):])}")
            return
        t = time.time()
        if k == "s2":
            fn(baseline=not a.skip_baseline)
        elif k == "s4":
            fn(exp=a.exp)
        else:
            fn()
        print(f"\n  [{k} 완료 {time.time() - t:.1f}초]")

    print(f"\n{'#' * 74}\n#  파이프라인 종료\n{'#' * 74}")


if __name__ == "__main__":
    main()
