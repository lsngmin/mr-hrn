# 측정 주기가 다른 환경 및 생육 정보의 계층적 융합을 통한 시설원예 수확량 예측

[English](README.md) | 한국어

정이나, 손수락, 이승민 · 한국정보전자통신기술학회논문지 제19권 제6호, 852–860쪽 (2026년 12월)

Yield Prediction in Protected Horticulture via Hierarchical Fusion of Environmental and Growth Data with Different Sampling Rates

논문을 인용할 때는 [DOI 10.17661/jkiiect.2026.19.6.852](https://doi.org/10.17661/jkiiect.2026.19.6.852) 또는 [BibTeX](citation.bib)를 사용하세요.

이 저장소에는 논문의 실험 코드와 전처리 데이터, 예측 결과가 포함되어 있습니다. 저장된 결과로 [논문 표](tables.md)를 다시 만들 수 있습니다.

## 요약

분 단위 온습도를 주 단위 통계량으로 먼저 집계한 뒤 생육 기록과 결합하면, 같은 온실의 개체에는 생육 상태가 달라도 같은 환경 요약값이 주어집니다. 다중 측정 주기 계층적 순환 신경망(MR-HRN)은 개체마다 환경을 다르게 요약합니다. 현재 주의 생육 측정값과 과거 수확 기록으로 질의를 만들어 최근 3주의 각 날짜에 가중치를 주고, 가중한 일별 환경 표현으로 그 개체의 향후 4주 누적 수확량을 예측합니다.

두 작기의 온실 토마토 공개 데이터에서, 이듬해 작기 예측의 RMSE는 MR-HRN이 1.155 kg으로 동일 입력을 사용한 네 모델 중 가장 낮았고, 개체별 기록을 제외해도 낮은 오차가 유지되었습니다. 같은 작기 안에서는 개체별 기록으로 날짜별 가중치를 정한 경우가 환경 관측만으로 정한 경우보다 RMSE가 0.182 kg 낮았습니다.

## 구성

| 경로 | 내용 |
|---|---|
| `code/run_revision.py` | 논문의 모든 결과를 만든 스크립트. 16개 구성, 두 가지 평가, 학습과 예측 |
| `code/models/`, `code/pipeline/` | MR-HRN(`models/mrhan_v2.py`), 비교 인코더(`models/baselines.py`), 데이터셋 구성과 로딩(`pipeline/`). 이 파일들의 SHA-256 해시가 `results/protocol.json`에 기록되어 있습니다 |
| `code/rerun.py` | 포함된 결과를 건드리지 않고 별도 폴더에 다시 학습 |
| `code/make_tables.py`, `code/summarize_revision.py` | 예측 파일에서 표 2~4와 쌍대 부트스트랩 신뢰구간 계산 |
| `data/` | 전처리된 데이터셋(모든 실험의 입력). 출처와 형식은 [data/README.md](data/README.md) |
| `results/` | 논문 실험의 시드별 예측값과 RMSE(16개 구성 × 3개 시드 × 4개 분할) |
| `deliverables/` | 실험 당시 `summarize_revision.py`가 만든 요약: RMSE 표, 신뢰구간, 실험 설정, 파일 해시, 검증 기록 |
| `tables.md` | `make_tables.py`가 `results/`에서 다시 만든 표 |
| `figures/` | 그림 스크립트와 논문에 실린 그림 파일(`figures/paper/`) |
| `envs/` | 실험에 사용한 conda 환경의 패키지 목록 |

## 표와 그림 대응

| 논문 | 만드는 방법 | 사용하는 파일 |
|---|---|---|
| 표 1 (입력과 출력 변수) | 수치 없는 설명용 표 | `code/pipeline/s3_data.py` |
| 표 2 (동일 입력 조건) | `code/make_tables.py` | `results/{flat_gru,patch_encoder,inverted_encoder,mrhrn}/` |
| 표 3 (구성 요소 변경) | `code/make_tables.py` | `results/{softmax,uniform_mean,unconditional_gate,no_growth,no_past_harvest,no_lowfreq,mrhrn_6h,flat_gru_6h}/` |
| 표 4 (생육 관측 비율, 결측 처리) | `code/make_tables.py` | `results/{growth_10pct,flat_gru_growth_10pct,zero_missing_query,locf_growth}/` |
| 4.3절, 4.4절의 신뢰구간 | `code/make_tables.py` | `results/` 전체 |
| 그림 1 (결합 방식) | 일러스트 (논문 참조) | 없음 |
| 그림 2 (구조) | `figures/make_fig2_pptx.py` (편집 가능한 PowerPoint 도형, 이미지는 수동으로 내보냄) | 없음 |
| 그림 3 (한 개체의 자료) | `figures/fig3_sample.py` | `data/` |
| 그림 4 (연도 홀드아웃과 시간순 평가) | `figures/fig4_evaluation.py` | `data/samples_summary.csv` |

논문의 이름과 코드의 방법 id:

| 논문 | 방법 id | 논문 | 방법 id |
|---|---|---|---|
| MR-HRN | `mrhrn` | 생육 정보 제외 | `no_growth` |
| GRU | `flat_gru` | 과거 수확 정보 제외 | `no_past_harvest` |
| 패치 인코더 | `patch_encoder` | 저빈도 정보 전체 제외 | `no_lowfreq` |
| 변수축 인코더 | `inverted_encoder` | MR-HRN / GRU, 6시간 입력 | `mrhrn_6h` / `flat_gru_6h` |
| Softmax 가중치 | `softmax` | MR-HRN / GRU, 생육 10% | `growth_10pct` / `flat_gru_growth_10pct` |
| 단순 평균 | `uniform_mean` | 고정 0 벡터 | `zero_missing_query` |
| 비조건부 게이트 | `unconditional_gate` | 직전값 유지 | `locf_growth` |

## 빠른 확인 (학습 없이 표와 그림만)

numpy, pandas, matplotlib만 있으면 되고 GPU는 필요 없습니다. 표는 부트스트랩 5,000회 때문에 1분쯤 걸립니다.

```bash
pip install numpy pandas matplotlib
python code/make_tables.py --out tables_rerun.md      # tables.md와 같아야 합니다
python figures/fig3_sample.py
python figures/fig4_evaluation.py
```

그림은 `figures/out/`에 만들어집니다. 그림은 Windows 글꼴(맑은 고딕)로 그렸기 때문에 다른 환경에서는 글꼴만 다르게 나옵니다. 같은 글꼴에서는 `fig4_evaluation.png`가 논문 그림과 바이트 단위로 같습니다.

## 전체 재현

### 환경

Python 3.12, torch 2.6.0 + cu124, numpy 2.4.4, NVIDIA A40 두 장(`requirements.txt`, 전체 목록은 `envs/tomato.freeze.txt`).

### 학습

`run_revision.py`는 `results/`에 쓰고 이미 있는 파일은 건너뛰므로, 출력을 `results_rerun/`으로 보내는 `rerun.py`를 사용합니다.

```bash
cd code
python rerun.py --only mrhrn          # 구성 하나: 3개 시드 × (연도 홀드아웃 + 시간순 3개 구간)
python rerun.py                       # 16개 구성 전체
python make_tables.py --results ../results_rerun --out ../tables_rerun.md
python make_tables.py --compare ../results_rerun      # 포함된 결과와의 구성별 차이
```

GPU 두 장을 쓰려면 `CUDA_VISIBLE_DEVICES=0 python rerun.py --group 0`과 `CUDA_VISIBLE_DEVICES=1 python rerun.py --group 1`을 함께 실행합니다. 구성 하나는 A40 한 장에서 20분쯤 걸립니다. `rerun.py`는 시작할 때 실험 설정, 데이터셋, 모델·파이프라인 파일이 논문 결과에 기록된 해시와 일치하는지 알려 줍니다.

### 데이터셋

전처리된 데이터셋이 포함되어 있어 이 단계는 생략할 수 있습니다. `code/`에서 `python run_pipeline.py --from s0 --to s2`를 실행하면 원본 엑셀 파일에서 다시 만듭니다(`MRHAN_RAW`에 Mendeley 압축 해제 폴더 지정). 저장소를 정리할 때 원본 파일이 없어서 이 단계는 다시 실행해 보지 못했습니다.

## 실험 설정 요약

- **데이터**: 벨기에 상업 토마토 온실 한 곳의 2018년, 2019년 작기. 중앙 센서의 온도와 상대습도(5분 기록을 15분 평균으로 변환), 개체별로 주 1회 측정한 줄기 신장·줄기 직경·최고 화방 순번, 화방별 수확일과 무게.
- **표본**: 개체와 주 *w*의 조합. 입력은 *w*−2주부터 *w*주까지의 환경과 *w*주의 저빈도 정보(생육 3개, 각 항목의 주당 변화량, 직전 4주의 평균 과중과 평균 주간 수확량)이고, 목표는 *w*+1주부터 *w*+4주까지 수확된 화방 무게의 합(kg)입니다.
- **연도 홀드아웃**: 2018년 표본 2,573개로 학습하고 2019년 표본 413개로 평가합니다.
- **시간순 평가**: 2018년 26–29주, 30–33주, 34–37주를 차례로 평가합니다. 학습에는 첫 평가 주차 시점에 4주 목표가 모두 관측된 표본만 씁니다(*w* + 4 ≤ 첫 평가 주차). 세 구간의 예측을 합쳐 RMSE를 계산합니다.
- **전처리**: 표준화 통계와, 저빈도 특징 8개에서 시간 추세(상대 주차와 그 제곱)를 제거하는 회귀는 각 평가의 학습 표본에서만 추정합니다.
- **비교 모델**: 저빈도 질의, 결측 질의 처리, 예측 헤드는 유지하고 환경 인코더만 단층 GRU, PatchTST 기반 패치 인코더, iTransformer 기반 변수축 인코더(2개 층, 4개 헤드, 차원 64, 피드포워드 차원 256)로 바꿉니다. 공통 입력과 헤드에 맞춘 변형이며 공식 모델의 재현은 아닙니다.
- **학습**: 시드 0, 1, 2. 150에포크, 차원 64, 드롭아웃 0.3, 배치 64, AdamW(학습률 0.001, 가중치 감쇠 0.01), 기울기 노름 1로 제한, MSE 손실. 평가 자료에 따른 조기 종료나 체크포인트 선택, 모델별 튜닝은 하지 않았습니다.
- **지표**: RMSE. 세 시드의 평균과 표본 표준편차.
- **신뢰구간**: RMSE 차이의 95% 쌍대 부트스트랩 구간. 5,000회, 개체와 연속 4주 블록을 함께 재표집하고 두 방법과 모든 시드에 같은 가중치를 적용합니다.

## 재현 시 참고

- **표준편차**: ±값은 3개 시드의 표본 표준편차(n−1)입니다.
- **표 4의 GRU 10% 시간순 평가**: 논문에는 ± 0.137로 실려 있고, 결과 파일의 값은 0.1365이며 `make_tables.py`는 0.136으로 출력합니다.
- **이전 실행에서 가져온 결과**: 연도 홀드아웃 예측 파일 8개(`softmax` 시드 1·2, `uniform_mean`과 `unconditional_gate` 시드 0~2)는 논문 실험 때 다시 학습하지 않고 같은 구성의 이전 실행 결과를 사용했습니다. 해당 JSON 파일에 `"execution_type": "archived_same_configuration"`으로 표시되어 있고, 거기 기록된 경로는 실험 서버의 경로입니다.
- **참고용 열**: 모든 예측 파일에는 학습 목표값만으로 계산한 두 예측, 학습 평균(`constant`)과 개체별 상대 주차 평균(`cohort`)이 함께 들어 있습니다. 이들의 RMSE는 `deliverables/results_summary.csv`에 있으며 논문의 표에는 포함되지 않습니다.
- **재학습 확인**: 이 저장소로 실험 환경에서 16개 방법을 모두 다시 학습했습니다(192회). 189회는 포함된 예측값과 완전히 같았습니다(차이 0). 예외 3회는 `uniform_mean`의 연도 홀드아웃으로, 위에서 말한 이전 실행에서 가져온 파일입니다. 다시 학습하면 표 3의 1.171 ± 0.052 대신 1.148 ± 0.023이 나오고, MR-HRN과의 대응 차이는 +0.016 [-0.021, +0.044] 대신 -0.007 [-0.072, +0.043]이 됩니다. 두 구간 모두 0을 포함합니다. 가져온 나머지 5개 파일(`softmax`, `unconditional_gate`)은 완전히 같게 재현되었습니다. 다른 GPU나 라이브러리 버전에서는 수치가 조금 달라질 수 있습니다. 논문의 수치는 포함된 결과 파일에서 그대로 재현됩니다.
- **범위**: 한 온실의 두 작기 자료이며, 2019년 작기는 모델 개발 과정에서 이미 살펴본 자료입니다. 신뢰구간은 탐색적 분석이고 다중 비교 보정을 하지 않았습니다.

## 데이터와 코드 출처

- 데이터: Šalagovič 외, "Microclimate monitoring in commercial tomato (Solanum lycopersicum L.) greenhouse production and its effect on plant growth, yield and fruit quality", Frontiers in Horticulture, vol. 3, Art. no. 1425285, 2024. Mendeley Data `tkbkzdt5nr` v2, CC BY 4.0.
- PatchTST: Nie 외, ICLR 2023. iTransformer: Liu 외, ICLR 2024. `code/models/baselines.py`에 간소화한 인코더 포함.

## 사사

This research was supported by the ANCHOR program through the Gangwon ANCHOR Center, funded by the Ministry of Education and the Gangwon State, Republic of Korea (2026-ANCHOR-10-001).

## 라이선스

- 코드(`code/`, `figures/*.py`): MIT License (`LICENSE`)
- 데이터와 결과(`data/`, `results/`, `deliverables/`, `tables.md`): CC BY 4.0 (`LICENSE-DATA`). `data/`는 Šalagovič 외의 데이터셋(CC BY 4.0, Mendeley Data `tkbkzdt5nr` v2)을 가공한 것입니다.
