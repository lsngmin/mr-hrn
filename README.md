# Yield Prediction in Protected Horticulture via Hierarchical Fusion of Environmental and Growth Data with Different Sampling Rates

English | [한국어](README.ko.md)

Yi-Na Jeong, Su-Rak Son, Seung-Min Lee · *Journal of Korea Institute of Information, Electronics, and Communication Technology*, **19**(6), 852–860 (December 2026)

측정 주기가 다른 환경 및 생육 정보의 계층적 융합을 통한 시설원예 수확량 예측

Cite the paper (in Korean) using [DOI 10.17661/jkiiect.2026.19.6.852](https://doi.org/10.17661/jkiiect.2026.19.6.852) or [BibTeX](citation.bib).

This repository contains the experiment code, preprocessed data, and prediction results. You can rebuild the [reported tables](tables.md) from the saved results without retraining.

## Summary

When minute-level temperature and humidity are aggregated to weekly statistics before being combined with growth records, every plant in the same greenhouse receives the same environmental summary, whatever its growth state. The Multi-Rate Hierarchical Recurrent Network (MR-HRN) summarizes the environment differently for each plant: the growth measurements of the current week and the past harvest record form a query that weights each day of the last three weeks, and the weighted daily representations are used to predict the plant's cumulative yield over the next four weeks.

On public data from two growing seasons of a greenhouse tomato crop, MR-HRN had the lowest next-season RMSE (1.155 kg) among four models given identical inputs, and the error stayed low without the plant-specific records. Within the same season, weighting the days by plant-specific records gave an RMSE 0.182 kg lower than weighting them by the environment alone.

## Contents

| Path | Description |
|---|---|
| `code/run_revision.py` | The script that produced every result of the paper: the 16 configurations, the two evaluations, training and prediction |
| `code/models/`, `code/pipeline/` | MR-HRN (`models/mrhan_v2.py`), the comparison encoders (`models/baselines.py`), dataset construction and loading (`pipeline/`). SHA-256 hashes of these files are recorded in `results/protocol.json` |
| `code/rerun.py` | Retrains into a separate folder without touching the included results |
| `code/make_tables.py`, `code/summarize_revision.py` | Tables 2 to 4 and the paired bootstrap intervals from the prediction files |
| `data/` | Processed dataset, the input of every experiment. Source and format are described in [data/README.md](data/README.md) |
| `results/` | Per-seed predictions and RMSE of the paper's experiments (16 configurations × 3 seeds × 4 splits) |
| `deliverables/` | Summary written by `summarize_revision.py` at the time of the experiments: RMSE table, paired intervals, protocol, file hashes, verification record |
| `tables.md` | Tables rebuilt from `results/` by `make_tables.py` |
| `figures/` | Figure scripts and the figure files used in the paper (`figures/paper/`) |
| `envs/` | Package list of the conda environment used for the experiments |

## Tables and figures

| Paper | Produced by | Files used |
|---|---|---|
| Table 1 (inputs and outputs) | Descriptive, no numbers | `code/pipeline/s3_data.py` |
| Table 2 (identical inputs) | `code/make_tables.py` | `results/{flat_gru,patch_encoder,inverted_encoder,mrhrn}/` |
| Table 3 (model configuration) | `code/make_tables.py` | `results/{softmax,uniform_mean,unconditional_gate,no_growth,no_past_harvest,no_lowfreq,mrhrn_6h,flat_gru_6h}/` |
| Table 4 (growth availability, missing-data handling) | `code/make_tables.py` | `results/{growth_10pct,flat_gru_growth_10pct,zero_missing_query,locf_growth}/` |
| Confidence intervals in Sections 4.3 and 4.4 | `code/make_tables.py` | all of `results/` |
| Fig. 1 (fusion schemes) | Illustration (see the paper) | none |
| Fig. 2 (architecture) | `figures/make_fig2_pptx.py` (editable PowerPoint shapes, exported to an image by hand) | none |
| Fig. 3 (records of one plant) | `figures/fig3_sample.py` | `data/` |
| Fig. 4 (year holdout and forward evaluation) | `figures/fig4_evaluation.py` | `data/samples_summary.csv` |

Names in the paper and method ids in the code:

| Paper | Method id | Paper | Method id |
|---|---|---|---|
| MR-HRN | `mrhrn` | Without growth | `no_growth` |
| GRU | `flat_gru` | Without past harvest | `no_past_harvest` |
| Patch encoder | `patch_encoder` | Without any low-frequency input | `no_lowfreq` |
| Variate encoder | `inverted_encoder` | MR-HRN / GRU, 6-hour input | `mrhrn_6h` / `flat_gru_6h` |
| Softmax weights | `softmax` | MR-HRN / GRU, 10% growth | `growth_10pct` / `flat_gru_growth_10pct` |
| Uniform mean | `uniform_mean` | Fixed zero vector | `zero_missing_query` |
| Unconditional gate | `unconditional_gate` | Last value carried forward | `locf_growth` |

## Quick check (tables and figures only, no training)

Needs numpy, pandas and matplotlib, no GPU. The tables take about a minute because of the 5,000 bootstrap draws.

```bash
pip install numpy pandas matplotlib
python code/make_tables.py --out tables_rerun.md      # should be identical to tables.md
python figures/fig3_sample.py
python figures/fig4_evaluation.py
```

Figures are written to `figures/out/`. Figure labels are in Korean and were drawn with a Windows font (Malgun Gothic); on other systems only the font differs. With that font, `fig4_evaluation.png` is byte-identical to the paper's figure.

## Full reproduction

### Environment

Python 3.12, torch 2.6.0 + cu124, numpy 2.4.4 on two NVIDIA A40 GPUs (`requirements.txt`, full list in `envs/tomato.freeze.txt`).

### Training

`run_revision.py` writes to `results/` and skips files that already exist, so use `rerun.py`, which sends the output to `results_rerun/`.

```bash
cd code
python rerun.py --only mrhrn          # one configuration: 3 seeds × (year holdout + 3 forward blocks)
python rerun.py                       # all 16 configurations
python make_tables.py --results ../results_rerun --out ../tables_rerun.md
python make_tables.py --compare ../results_rerun      # per-configuration difference from the included results
```

To use two GPUs, run `CUDA_VISIBLE_DEVICES=0 python rerun.py --group 0` and `CUDA_VISIBLE_DEVICES=1 python rerun.py --group 1` side by side. One configuration takes roughly 20 minutes on one A40. `rerun.py` first reports whether the settings, the dataset and the model and pipeline files match the hashes recorded for the paper's results.

### Dataset

The processed dataset is included, so this step is optional. `python run_pipeline.py --from s0 --to s2` in `code/` rebuilds it from the raw Excel files (set `MRHAN_RAW` to the extracted Mendeley archive). The raw files were not available when this repository was assembled, so this step was not rerun for it.

## Experimental settings

- **Data**: one commercial tomato greenhouse in Belgium, 2018 and 2019 seasons. Temperature and relative humidity from the central sensor (5-minute records averaged to 15 minutes); stem growth, stem diameter and highest truss number measured weekly per plant; harvest date and weight per truss.
- **Sample**: one plant in one week *w*. Inputs are the environment of weeks *w*−2 to *w* and the low-frequency information of week *w* (three growth values, their per-week changes, and the mean fruit weight and mean weekly yield of the previous four weeks). The target is the truss weight harvested in weeks *w*+1 to *w*+4, in kg.
- **Year holdout**: train on the 2,573 samples of 2018, evaluate on the 413 samples of 2019.
- **Forward evaluation**: weeks 26–29, 30–33 and 34–37 of 2018 are evaluated in turn. Training uses only samples whose four-week target was fully observed at the first evaluation week (*w* + 4 ≤ first week). The predictions of the three blocks are pooled before computing RMSE.
- **Preprocessing**: standardization statistics and the regression that removes the time trend (relative week and its square) from the eight low-frequency features are fitted on the training samples of each evaluation.
- **Comparison models**: the low-frequency query, the missing-query handling and the prediction head are kept, and only the environment encoder is replaced by a single-layer GRU, a patch encoder based on PatchTST, or a variate encoder based on iTransformer (2 layers, 4 heads, width 64, feed-forward width 256). These are adaptations to the common inputs and head, not reproductions of the official models.
- **Training**: seeds 0, 1, 2; 150 epochs; width 64; dropout 0.3; batch size 64; AdamW with learning rate 0.001 and weight decay 0.01; gradient norm clipped at 1; MSE loss. No early stopping or checkpoint selection on evaluation data, and no per-model tuning.
- **Metric**: RMSE, mean and sample standard deviation over the three seeds.
- **Intervals**: 95% paired bootstrap intervals of the RMSE difference, 5,000 draws, resampling plants and contiguous four-week blocks together with the same weights for both methods and all seeds.

## Notes on reproduction

- **Standard deviation**: the ± values are sample standard deviations (n − 1) over 3 seeds.
- **Table 4, GRU with 10% growth, forward evaluation**: the paper prints ± 0.137, while the result files give 0.1365, which `make_tables.py` prints as 0.136.
- **Results reused from an earlier run**: eight year-holdout prediction files (`softmax` seeds 1 and 2, `uniform_mean` and `unconditional_gate` seeds 0 to 2) were taken from an earlier run with the same configuration instead of being retrained for the paper. They are marked `"execution_type": "archived_same_configuration"` in their JSON files, and the paths recorded there refer to the experiment server.
- **Reference columns**: every prediction file also stores two predictions computed from the training targets only, the training mean (`constant`) and the mean by the plant's relative week (`cohort`). Their RMSE is in `deliverables/results_summary.csv`. They are not part of the paper's tables.
- **Retraining check**: all 16 methods were retrained with this repository in the experiment environment (192 runs). 189 runs reproduced the included predictions exactly (difference 0). The three exceptions are the year-holdout runs of `uniform_mean`, which are among the files reused from an earlier run (see above): retraining gives 1.148 ± 0.023 instead of the 1.171 ± 0.052 in Table 3, and the paired difference to MR-HRN becomes -0.007 [-0.072, +0.043] instead of +0.016 [-0.021, +0.044]. Both intervals include zero. The other five reused files (`softmax`, `unconditional_gate`) were reproduced exactly. On other GPUs or library versions the numbers may differ slightly. The numbers of the paper are reproduced exactly from the included result files.
- **Scope**: the data come from one greenhouse and two seasons, and the 2019 season had already been inspected during model development. The intervals are exploratory and are not adjusted for multiple comparisons.

## Data and code sources

- Data: Šalagovič et al., "Microclimate monitoring in commercial tomato (Solanum lycopersicum L.) greenhouse production and its effect on plant growth, yield and fruit quality", Frontiers in Horticulture, vol. 3, Art. no. 1425285, 2024. Mendeley Data `tkbkzdt5nr` v2, CC BY 4.0.
- PatchTST: Nie et al., ICLR 2023. iTransformer: Liu et al., ICLR 2024. Simplified encoders are included in `code/models/baselines.py`.

## Acknowledgment

This research was supported by the ANCHOR program through the Gangwon ANCHOR Center, funded by the Ministry of Education and the Gangwon State, Republic of Korea (2026-ANCHOR-10-001).

## License

- Code (`code/`, `figures/*.py`): MIT License (`LICENSE`)
- Data and results (`data/`, `results/`, `deliverables/`, `tables.md`): CC BY 4.0 (`LICENSE-DATA`). The files in `data/` are derived from the dataset of Šalagovič et al. (CC BY 4.0, Mendeley Data `tkbkzdt5nr` v2).
