## Table 2. RMSE under identical inputs

| Method | Year holdout | Forward evaluation |
|---|---|---|
| GRU | 1.288 ± 0.074 | 1.365 ± 0.031 |
| Patch encoder | 1.196 ± 0.032 | 1.310 ± 0.230 |
| Variate encoder | 1.313 ± 0.038 | 1.112 ± 0.060 |
| MR-HRN | 1.155 ± 0.036 | 1.271 ± 0.097 |

## Table 3. RMSE by model configuration

| Configuration | Year holdout | Forward evaluation |
|---|---|---|
| MR-HRN | 1.155 ± 0.036 | 1.271 ± 0.097 |
| Softmax weights | 1.189 ± 0.021 | 1.329 ± 0.186 |
| Uniform mean | 1.171 ± 0.052 | 1.383 ± 0.576 |
| Unconditional gate | 1.141 ± 0.097 | 1.454 ± 0.549 |
| Without growth | 1.101 ± 0.053 | 1.460 ± 0.204 |
| Without past harvest | 1.213 ± 0.033 | 1.132 ± 0.185 |
| Without any low-frequency input | 1.143 ± 0.048 | 1.242 ± 0.072 |
| MR-HRN, 6-hour input | 1.171 ± 0.051 | 1.183 ± 0.080 |
| GRU, 6-hour input | 1.276 ± 0.014 | 1.466 ± 0.037 |

## Table 4. RMSE by growth availability and missing-data handling

| Method | Growth kept | Year holdout | Forward evaluation |
|---|---|---|---|
| MR-HRN | 100% | 1.155 ± 0.036 | 1.271 ± 0.097 |
| MR-HRN | 10% | 1.191 ± 0.016 | 1.257 ± 0.213 |
| GRU | 100% | 1.288 ± 0.074 | 1.365 ± 0.031 |
| GRU | 10% | 1.269 ± 0.126 | 1.420 ± 0.136 |
| MR-HRN, fixed zero vector | 100% | 1.142 ± 0.024 | 1.187 ± 0.106 |
| MR-HRN, last value carried forward | 100% | 1.146 ± 0.069 | 1.286 ± 0.167 |

## Paired differences from MR-HRN (other − MR-HRN, kg) with 95% intervals

Positive values mean MR-HRN has the lower RMSE.

| Compared with | Year holdout | Forward evaluation |
|---|---|---|
| GRU (100%) (`flat_gru`) | +0.133 [+0.036, +0.259] | +0.093 [-0.127, +0.294] |
| Patch encoder (`patch_encoder`) | +0.042 [-0.059, +0.117] | +0.038 [-0.068, +0.143] |
| Variate encoder (`inverted_encoder`) | +0.159 [-0.053, +0.417] | -0.159 [-0.455, -0.058] |
| MR-HRN, 6-hour input (`mrhrn_6h`) | +0.017 [-0.054, +0.095] | -0.088 [-0.202, -0.026] |
| GRU, 6-hour input (`flat_gru_6h`) | +0.122 [-0.024, +0.287] | +0.195 [-0.012, +0.446] |
| Without growth (`no_growth`) | -0.054 [-0.202, +0.062] | +0.189 [-0.247, +0.501] |
| Without past harvest (`no_past_harvest`) | +0.058 [+0.009, +0.117] | -0.139 [-0.317, -0.039] |
| Softmax weights (`softmax`) | +0.035 [+0.006, +0.061] | +0.057 [-0.142, +0.286] |
| Uniform mean (`uniform_mean`) | +0.016 [-0.021, +0.044] | +0.112 [-0.061, +0.328] |
| Unconditional gate (`unconditional_gate`) | -0.014 [-0.098, +0.068] | +0.182 [+0.038, +0.398] |
| Without any low-frequency input (`no_lowfreq`) | -0.012 [-0.136, +0.093] | -0.029 [-0.210, +0.141] |
| MR-HRN, fixed zero vector (100%) (`zero_missing_query`) | -0.012 [-0.042, +0.011] | -0.084 [-0.126, -0.046] |
| MR-HRN, last value carried forward (100%) (`locf_growth`) | -0.009 [-0.049, +0.036] | +0.015 [-0.080, +0.115] |
| MR-HRN (10%) (`growth_10pct`) | +0.036 [-0.085, +0.144] | -0.015 [-0.234, +0.112] |
| GRU (10%) (`flat_gru_growth_10pct`) | +0.114 [-0.036, +0.263] | +0.149 [-0.300, +0.391] |
