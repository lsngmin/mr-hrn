# Data

## Source

Greenhouse tomato dataset from a commercial greenhouse in Belgium, two growing seasons (2018 and 2019), released under CC BY 4.0.

- J. Šalagovič, D. Vanhees, P. Verboven, K. Holsteens, B. Verlinden, M. Huysmans, B. Van de Poel, and B. Nicolaï, "Microclimate monitoring in commercial tomato (Solanum lycopersicum L.) greenhouse production and its effect on plant growth, yield and fruit quality", Frontiers in Horticulture, vol. 3, Art. no. 1425285, 2024. https://doi.org/10.3389/fhort.2024.1425285
- Archive: Mendeley Data, `tkbkzdt5nr`, version 2.

The raw Excel files are not redistributed here. To rebuild the processed dataset, download the archive, set `MRHAN_RAW` to the extracted folder and run `python run_pipeline.py --from s0 --to s2` in `code/` (see the note in the top-level README).

## Processed dataset (included)

`mrhan_dataset.npz` is the exact input of every experiment in the paper (SHA-256 `1caafb00…78f9f2`, recorded in `results/protocol.json`). It is derived from the dataset above and carries the same CC BY 4.0 license.

One row is one plant in one ISO week *w*. `_train` is the 2018 season and `_test` the 2019 season.

| Array | Shape (2018 / 2019) | Content |
|---|---|---|
| `X_*` | (2622, 7, 96, 2) / (413, 7, 96, 2) | Central-sensor temperature (°C) and relative humidity (%) of week *w*, 7 days × 96 fifteen-minute means. NaN where not recorded |
| `G_*` | (·, 3) | Stem growth (cm), stem diameter (mm), highest truss number measured in week *w*. NaN in weeks without a growth survey |
| `Gmask_*` | (·,) | Whether the growth survey exists (1,890 / 311 rows) |
| `Y_*` | (·, 6) | Cumulative truss weight (kg) harvested in weeks *w*+1 … *w*+*K*, *K* = 1 … 6. The paper uses *K* = 4 (column 3). NaN when the target window runs past the plant's last harvest |
| `harvest_*` | (·, 4) | Harvest of week *w*: yield (kg), trusses, fruits, mean fruit weight |
| `week_*`, `plant_*` | (·,) | ISO week and plant identifier (`Row_Column_PlantID`) |
| `envmiss_*`, `side_*`, `fold_train` | (·,) | Share of missing environment slots, sunny/shadow side, and a plant-level fold index. Not used in the paper's experiments |

Rows with a valid four-week target: 2,573 (137 plants, weeks 18–37) in 2018 and 413 (21 plants, weeks 13–34) in 2019. These are the sample counts given in the paper.

`samples_summary.csv` lists the same rows with weekly summaries and is used only by the figure scripts. `meta.json` records the build settings.

Standardization, the per-week differences of the growth variables, the past-harvest features and the removal of the time trend are not stored in the file. They are computed inside each evaluation from the training rows only (`code/pipeline/s3_data.py`).
