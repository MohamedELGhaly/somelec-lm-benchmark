# Zero-shot transfer, text pretraining and distribution shift on solar and wind utility data
Code for the paper **"Zero-Shot Transfer, Text Pretraining and Distribution Shift: Evaluating Time-Series Foundation Models and Language Models on Unseen Solar and Wind Utility Data"** by Mohamed El Ghaly Beheitt (Université de Nouakchott).

The benchmark tests pretrained language models as forecasters on 10-min photovoltaic power and wind speed records from SOMELEC, the national utility of Mauritania. These records were never published, so they cannot be part of any pretraining corpus.

## What is compared

| Route | Models | How they are used |
|---|---|---|
| A | Chronos-T5, Chronos-Bolt, Chronos-2 | Zero-shot and fine-tuned (full and LoRA) |
| B | GPT-2 backbone | Frozen blocks, trained input and output layers, with two ablations |
| C | Qwen2.5-7B | Prompted with digit strings (LLMTime) |
| Baselines | Persistence, smart persistence, LightGBM, LSTM | Trained on the local data |

Three tasks: intraday PV power (10 min to 6 h ahead), next-day hourly PV power, and intraday wind speed (10 min to 6 h ahead).

## Main results

- Zero-shot Chronos-2 beats smart persistence by 11 to 23 % at every intraday PV horizon, with no local training.
- For wind speed, LightGBM stays the best model from 30 min to 6 h.
- The pretrained GPT-2 blocks add at most 7 % over the same model without them.
- Digit-string prompting is less accurate than smart persistence on PV power.
- After an abrupt fall in the plant's capacity, the models that rescale each input window keep their skill; a LightGBM trained on a fixed scale loses it.

## Repository structure

```
├── benchmark/
│   ├── somelec_lm_benchmark.ipynb   notebook that runs every experiment
│   ├── src/                         the same code as modules, one per notebook section
│   └── build_notebook.py            rebuilds the notebook from src/
├── analysis/
│   ├── protocol.py                  splits, horizons, masks and reference power
│   ├── data_stats.py                data statistics and data figures
│   ├── make_paper_tables.py         results tables (LaTeX) from the scores
│   ├── make_skill_figure.py         skill-score figure
│   ├── text_numbers.py              numbers quoted in the text
│   └── audit_text_numbers.py        checks the text against the results
├── data_pipeline/                   how the processed tables were built (merging, QC, curtailment)
├── requirements.txt
└── LICENSE
```

## Data

The data are **not** in this repository. They belong to SOMELEC and are not public. The author can provide them on reasonable request, subject to SOMELEC's agreement.

The code reads three CSV files; their columns are described in `benchmark/src/03_data.py`. With the records of another plant in the same format, the whole protocol can be reused unchanged.

## Requirements

Python 3.13 and the packages in `requirements.txt`. The full benchmark was run on two Tesla T4 GPUs (16 GB each); Qwen2.5-7B needs both.

```bash
pip install -r requirements.txt
```

## Usage

**1. Run the benchmark.** On Kaggle, attach a dataset that holds the three CSV files and run `benchmark/somelec_lm_benchmark.ipynb`. Elsewhere, set two environment variables first:

```bash
export SOMELEC_DATA=/path/to/csv/folder
export SOMELEC_OUT=/path/to/results
```

Start with `QUICK = True` in the settings cell (about 30 min), then set `QUICK = False` for the full run (12 to 16 GPU hours). A Kaggle session stops after 12 hours, so the full run takes two sessions: point `PREV_RESULTS` to the first session's results and the finished models are skipped.

**2. Build the tables and the figure.**

```bash
python analysis/make_paper_tables.py  <results dir> <main.tex>
python analysis/make_skill_figure.py  <results dir> figs/fig_skill
python analysis/audit_text_numbers.py <results dir> <main.tex>
```

**3. Data statistics and data figures.** With the CSV files in a `data/` folder at the repository root:

```bash
python analysis/data_stats.py
```

**4. Processed tables (for reference).** The scripts in `data_pipeline/` document how the 10-min tables were built: merging and quality control, the wind tables, and the curtailment detector. They start from cached parses of the raw SCADA exports; the parsing step depends on the utility's export format and is not included.

## Evaluation protocol

All models are scored with the same rules, fixed in `analysis/protocol.py`: chronological train, validation and test periods; forecast origins that need at least 90 % of valid context; daytime-only scoring for PV; curtailed periods scored separately; and a test period split before and after the September 2022 capacity fall. Scores are nRMSE, skill against smart persistence (PV) or persistence (wind), CRPS and interval coverage, with a daily Diebold-Mariano test.

## License

Released under the MIT License. See `LICENSE`.

## Contact

Questions and data requests: please open an issue on this repository.
