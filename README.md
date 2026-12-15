# Danish parliamentary topics dataset

CAP-labelled Danish bills and candidate-test questions for the 2011, 2015, 2019 and 2022 electoral periods.

## Files

- `01_dataset_walkthrough.ipynb`: dataset overview.
- `02_report_figures.ipynb`: main report figures.
- `03_topic_trends_1953_2025.ipynb`: annual topic trends.
- `04_topic_coverage.ipynb`: question and bill coverage.
- `05_appendix_figures.ipynb`: appendix diagnostics.
- `assemble_dataset.py`: assemble the release tables.
- [models/](models/README.md): training, evaluation and E5 commands.
- [DATA_DICTIONARY.md](DATA_DICTIONARY.md): tables and join keys.
- [data/README.md](data/README.md): data access.
- [sources_and_settings/](sources_and_settings/README.md): configurations and source records.

## Run

Extract the accompanying prepared-data archive into the repository root. Data files and model weights are excluded from Git; notebooks include saved outputs.

```bash
python -m pip install -r requirements.txt
python assemble_dataset.py
jupyter notebook
```

Run notebook cells in order. Assembly and plotting do not train models. The embedding plots redraw saved coordinates.

Based on [Andersen and Coscia's study](https://www.michelecoscia.com/?page_id=2497). Third-party data retain their source attribution and usage conditions.
