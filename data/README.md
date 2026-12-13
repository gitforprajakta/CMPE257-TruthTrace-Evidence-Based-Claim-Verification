# Data

`data/raw/` holds the official AVeriTeC train and dev files, committed so the project can be reproduced without a network download.

| File | Records | Notes |
|---|---:|---|
| `raw/train.json` | 3,068 | Official train split |
| `raw/dev.json` | 500 | Official dev split, used as our test set (official test labels are not public) |
| `raw/source.txt` | – | Where the files came from (`github` = https://github.com/MichSchli/AVeriTeC/tree/main/data) |

`make data` sees these files and skips the download. To re-download them, run `python -m src.data_loading --force`. The script tries Hugging Face (`chenxwh/AVeriTeC`, then `pminervini/averitec`) and falls back to the GitHub copy above. All three sources give the same 2,996 train and 487 test claims after preprocessing.

`data/processed/` (parquet files and `preprocess_report.json`) and `data/embeddings/` (Sentence-BERT caches) are generated and are not committed.

## License

AVeriTeC (Schlichtkrull, Guo and Vlachos, 2023, arXiv:2305.13117) is released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). It is redistributed here unchanged, with attribution, for non-commercial research and teaching only.
