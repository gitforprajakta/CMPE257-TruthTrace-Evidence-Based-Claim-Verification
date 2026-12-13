# TruthTrace

Evidence-based claim verification on the [AVeriTeC](https://arxiv.org/abs/2305.13117) dataset (CMPE 257, San José State University). Given a claim and the human-written question-answer evidence for it, the system predicts one of four verdicts: Supported, Refuted, Not Enough Evidence, or Conflicting Evidence/Cherrypicking.

**Research question.** Can a semantic model (Sentence-BERT + logistic regression) beat a traditional model (TF-IDF + logistic regression) for claim verification, given identical data, splits, tuning budget and metrics?

**Answer.** No. TF-IDF + LR reaches a macro-F1 of 0.469 and SBERT + LR reaches 0.360 on the official dev split, and the difference is statistically significant. See [Results](#results) and the final report.

This is a **decision-support** prototype. It is not a source of truth and it does not detect real-world truth on its own.

**Final report:** [`report/TruthTrace_Final_Report.pdf`](report/TruthTrace_Final_Report.pdf) (LaTeX source in `report/`).
**Results website:** `docs/index.html` (also served through GitHub Pages, see below).

## Quick start (reproduce everything)

Requirements: Python 3.10 or newer, about 3 GB of free disk space (PyTorch is the largest dependency) and an internet connection for `pip install` and for the one-time download of the Sentence-BERT model. A GPU is not needed; the full pipeline runs on a laptop CPU in roughly 10–20 minutes.

```bash
# 1. Get the code
git clone https://github.com/gitforprajakta/CMPE257-TruthTrace-Evidence-Based-Claim-Verification.git
cd CMPE257-TruthTrace-Evidence-Based-Claim-Verification

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the whole pipeline (data -> models -> statistics -> figures -> site -> tests)
make reproduce
```

`make reproduce` runs these steps in order. If `make` is not installed (common on Windows), run the same Python commands one at a time from the repository root:

| Step | `make` target | Equivalent command(s) | Main outputs |
|---|---|---|---|
| 1. Load and preprocess data | `make data` | `python -m src.data_loading`<br>`python -m src.preprocess` | `data/processed/train.parquet`, `test.parquet`, `preprocess_report.json` |
| 2. Exploratory analysis | `make eda` | `python -m src.eda` | `results/figures/eda_*.png`, `results/tables/eda_summary.csv` |
| 3. Majority baseline | `make majority` | `python -m src.train_majority` | `results/metrics/majority_full.json` |
| 4. TF-IDF + LR (3 input modes) | `make tfidf` | `python -m src.train_tfidf --mode full`<br>`python -m src.train_tfidf --mode claim_only`<br>`python -m src.train_tfidf --mode evidence_only` | `results/metrics/tfidf_lr_*.json`, `results/models/tfidf_lr_*.joblib` |
| 5. SBERT + LR (3 input modes) | `make sbert` | `python -m src.train_sbert --mode full`<br>`python -m src.train_sbert --mode claim_only`<br>`python -m src.train_sbert --mode evidence_only` | `results/metrics/sbert_lr_*.json`, `results/models/sbert_lr_*.joblib`, `data/embeddings/*.npy` |
| 6. Comparison and significance tests | `make compare` | `python -m src.compare` | `results/tables/main_comparison.csv`, `per_class_f1.csv`, `ablation.csv`, `mcnemar.json`, `bootstrap_diff.json`, `verdict.md` |
| 7. Comparison figures | `make figures` | `python -m src.figures` | `results/figures/comparison_*.png`, `cm_*.png`, `sbert_umap_claims.png` |
| 8. Error analysis | `make errors` | `python -m src.error_analysis` | `results/error_analysis/` |
| 9. Refresh README results block | `make readme` | `python -m src.readme_results` | the Results section below |
| 10. Build the static site | `make site` | `python site/build_site.py` | `docs/` |
| 11. Unit tests | `make test` | `pytest -q` | 18 tests should pass |

Notes:

- **Data is included.** The official AVeriTeC train (3,068 claims) and dev (500 claims) files are committed in `data/raw/`, so step 1 does not download anything. See [`data/README.md`](data/README.md).
- **Sentence-BERT model.** The first run of step 5 downloads `sentence-transformers/all-MiniLM-L6-v2` (about 90 MB) from Hugging Face and caches it. Embeddings are then cached in `data/embeddings/`, so the second and third SBERT modes reuse them.
- **Determinism.** The random seed is 42 everywhere. Training scripts skip work whose outputs already exist; add `--force` to recompute (for example `python -m src.train_tfidf --mode full --force`). Fitted models (`results/models/*.joblib`) are not committed, so steps 4 and 5 always retrain on a fresh clone.
- **Expected numbers.** After a full run, `results/tables/main_comparison.csv` should match the table in [Results](#results). Preprocessing should report 2,996 train and 487 test claims with class counts Supported 809/111, Refuted 1727/305, Not Enough Evidence 268/33, Conflicting 192/38. The SBERT numbers may differ in the third or fourth decimal on other hardware, because transformer embeddings vary slightly between CPU, CUDA and Apple MPS.
- **Running only Model 1.** Steps 1–4 need no PyTorch work and finish in about two minutes.

## Live demo (Streamlit)

The demo scores a claim and its evidence with both saved full-mode models and shows their probabilities side by side.

```bash
# The demo loads the trained models, so train them first (skip if you ran `make reproduce`)
make data tfidf sbert
# Windows without make: run steps 1, 4 and 5 from the table above

# Start the app
make demo                 # same as: streamlit run app/streamlit_app.py
```

Streamlit prints a local URL (normally http://localhost:8501). In the app:

1. Pick a claim from the **Load an example** menu (claims from the AVeriTeC dev split, with their recorded label), or choose **Custom**.
2. For a custom claim, type the claim and paste the evidence. Separate question-answer pairs with ` [SEP] `, for example `Q: Did X happen? A: No, ... [SEP] Q: Who said it? A: ...`. Free text also works.
3. Click **Check claim**. Both models' predicted verdicts and class probabilities appear side by side.

If a panel says "TF-IDF model not available" or "SBERT model not available", the matching `.joblib` file is missing from `results/models/`; run `make tfidf` or `make sbert` and restart the app.

## Dataset and license

AVeriTeC contains real claims from fact-checking organizations, with questions and answers written by annotators. The official test labels are not public, so this project trains on the official train split and evaluates on the official dev split. The justification field is never used as input, because it states the verdict.

AVeriTeC is released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Use it for non-commercial research and teaching only.

## Method summary

- **Evidence text.** Each annotated question contributes up to three answers formatted as `Q: ... A: ...` (Boolean answers also get their explanation). Pairs are joined with ` [SEP] `.
- **Model 1: TF-IDF + LR.** Separate TF-IDF vectorizers for claim and evidence (sublinear TF, `min_df=2`, up to 50,000 features each, n-gram range tuned over (1,1) and (1,2)), plus a `has_evidence` flag.
- **Model 2: SBERT + LR.** Frozen `all-MiniLM-L6-v2` embeddings. Claim vector `u`, evidence vector `v` = mean of per-pair embeddings, features `[u, v, |u-v|, u*v, has_evidence]` (1,537 dimensions), standardized.
- **Shared classifier.** Multinomial logistic regression with `class_weight="balanced"`, `C` tuned over {0.01, 0.1, 1, 10, 100} with stratified 5-fold CV on macro-F1 (same grid for both models).
- **Evaluation.** Accuracy, macro precision/recall/F1, weighted F1, confusion matrices, 1,000-sample bootstrap CIs, paired bootstrap on the macro-F1 difference and McNemar's test.
- **Ablation.** Each model is also trained on claim only and evidence only.

## Repository layout

```
src/            pipeline code: config, data loading, preprocessing, EDA, models, comparison, figures, error analysis
app/            Streamlit demo (app/streamlit_app.py)
data/raw/       AVeriTeC train.json and dev.json (committed); processed/ and embeddings/ are generated
results/        metrics, predictions, tables, figures, error analysis (models/ is generated, not committed)
notebooks/      01_eda, 02_tfidf, 03_sbert, 04_comparison (display saved results)
tests/          unit tests (pytest)
site/, docs/    static-site generator and the generated site
report/         final report (PDF + LaTeX) and the script that draws its figures
notes/          development notes from each stage
```

To rebuild the report figures after rerunning the pipeline: `python report/make_report_figures.py`.

## Who does what

| Stage | Author | Work |
|---|---|---|
| Stage 1 | Krati Jain | Repository foundation, data download, preprocessing, EDA, majority baseline, TF-IDF + logistic regression, tests, notebooks 01-02, Makefile, README, website generator |
| Stage 2 | Prajakta Jivanrao Ketkar | Sentence-BERT + logistic regression, comparison and statistics, comparison figures, error analysis, Streamlit demo, tests, notebooks 03-04, final site refresh, final report |

## Results

<!-- RESULTS_START -->
Numbers below are read from `results/tables/main_comparison.csv`.

| model | accuracy | macro_precision | macro_recall | macro_f1 | macro_f1_ci_low | macro_f1_ci_high | weighted_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| majority | 0.6263 | 0.1566 | 0.2500 | 0.1926 | 0.1838 | 0.2001 | 0.4824 |
| tfidf_lr | 0.6468 | 0.5721 | 0.4365 | 0.4693 | 0.4041 | 0.5333 | 0.6197 |
| sbert_lr | 0.4949 | 0.3530 | 0.3862 | 0.3596 | 0.3115 | 0.4098 | 0.5157 |

The majority baseline reaches a macro-F1 of 0.1926. TF-IDF + logistic regression reaches a macro-F1 of 0.4693. Sentence-BERT + logistic regression reaches a macro-F1 of 0.3596. The macro-F1 difference (SBERT minus TF-IDF) is -0.1095 with a 95% bootstrap interval of [-0.1796, -0.0392]. McNemar's test on paired correctness gives p = 1.38e-07. SBERT is worse than TF-IDF at alpha = 0.05.
<!-- RESULTS_END -->

## Limitations

- Some Not Enough Evidence annotations use stock phrases such as "no answer could be found". A model can latch onto that shortcut instead of weighing the claim.
- The minority verdicts, especially Conflicting Evidence/Cherrypicking, have less support than Supported and Refuted (33 and 38 test claims).
- Evidence is human-annotated question-answer text, not documents retrieved by the system. Results do not measure open-web retrieval.
- Nothing here is a claim of real-world truth detection. The dev split is a research benchmark.

## Ethics

Use the outputs as decision support: a second view over a claim and its evidence, with the model's confidence shown beside it. Do not treat a verdict as a fact, and do not use the dataset or models for commercial fact-checking. The non-commercial AVeriTeC license applies.

## Team

- Krati Jain
- Prajakta Jivanrao Ketkar

Course: CMPE 257 Machine Learning, San José State University.

## GitHub Pages

The static site is written to `docs/`.

1. On GitHub, open **Settings → Pages**.
2. Under **Build and deployment**, choose **Deploy from a branch**.
3. Select branch `main` and folder `/docs`, then save.

Opening `docs/index.html` locally also works, because asset links are relative.

## References

- Schlichtkrull, Guo, Vlachos. *AVeriTeC: A Dataset for Real-world Claim Verification with Evidence from the Web.* NeurIPS Datasets and Benchmarks, 2023. arXiv:2305.13117.
- Reimers and Gurevych. *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP 2019.
- Thorne, Vlachos, Christodoulopoulos, Mittal. *FEVER: a Large-scale Dataset for Fact Extraction and VERification.* NAACL 2018.

## Related repositories

- https://github.com/MichSchli/AVeriTeC
- https://huggingface.co/chenxwh/AVeriTeC
- https://huggingface.co/datasets/pminervini/averitec
- https://github.com/UKPLab/sentence-transformers
