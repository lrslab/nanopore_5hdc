# Model performance

## Recall on the study test reads

At a score cutoff of 0.995, the paper model called **71,047 of 75,270 labeled positive cytosines** and **4,934 of 13,631,346 designated negative cytosines**, giving **94.39% recall** and **93.51% precision**. The positive labels come from Dorado and the negatives from designated controls. The authors selected this cutoff after examining both calibration and test results. [Label definitions](MODEL_CARD.md#study-labels) · [Results by DNA source](../provenance/evaluation_metrics.tsv)

| Model and cutoff | Positives called on calibration reads (of 30,176) | Positives called on test reads (of 75,270) | Test recall |
| --- | ---: | ---: | ---: |
| Paper model at 0.995 | 27,870 | 71,047 | 94.39% |
| Retrained model at 0.995 | 27,730 | 70,782 | 94.04% |
| Retrained model at its calibrated cutoff of 0.993661642074585 | 27,870 | 71,095 | 94.45% |

Training selects the retrained model’s cutoff on 207 reserved calibration reads. At that cutoff it called 1,282 test positives missed by the paper model and missed 1,234 that the paper model called. The net difference was 48 sites, or **0.064 percentage points** in recall. The paired 95% interval was −0.087 to +0.212 percentage points, obtained by resampling the 512 positive test reads. [Retrained model results](../provenance/recall/deterministic_refit_test.json) · [Calibration rule](../config/refit_calibration.json)

### Reproduce the test performance table

From the repository root, activate the analysis environment and run the following command. It calculates recall and precision overall and for each DNA source, and includes the archived 95% intervals. The study obtained the intervals from 1,000 bootstrap resamples of whole reads within barcode, DNA source and label strata. [Analysis environment](../analysis/README.md#generate-the-figure) · [Model outcome counts](../analysis/source_counts/test_confusion_counts.tsv) · [Interval endpoints](../analysis/reference/test_read_bootstrap.tsv)

```bash
python analysis/reproduce.py --test-performance --output runs/test-performance
```

The result is `runs/test-performance/test_performance.tsv`. To regenerate the outcome counts from the original study archive, run `python analysis/export_counts.py --test-performance --study-root "$STUDY_ROOT" --output runs/test-counts` and pass `--source runs/test-counts` to the command above.

## How the cutoff changes the calls

The predictor reports the model’s positive-class softmax score in the `probability` column. The table applies four cutoffs to the same paper-model scores on all labeled study test sites. Recall is the fraction of labeled positives called. Precision is the fraction of calls carrying a positive label.

| Score cutoff | Labeled positives called | Negative control sites called | Recall | Precision |
| ---: | ---: | ---: | ---: | ---: |
| 0.50 | 74,184 | 30,998 | 98.56% | 70.53% |
| 0.99 | 71,838 | 6,542 | 95.44% | 91.65% |
| **0.995** | **71,047** | **4,934** | **94.39%** | **93.51%** |
| 0.999 | 64,435 | 2,159 | 85.61% | 96.76% |

For a score close to the cutoff, the local label frequency answers a different question from precision across all positive calls. Of the 1,429 sites scoring from 0.994 up to, but excluding, 0.996, **595 carried the positive study label (41.64%)**. Precision at 0.995 also includes the many sites concentrated above 0.999. Both quantities describe the study’s mix of Dorado-labeled positives and designated controls. [Study label definitions](MODEL_CARD.md#study-labels)

The plot in the README uses 100 bins equally spaced in log odds. Bin height gives the percentage of sites within each label group. The bundled summary contains the bin counts, class sizes, medians and site counts at each cutoff. To render the plot in the prediction environment, install Matplotlib and run the following commands. [Test score summary](../analysis/source_counts/test_scores.json)

```bash
python -m pip install matplotlib
python analysis/plot_test_scores.py --output runs/test-score-distribution.png
```

With the prepared study data and the figure analysis environment, regenerate the summary directly from the full per-site scores. [Get the study data](DATA.md#get-the-training-data)

```bash
mkdir -p runs
python analysis/summarize_scores.py ../nanopore_5hdc-study/data/evaluate/test.parquet > runs/test-scores.json
```

## Calibration and control reads

For the paper model, precision was 87.99% on the full calibration set. A second analysis excluded one pET28a control read after review of its sample identity and unusually high call count. This removed 665 false calls among 734 designated negative Cs and gave 89.88% calibration precision. Both calibration results appear in `evaluation_metrics.tsv`. The read belonged to the calibration partition. [Calibration populations](../provenance/evaluation_metrics.tsv) · [Excluded read](../provenance/calibration_exclusion.json)

On all 13,447,705 eligible Cs from the barcode 92 test controls, the paper model made 4,903 positive calls (0.03646%) and the calibrated retrained model made 4,943 (0.03676%). Barcode 92 accounts for 98.65% of the negative test sites. For a comparison across all control barcodes, the retraining workflow weights each sampled negative by the inverse of its sampling probability. Estimated precision on that sample was 92.88% for the paper model and 93.65% for the calibrated retrained model. [Full barcode 92 control counts](../provenance/recall/raw_negative_controls.json) · [Weighted estimates](../provenance/recall/deterministic_refit_test.json)

## Reproducing the calls

Starting from POD5 and BAM, the paper model scored 177,521 eligible Cs on 319 Sample 3 test plasmid reads and reproduced the same 12,142 positive calls. For the retrained model, raw-signal inference and inference from the prepared arrays gave the same calls on all 75,270 labeled positive test sites. [Paper model calls](../provenance/cohort_replay.json) · [Retrained model calls](../provenance/recall/raw_positive_replay.json)

Two 94-epoch training runs on separate RTX 5090 GPUs produced identical model parameters, calibration cutoffs and predictions on the 708,225 indexed test sites. The training guide gives the software versions and commands for this comparison. [Train and evaluate a model](TRAINING.md) · [Training run comparison](../provenance/recall/determinism.json)
