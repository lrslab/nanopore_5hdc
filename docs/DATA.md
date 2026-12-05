# Data for the paper and model

## Files included in the repository

For the main figure, `read_counts.tsv.gz` gives the number of eligible cytosines (Cs) and positive model calls on each read. Panel **a** shows the fraction called positive on reads with at least 50 eligible Cs. Panel **b** pools counts from all reads by sample and DNA source. Panel **c** uses `shared_plasmid_sites.tsv.gz` to calculate the positive fraction in each covered 50-bp window along the plasmids. [Prediction data and figure](../analysis/README.md)

The test performance table reports recall and precision from the labeled test counts, together with their archived 95% confidence intervals. The score distribution in the README uses a histogram of the model’s test scores grouped by study label. [Test performance and score distribution](VALIDATION.md)

Both trained models and the signal normalization table are included. The prediction example generates its own POD5 signal file and matching BAM. To analyze new reads, supply the same two file types from your sequencing run. [Prediction example](PREDICTION.md)

## Get the training data

Request the prepared study input archive dated 20 November 2026 from the study authors. This 2.83 GB download expands to 10.60 GB. Place the download in a study directory alongside the repository, for example `../nanopore_5hdc-study/`. From the repository root, extract it into that study directory.

```bash
study_dir=../nanopore_5hdc-study
tar -xzf "$study_dir"/*-study-inputs-20261120.tar.gz -C "$study_dir"
```

The archive creates `data/` inside the study directory. The training guide uses `../nanopore_5hdc-study/data` as the input path. The final fit and calibration use its `fit/` subdirectory. [Train the model](TRAINING.md#train-on-the-prepared-data)

| Folder | Contents | When to use it |
| --- | --- | --- |
| `fit/` | Current, sequence and timing arrays, target positions and labeled sites | Train and calibrate a model |
| `evaluate/` | Individual site scores on the calibration and test reads | Recalculate the paper model’s recall and precision |
| `folds/` | Read assignments for five development folds | Repeat the selection of the training epoch |
| `estimate/` | Sequence contexts and read metadata | Rebuild the splits and estimate current augmentation |
| `raw-index/` | Ordered index linking feature rows to cytosines on reads | Rebuild the arrays from the raw study reads |

For a two-part download, place both parts in the study directory and extract them together.

```bash
study_dir=../nanopore_5hdc-study
cat "$study_dir"/*-study-inputs-20261120.tar.gz.part00 "$study_dir"/*-study-inputs-20261120.tar.gz.part01 | tar -xz -C "$study_dir"
```

## Raw study reads

To start from the original electrical signals, request the raw study archive separately from the authors. This workflow uses the POD5 files, move-bearing BAMs, reference sequences and read catalogue, including the supplemental plasmid controls. The training guide shows how to rebuild the feature arrays or score one study cohort. [Raw study workflow](TRAINING.md#work-from-the-raw-study-archive) · [Input file inventory](../provenance/training_inputs.json)
