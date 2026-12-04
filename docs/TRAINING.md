# Train and evaluate nanopore_5hdc

Use the prepared study data to train a model from scratch and calculate its prediction threshold. The paper model is `model.pt`. The trained reference model for this recipe is `models/reproducible-refit/model.pt`.

## Train on the prepared data

Obtain the training archive from the authors and unpack it into a study directory alongside the repository. The examples use `../nanopore_5hdc-study/data`, with `fit/sites.parquet` and four feature arrays in its `fit/` subdirectory. The final fit and its threshold calculation use this folder. [Get the training data](DATA.md#get-the-training-data)

Use a Linux machine with an NVIDIA CUDA GPU. The trainer holds all four arrays on one GPU. On the study setup, 94 epochs took about seven minutes using an RTX 5090, Python 3.12.3 and PyTorch 2.8.0 with CUDA 12.8. Run the following from the directory containing the repository’s `model.pt`. [Study software versions](../provenance/server_environment.json)

```bash
export STUDY_DATA=../nanopore_5hdc-study/data
python3.12 -m venv .venv/train
source .venv/train/bin/activate
python -m pip install torch==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-training.txt
python training/train.py --data "$STUDY_DATA" --output runs/refit --final
```

Open `runs/refit/final/`. The trained weights are in `model.pt`, the cutoff is in `refit_calibration.json` and `training_history.tsv` contains the loss for each epoch. To score reads with your model, add `--model runs/refit/final/model.pt` to the prediction command. Use a new run directory for each fit. [Predict on reads](PREDICTION.md#predict-on-your-reads)

## Evaluate your trained model

The training command sets the cutoff using 30,176 positive Cs on 207 reserved calibration reads. It takes the highest score threshold that calls at least 27,870 of those Cs, the number called by the paper model at 0.995. The bundled retrained model selected 0.993661642074585. If you already have trained weights and want to run this step separately, use `python training/calibrate_refit.py --data "$STUDY_DATA" --model runs/refit/final/model.pt`. [Calibration rule](../config/refit_calibration.json)

```bash
python training/compare_refit.py --data "$STUDY_DATA" --model runs/refit/final/model.pt \
    --partition test --output runs/refit-comparison.json
python training/evaluate.py --data "$STUDY_DATA" --output runs/paper-metrics.tsv
```

In `runs/refit-comparison.json`, `scores.refit_calibrated` reports your model at its own cutoff and `scores.refit` reports it at 0.995. For the bundled retrained model these settings give 94.45% and 94.04% recall, respectively. Recall uses all labeled test positives. The comparison estimates precision using sampled negatives weighted by the inverse of their sampling probabilities. The second command uses the complete study scores in `data/evaluate/` to calculate the paper model’s recall and precision. [Study and retrained model results](VALIDATION.md)

## Training method

Sample 3 (barcode 95) supplied the positive examples. A read qualified if it had at least 50 Dorado-scored Cs and the sum of the Dorado 5mC and 5hmC scores was ≥0.8 at ≥25% of those Cs. Within qualifying reads, eligible Cs with a combined score ≥0.8 were labeled positive. Other Sample 3 Cs remained unlabeled. The genomic and plasmid controls supplied the negatives. [Control barcodes and site eligibility](MODEL_CARD.md#study-labels)

For the final fit, we sampled up to 32 negative Cs per genomic read and 128 per plasmid read. The resulting training set contained 281,494 positive and 2,276,297 negative C observations from 69,863 reads. The optimizer is AdamW with learning rate 0.0003, weight decay 0.001, batch size 256 and 256 updates per epoch. Training balances DNA source and class. After epoch five, half of each batch’s negatives come from the training negatives that the current model scores highest. [Training counts](../provenance/fit_cohort.tsv) · [Training protocol](../config/protocol.json)

The initialization seed is 2026111010. PyTorch uses deterministic CUDA operations. Each epoch, half of the training reads on average retain their measured current. For the others, the trainer samples one scale and offset per read and applies them to all its sites. The final scale range is 0.97087–1.03 and the offset range is approximately ±0.02416 in normalized current units. Calibration and prediction use the measured current. [Final augmentation settings](../config/augmentation_final.json)

### Repeat five-fold model development

The study grouped sites by parent read, reserving about 20% of parents for testing and 8% for calibration. It divided the remaining parents into five development folds, stratified by barcode, contig, sequencing run and positive-read candidacy. The outer split seed is 2026111001 and the fold seed is 2026111002. To reconstruct the assignments and estimate the augmentation ranges from training controls, run the following.

```bash
python training/rebuild_folds.py --data "$STUDY_DATA" --output runs/rebuilt-folds
python training/estimate_augmentation.py --data "$STUDY_DATA" --output runs/estimated-amplitudes
```

Each fold uses an inner validation set to select the epoch with the highest weighted recall at 95% precision, with at least 100 weighted true positives. Weighted average precision breaks ties. The five study folds selected epochs 79, 57, 94, 94 and 109. Their median gives the 94 epochs used by `--final`. To repeat epoch selection and fit a final model using your five results, run the following commands.

```bash
set -e
for fold in 0 1 2 3 4; do
    python training/train.py --data "$STUDY_DATA" --output runs/development --fold "$fold"
done
python training/train.py --data "$STUDY_DATA" --output runs/development --from-folds
```

## Work from the raw study archive

This route uses the original POD5 files, BAMs, barcode references and read catalogue. Set `STUDY_ROOT` to the directory containing the study folders listed in the input inventory. If you have this archive, you can assemble the prepared inputs locally. [Study archive contents](DATA.md#raw-study-reads) · [Input inventory](../provenance/training_inputs.json)

```bash
export STUDY_ROOT=/path/to/study-archive
export STUDY_DATA=../nanopore_5hdc-study/data
python training/data.py --study-root "$STUDY_ROOT" --data "$STUDY_DATA" --copy \
    --groups fit folds estimate evaluate raw-index
```

### Basecall the study reads

The study used Dorado 2.1.1 with the R10.4.1 E8.2 400 bps SUP v5.2.0 basecaller. The 5mC/5hmC v2 model supplied scores for labeling. For a main-study barcode, use its POD5 directory and its reference FASTA in this command. The move table connects bases in the BAM to samples in the POD5 signal.

```bash
basecall_dir=../nanopore_5hdc-study/basecalls
mkdir -p "$basecall_dir/models"
simplex=dna_r10.4.1_e8.2_400bps_sup@v5.2.0
teacher=dna_r10.4.1_e8.2_400bps_sup@v5.2.0_5mC_5hmC@v2
dorado download --model "$simplex" --models-directory "$basecall_dir/models"
dorado download --model "$teacher" --models-directory "$basecall_dir/models"
dorado basecaller "$basecall_dir/models/$simplex" barcode-pod5/ --device cuda:all \
    --modified-bases-models "$basecall_dir/models/$teacher" --modified-bases-threshold 0 \
    --emit-moves --disable-read-splitting --min-qscore 0 --no-trim \
    --reference barcode-reference.fasta > "$basecall_dir/barcode.moves.bam"
```

### Rebuild the feature arrays

Each labeled row in `sites.parquet` includes `chunk_index`, which locates that site in the four arrays. The extraction index contains 3,918,180 rows, of which 3,549,514 carry supervised labels across training, calibration and test. At the same index, the arrays supply 384 current samples, a 9-by-64 sequence encoding, a 2-by-64 timing array and the target frame. [Feature shapes and types](../provenance/feature_validation.json) · [Study label definitions](MODEL_CARD.md#study-labels)

```bash
python training/reextract.py --data "$STUDY_DATA" --study-root "$STUDY_ROOT" --output runs/rebuilt-arrays
```

## Predict the original study cohorts from raw inputs

The cohort predictor selects reads by sample and partition, applies the study’s reference and motif rules, and writes scores for each C, call counts for each read and a summary by contig. For example, this command scores the Sample 3 test plasmid reads with the paper model.

```bash
python scripts/predict_study.py --study-root "$STUDY_ROOT" --barcode 95 \
    --partition test --dna plasmid --output runs/sample3-test-plasmid
```

In `summary.tsv` the two plasmids together have 319 reads, 177,521 eligible Cs and 12,142 positive calls. Use `--partition all` for Samples 1 and 2 (barcodes 93 and 94). Use `calibration` or `test` for barcodes 92 and 95 and the supplemental plasmid controls (15 and 16). These supplemental controls use competitive plasmid alignments and barcode membership records from the raw study archive. [Cohort summaries](../provenance/prediction_summary.tsv)

To calculate recall directly from raw reads for your trained model, score both DNA sources in Sample 3. The final command joins those predictions to the labeled test sites in `$STUDY_DATA/evaluate/test.parquet`.

```bash
for dna in genome plasmid; do
    python scripts/predict_study.py --study-root "$STUDY_ROOT" --barcode 95 --partition test \
        --dna "$dna" --model runs/refit/final/model.pt --output "runs/refit-95-$dna"
done
python training/evaluate_raw_recall.py --data "$STUDY_DATA" --partition test \
    --predictions runs/refit-95-genome runs/refit-95-plasmid --output runs/raw-recall.json
```
