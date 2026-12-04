# nanopore_5hdc

nanopore_5hdc scores individual cytosines (Cs) on Oxford Nanopore DNA reads using electrical current, sequence context and base timing. The trained model returns one score and one positive or negative call for each eligible C. The repository includes the model weights, training and prediction code, and the counts used to plot its predictions.

[Training and prediction methods](docs/METHODS.md) · [How training works](#how-training-works) · [Predict on reads](#how-prediction-works) · [Plot the model predictions](#plot-the-model-predictions)

## How training works

Each training example was a C on one read. Eligible Cs had four canonical bases on each side and matched a reference C on the forward strand or G on the reverse strand.

1. **Select positive examples from Sample 3 (barcode 95).** We summed Dorado’s 5-methylcytosine (5mC) and 5-hydroxymethylcytosine (5hmC) scores at each C. A read qualified if it had at least 50 Dorado-scored Cs and at least 25% of them had a combined score ≥0.8. On qualifying reads, eligible Cs scoring ≥0.8 supplied the positive labels. All other Sample 3 Cs remained unlabeled.
2. **Select negative examples from the controls.** We used eligible Cs from barcode 92 for the *E. coli* genome, barcodes 92 and 15 for pET28a, and barcodes 92 and 16 for the TK plasmid. Samples 1 and 2 (barcodes 93 and 94) contributed reads for prediction. [Study labels and site filters](docs/MODEL_CARD.md#study-labels)
3. **Split by original parent read.** We assigned about 72% of parents to training, 8% to calibration and 20% to testing, keeping all sites from each parent together. For training, we sampled up to 32 negative Cs per genomic read and 128 per plasmid read. The final fit used **281,494 positive and 2,276,297 negative C observations from 69,863 reads**. [Training counts by barcode and DNA source](provenance/fit_cohort.tsv)
4. **Train the network.** We trained the CNN–Transformer for 94 epochs, the median selected in five-fold cross-validation. Batches balanced DNA sources and labels. Training used cross-entropy loss, AdamW and read-level current augmentation. After the first five epochs, each batch also included high-scoring training negatives. [Training method](docs/TRAINING.md#training-method)

### Run training

On a Linux machine with a CUDA GPU, install the training environment and extract the prepared archive into a study directory alongside the repository. The archive is available from the study authors. Run the commands below from the directory containing `model.pt`. [Get the training data](docs/DATA.md#get-the-training-data) · [Install the training environment](docs/TRAINING.md#train-on-the-prepared-data)

```bash
export STUDY_DATA=../nanopore_5hdc-study/data
python training/train.py --data "$STUDY_DATA" --output runs/refit --final
python training/compare_refit.py --data "$STUDY_DATA" --model runs/refit/final/model.pt \
    --partition test --output runs/refit-comparison.json
```

The first command writes `runs/refit/final/model.pt` and its `refit_calibration.json`. The second reports test performance at both the new model’s calibrated cutoff and the paper’s 0.995 cutoff. The diagram shows how the refit uses each read partition.

![Refit workflow. About 72% of parent reads train the weights, 8% provide calibration reads for the new cutoff, and 20% provide test reads for evaluation.](docs/figures/training-flow.svg)

| Model | Default score cutoff | Labeled positive Cs recovered on the test reads (recall) |
| --- | ---: | ---: |
| Paper model, `model.pt` | 0.995 | 71,047 / 75,270 (94.39%) |
| Retrained model supplied in `models/reproducible-refit/model.pt` | 0.993661642074585 | 71,095 / 75,270 (94.45%) |

## How prediction works

1. **Find each C in the signal.** Match a read’s raw electrical signal in POD5 to its basecalled sequence in BAM by read ID. Dorado’s move table in the BAM connects base positions to signal samples. The caller selects Cs with four A/C/G/T bases on each side.
2. **Score the target.** For each C, extract a window of **384 normalized current samples**. These span **64 frames of six samples**. Each frame has a nine-base sequence context and two timing features describing how long the base lasted and how far through it the frame falls. Convolutional layers encode these inputs and three Transformer blocks combine information across the window. At the frame where the target C starts, the network returns two class scores. Softmax converts them to the positive-class `probability`. [Network inputs and architecture](docs/MODEL_CARD.md#inputs-to-the-network)
3. **Write one call per site.** The predictor reads the cutoff stored with the chosen model. A site gets `called_modified = 1` when its score is at or above that cutoff and `0` otherwise. The output records the read ID, the zero-based C position on that read, the score, the cutoff and the call. Aligned sites also have reference coordinates.

### Why the paper uses 0.995

The paper model calls a C modified when its score is **at least 0.995**, using the same cutoff for the genome and both plasmids. On the study test reads, raising the cutoff from 0.99 to 0.995 reduced positive calls in the negative controls from 6,542 to 4,934. Precision rose from 91.65% to **93.51%**, while recall went from 95.44% to **94.39%**. At the stricter cutoff of 0.999, recall fell to 85.61%. [Counts and performance at each cutoff](docs/VALIDATION.md#how-the-cutoff-changes-the-calls)

![Test score distributions by study label. The negative-control median is 0.000086 and the labeled-positive median is 0.999645. The vertical line marks the paper cutoff of 0.995.](docs/figures/test-score-distribution.png)

Each row shows the percentage of its group in each score bin. The horizontal scale expands both ends to show the peaks. Among the negative controls, 98.90% of Cs scored below 0.01.

### Try two reads on a CPU

From the repository directory, use Python 3.11 or 3.12 to run the example. It generates matching POD5 and BAM files and writes **67 scored Cs, including 6 positive calls**, to `example-output/calls.tsv`.

```bash
python3.11 -m venv .venv/predict
source .venv/predict/bin/activate
python -m pip install -r requirements.txt
python examples/smoke_test.py --output-dir example-output
```

On the first synthetic read, Cs at positions 10 and 13 share the same 384-sample window. These two sites illustrate a close decision on each side of 0.995. The model reads out their scores at different frames. The line connects the median current of the six samples in each frame. The shading spans their observed range. [Plot the example window](examples/plot_prediction_window.py)

![Normalized example current over 64 frames. The cytosine at read position 10 starts in frame 25, and the one at position 13 starts in frame 30.](docs/figures/prediction-window.svg)

The table pairs the target frames from the move table with four columns from `calls.tsv`.

| `query_C_pos0` | Target frame | `probability` (rounded) | `threshold` | `called_modified` |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 25 | 0.9931 | 0.995 | 0 |
| 13 | 30 | 0.9956 | 0.995 | 1 |

### Predict on your own reads

Replace `moves.bam` with your move-bearing BAM and `reads/` with the matching POD5 file or directory. This command uses the paper model. To use the model you trained, add `--model runs/refit/final/model.pt` and keep its calibration file beside it. [BAM tags, reference matching and prediction options](docs/PREDICTION.md#predict-on-your-reads)

```bash
python scripts/predict.py --bam moves.bam --pod5 reads/ --output calls.tsv
```

## Plot the model predictions

The main figure shows where the model calls Cs positive at a score of 0.995 or higher. Panel **a** shows the positive fraction on each read, **b** pools all eligible C observations within each sample and DNA source, and **c** shows the positive fraction in 50-bp windows along pET28a and TK. To draw it from the included counts, run the following from the repository directory on a CPU with Conda installed.

```bash
conda env create -f analysis/environment.yml
conda activate nanopore_5hdc
python analysis/reproduce.py --output runs/predictions
Rscript --vanilla analysis/plot_main.R runs/predictions
```

Open `runs/predictions/model_predictions.pdf` or `runs/predictions/model_predictions.png`. The same directory holds the numerical tables. [Prediction figure PDF](analysis/reference/model_predictions.pdf) · [Panel definitions and data](analysis/README.md)

![Percentages of Cs called positive on individual reads, across samples and along the pET28a and TK plasmids.](analysis/reference/model_predictions.png)
