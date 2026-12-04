# Plot the model predictions

The four panels show how nanopore_5hdc calls cytosines (Cs) on individual reads, how the calls agree with the study labels, and where positive calls occur along two plasmids. All panels use the paper model at its score cutoff of 0.995.

## Generate the figure

From the repository root, run the following on a CPU.

```bash
conda env create -f analysis/environment.yml
conda activate nanopore_5hdc
python analysis/reproduce.py --output runs/predictions
Rscript --vanilla analysis/plot_main.R runs/predictions
```

Open `runs/predictions/model_predictions.pdf` or `runs/predictions/model_predictions.png`. Each panel has a tab-separated table in the same directory. Use a new output directory for each run. For the tables alone, install `analysis/requirements.txt` in Python 3.11 or 3.12 and run the Python command. [Prediction figure PDF](reference/model_predictions.pdf)

## Read the panels

Barcodes 93, 94 and 95 are Samples 1, 2 and 3. Neg uses barcode 92 genomic reads, barcodes 92 and 15 for pET28a, and barcodes 92 and 16 for TK. Neg and Sample 3 use test reads. Samples 1 and 2 use all eligible prediction reads. Sample 1 has no TK observations.

| Panel | Measurement | Output tables |
| --- | --- | --- |
| **a. Calls per read** | Each point is one of 158,359 reads with at least 50 eligible Cs. Its height is the fraction called positive. Labels give the percentage of reads reaching 25% and the total number of eligible reads in each group. | `read_fractions.tsv`, `read_fraction_summary.tsv` |
| **b. Test performance** | Recall and precision measure agreement with the study labels, overall and by DNA source. Points give the model estimates and bars show 95% intervals from 1,000 whole-read bootstrap samples stratified by barcode, DNA source and label. | `test_performance.tsv` |
| **c. Calls by sample** | Sum the model calls and divide by all eligible C observations in the sample and DNA group. Each of the 161,579 reads contributes its eligible Cs, including reads with fewer than 50. | `pooled_counts.tsv` |
| **d. Plasmid profiles** | Sum positive calls and coverage across both strands in each 50-bp window of shared plasmid sequence on the Sample 3 reference. Plot their ratio at the midpoint of each covered window. | `plasmid_profiles_50bp.tsv` |

In Sample 3, 668 of 10,943 eligible reads had at least one-quarter of their Cs called positive. Among all Sample 3 test reads, the called fractions were 2.34% for genomic DNA, 11.54% for pET28a and 3.19% for TK. [Read summaries](reference/read_fraction_summary.tsv) · [Sample counts](reference/sample_DNA_summary.tsv)

## Numerical inputs

| Source | Unit and contents |
| --- | --- |
| [Read counts](source_counts/read_counts.tsv.gz) | One read and DNA source per row. Columns give a read ordinal, barcode, sample, DNA source, eligible C count and model-positive C count. |
| [Test outcomes](source_counts/test_confusion_counts.tsv) | One row per DNA source, with the model’s true-positive, false-positive, false-negative and true-negative counts against study labels. The plotting workflow derives the overall counts, recall and precision. |
| [Test intervals](reference/test_read_bootstrap.tsv) | Archived lower and upper endpoints for each recall and precision estimate. |
| [Shared plasmid positions](source_counts/shared_plasmid_sites.tsv.gz) | One sample, plasmid, zero-based reference position and strand per row. The two counts give eligible observations and model-positive calls before binning. |
| [Test score distribution](source_counts/test_scores.json) | Model score histograms, medians and threshold counts by study label for the README score plot. |

The original study archive can regenerate the read counts, test outcomes and shared plasmid counts. [Study archive](../docs/DATA.md#raw-study-reads) · [Source paths](../provenance/figure_sources.json)

```bash
export STUDY_ROOT=/path/to/study-archive
python analysis/export_counts.py --study-root "$STUDY_ROOT" --output runs/exported-counts
python analysis/reproduce.py --source runs/exported-counts --output runs/from-archive
```
