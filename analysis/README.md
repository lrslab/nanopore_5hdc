# Plot the model predictions

The three panels show the fraction of eligible cytosines (Cs) that nanopore_5hdc calls positive per read, by sample and along each plasmid. A model score of 0.995 or higher gives a positive call.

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
| **a. Calls per read** | Each point is one of 158,359 reads with at least 50 eligible Cs. Its height is the fraction called positive. Labels give the percentage of reads at or above the dashed line (25% of Cs called positive) and the number of eligible reads in each group. | `read_fractions.tsv`, `read_fraction_summary.tsv` |
| **b. Calls by sample** | Sum the positive calls and divide by all eligible C observations in the sample and DNA group. Each of the 161,579 reads contributes its eligible Cs, including reads with fewer than 50. | `pooled_counts.tsv` |
| **c. Plasmid profiles** | Sum positive calls and coverage across both strands in each 50-bp window of shared plasmid sequence on the Sample 3 reference. Plot their ratio at the midpoint of each covered window. | `plasmid_profiles_50bp.tsv` |

In Sample 3, 668 of 10,943 eligible reads had at least one-quarter of their Cs called positive. Among all Sample 3 test reads, the called fractions were 2.34% for genomic DNA, 11.54% for pET28a and 3.19% for TK. [Read summaries](reference/read_fraction_summary.tsv) · [Sample counts](reference/sample_DNA_summary.tsv)

## Numerical inputs

| Source | Unit and contents |
| --- | --- |
| [Read counts](source_counts/read_counts.tsv.gz) | One read and DNA source per row. Columns give a read ordinal, barcode, sample, DNA source, eligible C count and model-positive C count. |
| [Shared plasmid positions](source_counts/shared_plasmid_sites.tsv.gz) | One sample, plasmid, zero-based reference position and strand per row. The two counts give eligible observations and model-positive calls before binning. |

To regenerate the two input tables and draw the figure from the original study archive, run the commands below. [Study archive](../docs/DATA.md#raw-study-reads) · [Source paths](../provenance/figure_sources.json)

```bash
export STUDY_ROOT=/path/to/study-archive
python analysis/export_counts.py --study-root "$STUDY_ROOT" --output runs/exported-counts
python analysis/reproduce.py --source runs/exported-counts --output runs/from-archive
Rscript --vanilla analysis/plot_main.R runs/from-archive
```
