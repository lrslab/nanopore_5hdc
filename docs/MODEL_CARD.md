# How nanopore_5hdc scores a cytosine

nanopore_5hdc takes a short window of nanopore current around a basecalled cytosine and scores how closely its signal resembles the positive sites used for training. The output column `probability` is the positive-class score. Each model uses one threshold across all reads and DNA sources.

## Study labels

The study summed Dorado’s scores for 5-methylcytosine (5mC) and 5-hydroxymethylcytosine (5hmC) to select examples of a single modified-C class. A positive call on an unlabeled site is a prediction of that combined class.

| Read group | How it was used |
| --- | --- |
| Sample 3 (barcode 95) | Select reads with at least 50 Dorado-scored Cs and at least 25% of those Cs scoring ≥0.8. On these reads, individual eligible Cs scoring ≥0.8 supply positive labels. Other Cs on barcode 95 reads are unlabeled. |
| Negative controls | Eligible Cs supply negative labels. The *E. coli* genome control is barcode 92, the pET28a controls are barcodes 92 and 15, and the TK plasmid controls are barcodes 92 and 16. |
| Samples 1 and 2 (barcodes 93 and 94) | Apply the trained model to these reads for the figure. Barcode 96 was excluded from the study cohorts. |

The two main sequencing batches came from one library. The split assigns each original read and all of its sites to one of training, calibration or test. Precision and recall describe agreement with the labels above on reads from this study. [Test results and threshold selection](VALIDATION.md)

## Sites included in the study

Each target has four canonical bases on either side. In aligned reads the target matches a reference C on the forward strand or G on the reverse strand. The references are the *E. coli* genome NC_012971.2 and the plasmids pET21b-TK and pET28a-dCTPase-hydroxylase.

For barcode 92 TK and barcodes 15 and 16 plasmid controls, the analysis masks both Cs in CCWGG (W is A or T) if that motif occurs in the read or in its strand-oriented reference. Barcode 92 genomic and pET28a controls retain these sites. On circular plasmids, the study counts the first eligible hit when a read covers the same reference position more than once. The study cohort command applies these rules. [Predict the study cohorts](TRAINING.md#predict-the-original-study-cohorts-from-raw-inputs)

## Inputs to the network

The network has 801,618 trainable parameters. Convolutional layers process current and sequence, then three Transformer blocks combine the features. The network returns two logits at the target frame. The predictor applies softmax and reports the positive-class score. In the table, `B` is the number of target Cs in a batch.

| Input | Tensor shape and type | What it contains |
| --- | --- | --- |
| Current | `(B, 1, 384)`, float32 | 384 raw current samples after signal normalization |
| Sequence | `(B, 36, 64)`, float32 | Nine-base contexts aligned to 64 time frames, with four channels per base |
| Timing | `(B, 2, 64)`, float32 | Time spent on the base and the relative position within that base’s signal |
| Focus | `(B,)`, int64 | Index of the frame containing the target C |

## Asset provenance

The model used in the paper is `model.pt`. Its cutoff is 0.995. The independently trained model in `models/reproducible-refit/` uses the same architecture with deterministic training and a cutoff of 0.993661642074585. Both use weights learned from scratch. [Paper model threshold](../calibration.json) · [Retrained model threshold](../models/reproducible-refit/refit_calibration.json)

The nine-base normalization table comes from Oxford Nanopore Technologies’ `dna_r10.4.1_e8.2_400bps_sup@v5.2.0_5mC_5hmC@v2` model. The code reads the Dorado `refine_kmer_levels.tensor` values from the bundled NumPy array. [Dorado v2.1.1](https://github.com/nanoporetech/dorado/releases/tag/v2.1.1) · [Dorado license](../provenance/Dorado-LICENCE.txt)
