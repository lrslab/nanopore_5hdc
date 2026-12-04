# Predict modified cytosines in a read

The caller takes two files that describe the same sequencing reads. **POD5** contains the measured electrical signal. A **BAM with a move table** contains the DNA sequence called by Dorado and the timing that connects its bases to the signal. The output has one row for each cytosine the model scores.

## Run the two-read example

The example creates both inputs and runs on a CPU. Use Python 3.11 or 3.12. From the repository directory, create an environment with your installed Python version.

```bash
python3.11 -m venv .venv/predict
source .venv/predict/bin/activate
python -m pip install -r requirements.txt
python examples/smoke_test.py --output-dir example-output
```

Open `example-output/calls.tsv`. You should see **67 scored cytosines and 6 positive calls** across the two example reads. On the first read, these two sites fall on opposite sides of the paper model’s cutoff. Scores below are rounded for display.

| `query_C_pos0` | `probability` | `threshold` | `called_modified` |
| ---: | ---: | ---: | ---: |
| 10 | 0.9931 | 0.995 | 0 |
| 13 | 0.9956 | 0.995 | 1 |

`query_C_pos0` counts from zero along the sequenced strand, so position 13 is the fourteenth base. `probability` is the model’s positive-class score. A score at or above `threshold` gives `called_modified = 1`. To score just these two Cs with the prediction command, use the first read’s ID and their query positions.

```bash
python scripts/predict.py --bam example-output/moves.bam --pod5 example-output/reads.pod5 \
    --read-id 00000000-0000-4000-8000-000000000001 --positions 10,13 \
    --output example-output/two-sites.tsv
```

In each row, `read_id` identifies the molecule and `model` gives the path to the weights file. For aligned bases, `reference_name`, `reference_pos0` and `strand` locate the call on the reference. Reference positions also count from zero. A reverse-strand query C pairs with a reference G.

## Predict on your reads

Replace `moves.bam` and `reads/` with your BAM and POD5 paths. The caller accepts a single POD5 file or searches a directory recursively. It uses the basecalled sequence, move table and signal scaling to compute its own modification scores.

```bash
python scripts/predict.py --bam moves.bam --pod5 reads/ --output calls.tsv
```

Use primary BAM records with the same read IDs as the POD5, full A/C/G/T basecalls and Dorado tags `mv`, `ts`, `ns`, `sm` and `sd`. The study used unsplit reads with a move stride of 6. Each target C needs four flanking bases on each side. The default command scores eligible Cs in aligned and unaligned reads. [Study basecalling command](TRAINING.md#basecall-the-study-reads)

| To change the prediction | Add these options |
| --- | --- |
| Score one read or selected Cs on it | `--read-id UUID`, optionally with `--positions 10,13` |
| Score a list of reads | `--read-ids ids.txt` with one read ID per line |
| Keep sites matching the reference | `--reference reference.fa` using the FASTA used for alignment |
| Fold repeated alignments on a circular contig onto one copy | `--reference reference.fa --circular-contig CONTIG` using a single-copy FASTA |
| Use a GPU | `--device cuda` with a CUDA-enabled PyTorch installation |
| Use the retrained model | `--model models/reproducible-refit/model.pt` |

Keep the model file together with its `calibration.json` (paper model) or `refit_calibration.json` (retrained model). For a standalone checkpoint, supply its cutoff with `--threshold`. The study analysis also selects reads by sample and applies reference and control-motif filters. [Run the study cohorts](TRAINING.md#predict-the-original-study-cohorts-from-raw-inputs)
