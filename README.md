# Multimodal GNN: early discharge prediction on MIMIC-IV + MIMIC-IV-ECG

**Task.** At hour 48 of an admission, predict whether the patient is discharged within the next
24 hours (total length of stay ≤ 72 h). Only admissions still in hospital at hour 48 are eligible.

**Model (ST-SAGE).** One node per admission in a patient-similarity graph. Two branches, ECG and
EHR, each: per-step features -> linear projection -> GraphSAGE mean aggregation at every step
(shared weights) -> + Time2Vec encoding of the step's real time (hours since admission) -> small
causal Transformer over the steps -> attention pooling. The two branch vectors are concatenated and
an MLP gives one logit. ECG steps are the most recent ECGs before hour 48, each encoded once by a
frozen pretrained encoder (PCLR by default); EHR steps are two 24-hour bins of labs, medications and demographics.

## Files

| file | what it does |
|---|---|
| `build_cohort.py` | cohort, labels, patient-level splits, ECGs matched to each admission |
| `extract_ecg_features.py` | one embedding per ECG from a frozen encoder (PCLR by default, or MERL) |
| `extract_ehr_features.py` | labs / medications / demographics per 24-h bin, hour-48 cutoff |
| `train.py` | train and evaluate on the train / val / test split |
| `cv.py` | repeated patient-level CV, ablation arms, controls, baselines, reliance tests |
| `stsage/model.py` | ST-SAGE in plain PyTorch (sparse GraphSAGE, Time2Vec, temporal encoders, pooling) |
| `stsage/graph.py` | similarity graph (Gaussian kernel; top-percent or kNN), homophily |
| `stsage/data.py` | node arrays (ECG sequences + hours, EHR bins), training-set scaling |
| `stsage/engine.py` | full-batch training, early stopping, prediction, input perturbations |
| `stsage/ecg_encoders.py` | PCLR (default) and MERL encoders, WFDB reading |
| `stsage/common.py`, `stsage/config.py` | shared helpers, command-line options, run configuration |
| `stsage/stats.py`, `stsage/baselines.py` | metrics, patient-level bootstrap, Holm; LR / GBM baselines |

## Data

Requires credentialed PhysioNet access to MIMIC-IV and MIMIC-IV-ECG. No data or derived files are
included, and outputs under `out/` must not be shared (PhysioNet data use agreement).

## Setup

```bash
pip install -r requirements.txt

# PCLR weights (Diamant et al., PLOS Comput Biol 2022), 25.7 MB
wget -O PCLR.h5 https://media.githubusercontent.com/media/broadinstitute/ml4h/master/model_zoo/PCLR/PCLR.h5
sha256sum PCLR.h5   # 50ca4fe3dd60c83d92eb4cd96cab4204e48193d6d42ee1704b758ab58675c9be
```

PCLR is a 1-D convolutional ResNet over the raw 12-lead signal (10 s in millivolts, 4,096 samples
per lead), pretrained with patient-contrastive learning on over 3 million ECGs; each ECG becomes a
320-number vector. The weights are released in the ml4h repository (GPL-3.0) as a Keras file, so
the ECG extraction step uses TensorFlow (preinstalled on Kaggle). Everything else is PyTorch.

MERL (Liu et al., ICML 2024) was added later as an alternative encoder for comparison:
`--encoder merl --repo <clone of github.com/cheliu-computation/MERL-ICML2024> --checkpoint <MERL weights>`.
It uses the MIMIC lead order, a per-lead z-score and mean-pools the encoder's feature map.
Note: MERL was pretrained on MIMIC-IV-ECG, so its encoder has seen these recordings; PCLR was
trained on a separate hospital system.

## Run

```bash
M=/path/to/mimic-iv           # contains hosp/
E=/path/to/mimic-iv-ecg       # contains record_list.csv
O=./out

python build_cohort.py --mimic_dir $M --ecg_dir $E --out_dir $O/cohort
python extract_ecg_features.py --ecg_dir $E --cohort_dir $O/cohort --out_dir $O/ecg_pclr --checkpoint ./PCLR.h5
python extract_ehr_features.py --mimic_dir $M --cohort_dir $O/cohort --out_dir $O/ehr

D="--cohort_dir $O/cohort --ecg_emb_dir $O/ecg_pclr --ehr_dir $O/ehr"
python train.py $D --out_dir $O/run_main
python cv.py $D --out_dir $O/cv --folds 5 --repeats 3 --perturb
```

Outputs: `cohort/cohort.csv` + `cohort_ecgs.csv`, one `.npy` per ECG, `ehr/ehr_features.npz`,
`run_main/metrics.json` + `predictions.csv`, and `cv/report.md` (arm comparisons and reliance tests).

ECG extraction resumes where it stopped. For more than ~15,000 admissions use
`--edge_method knn --knn_k 15`: the top-percent graph needs every pairwise distance and gives each
node about 15% of the cohort as neighbours. On small cohorts use `--folds 3` if a fold ends up with
no positives.

Useful switches: `--no_time_enc` (step order only), `--time_position before_graph`,
`--t_model tcn|mlp`, `--pool last|mean`, `--edge_method none`, `--modalities ehr`,
`cv.py --arms ...` (see the list at the top of `cv.py`).

## Design notes

* EHR bins are 24-hour blocks from admittime; events up to 12 hours before admission go into the
  first bin. A lab result counts only if it was stored by hour 48 (`storetime`).
* Lab state has three levels (not measured / normal / abnormal). The lab panel is the 50 tests and
  the medication list the 100 drug names most common in training admissions.
* ECG embeddings and numeric EHR columns are z-scored with training-set statistics.
* Splits are patient-level: all admissions of a patient share one split or fold.

## References

- Hamilton et al. 2017 (GraphSAGE)
- Kazemi et al. 2019 (Time2Vec)
- Diamant et al. 2022 (PCLR)
- Liu et al. 2024 (MERL)
- Johnson et al. 2023 (MIMIC-IV)
- Gow et al. 2023 (MIMIC-IV-ECG)