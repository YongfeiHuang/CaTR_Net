# CaTR-Net: Pre-Window Channel-Temporal Recalibration for MI-EEG Decoding

This repository provides the official implementation of **CaTR-Net**, a lightweight pre-window channel-temporal recalibration network for motor imagery EEG decoding.

CaTR-Net is designed for window-based hybrid EEG decoders. It inserts two residual refinement modules **after the convolutional front-end and before sliding-window partitioning**, so that all downstream attention/TCN branches receive a cleaner shared representation.

<p align="center">
  <img src="assets/fig1_architecture.png" width="900" alt="CaTR-Net architecture">
</p>

## Highlights

- **Pre-window refinement**: improves feature quality before local window tokenization.
- **LRCR**: Lightweight Residual Channel Recalibration for suppressing redundant high-level channel responses.
- **RTRM**: Residual Temporal Reweighting for bounded channel-conditioned temporal adjustment.
- **Lightweight design**: adds only a small parameter overhead while retaining the original ATC-style window decoder.
- **Reproducible protocol**: supports BCI IV-2a, BCI IV-2b, and HGD with fixed-epoch training and seed control.

## Repository structure

```text
CaTR_Net/
├── assets/
│   └── fig1_architecture.png       # Architecture figure used in this README
├── configs/
│   └── catrnet.yaml                # Default CaTR-Net configuration
├── datamodules/                    # Dataset wrappers and train/test splits
├── models/
│   ├── catrnet.py                  # CaTR-Net model: LRCR + RTRM + ATC-style decoder
│   ├── classification_module.py    # PyTorch Lightning classification wrapper
│   └── modules.py                  # Constrained layers and causal convolution
├── utils/                          # Loading, metrics, plotting, seed, latency utilities
├── train_pipeline.py               # Main training/evaluation entry
├── requirements.txt                # Python dependencies
├── NOTICE.md                       # Attribution notice
└── README.md
```

`paper/` can be added optionally if you want to release the manuscript PDF or additional figures after submission/acceptance.

## Environment

Recommended environment:

```bash
conda create -n catrnet python=3.10
conda activate catrnet
```

Install PyTorch according to your CUDA version first, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

The project was developed with Python 3.10, PyTorch, and PyTorch Lightning. Results may vary slightly across hardware, CUDA versions, and random seeds.


## Output files

Each run creates a timestamped folder under `results/`, for example:

```text
results/catrnet_bcic2a_seed-0_aug-True_GPU0_YYYYMMDD_HHMM/
```

The pipeline saves the runtime configuration, summary metrics, confusion matrices, training curves, and interpretability arrays such as channel weights, temporal weights, labels, subject IDs, and before/after feature representations.

`results/` is ignored by Git and should not be uploaded to the repository.

## Datasets

The code supports the following datasets used in the manuscript:

| Dataset | Task | Default split |
|---|---|---|
| BCI Competition IV-2a | 4-class motor imagery | official training session → evaluation session |
| BCI Competition IV-2b | 2-class motor imagery | sessions 0–2 → sessions 3–4 |
| HGD | 4-class motor execution | dataset-provided train/test split |

Please make sure that the dataset usage follows the original dataset licenses and citation requirements.

## Main reported results

The manuscript reports three-seed subject-wise averaged results under fixed-epoch protocols without validation-based checkpoint selection:


## Citation

If this repository is useful for your research, please cite the corresponding CaTR-Net manuscript after the paper information is finalized.

Temporary BibTeX placeholder:

```bibtex
@article{yang2026catrnet,
  title   = {CaTR-Net: Pre-Window Channel-Temporal Recalibration for Robust Motor Imagery EEG Decoding in BCI Applications},
  author  = {Yang, Chao},
  journal = {Manuscript under review},
  year    = {2026}
}
```

## Attribution

This repository is built upon and adapted from the TCFormer / EEG-ATCNet-style training framework. The proposed CaTR-Net model is implemented in `models/catrnet.py`, while the data-loading and training utilities retain a compatible structure for reproducible MI-EEG experiments.

Please preserve appropriate attribution to the upstream projects when redistributing or modifying this code.
