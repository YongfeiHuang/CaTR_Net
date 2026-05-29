# Notice

This repository contains the CaTR-Net implementation and cleaned experiment pipeline for motor imagery EEG decoding.

The training framework and several utility structures were adapted from TCFormer / EEG-ATCNet-style public research code. The CaTR-Net-specific contribution is the pre-window channel-temporal recalibration design implemented in `models/catrnet.py`, including LRCR and RTRM modules.

When publishing results or redistributing this repository, please preserve this attribution and cite the relevant upstream projects as well as the CaTR-Net manuscript.
