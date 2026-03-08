# Drone RF Category Semantics Net

## Introduction
A multi-label classification framework for drone RF spectrogram recognition using category semantic embeddings.

## Requirements
- Python 3.10
- PyTorch 2.x
- numpy
- tqdm

## Dataset
Data/
└── Experiment1Setting/
    ├── train.txt
    └── test.txt

## Training
python train.py

## Notes
- Label embeddings are loaded from `Data/google-news-300-3Attribute-11label.npy`.