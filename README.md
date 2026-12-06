# Neural Collaborative Filtering (NCF / NeuMF) in PyTorch

This repository contains a clean, modular, and reproducible implementation of Neural Collaborative Filtering (NCF), specifically the NeuMF (Neural Matrix Factorization) architecture, evaluated on the benchmark MovieLens 100K dataset.

Developed as part of advanced research in Recommender Systems (RecSys) and foundational exploration for Explainable Recommender Systems (XRS).

---

## Architecture Overview

NCF addresses the linearity limitation of traditional Matrix Factorization (MF) by modeling non-linear user-item interactions through a dual-path deep neural architecture:

1. Generalized Matrix Factorization (GMF): Captures linear interaction patterns via element-wise (Hadamard) product of user and item latent representations.
2. Multi-Layer Perceptron (MLP): Concatenates user and item embeddings and feeds them through multiple non-linear dense layers to capture complex, high-order feature interactions.
3. NeuMF Fusion Layer: Combines the output vectors of GMF and MLP into a unified prediction layer for preference estimation.

---

## Project Structure

- data/ : Dataset directory (MovieLens 100K) [ignored in git]
- model.py : NeuMF, GMF, and MLP PyTorch architectures
- train.py : Data loading, train/test split, optimization and evaluation loop
- requirements.txt : Python environment dependencies
- .gitignore : Git ignore configuration
- README.md : Project documentation

---

## Setup & Installation

1. Clone the repository:
git clone https://github.com/osouli-reyhaneh/neural-collaborative-filtering.git
cd neural-collaborative-filtering

2. Set up virtual environment:
python -m venv venv
venv\Scripts\activate

3. Install dependencies:
pip install -r requirements.txt

---

## Dataset: MovieLens 100K

The benchmark MovieLens 100K dataset consists of 100,000 ratings (1-5 scale) from 943 users across 1,682 movies.

- Official Dataset Link: https://grouplens.org/datasets/movielens/100k/
- Direct Download: https://files.grouplens.org/datasets/movielens/ml-100k.zip

Setup Instructions:
Download and extract the zip file so that the data file is located at:
data/ml-100k/u.data

---

## Training & Evaluation

Run the training pipeline:
python train.py

Key Training Hyperparameters:
- Optimization: Adam Optimizer
- Loss Function: Binary Cross-Entropy Loss (BCELoss)
- Batch Size: 256
- Regularization: Dropout (0.2) + Weight Decay (1e-4)

---

## Author
- Reyhaneh Osouli — Ph.D. Student in Software Engineering
- GitHub: https://github.com/osouli-reyhaneh
