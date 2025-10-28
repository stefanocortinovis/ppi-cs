# Anytime-valid, Bayes-assisted, Prediction-Powered Inference

This repository contains code for [Anytime-valid, Bayes-assisted, Prediction-Powered Inference](https://arxiv.org/abs/2505.18000). Accepted at NeurIPS 2025.

## Requirements

The project dependencies are listed in the `pyproject.toml` file. We provide an additional `environment.yaml` file that can be used to create a [Mamba](https://mamba.readthedocs.io/en/latest/) (or [Conda](https://docs.conda.io/projects/conda/en/stable/)) environment with all the required dependencies to run the experiments:
```bash
    mamba env create -f environment.yaml && mamba activate ppi_cs-env
```

## Experiments

The `examples` directory contains notebooks to replicate the experiments in the paper:
- `simulation_biased.ipynb`: Replicates the biased predictions study in Section 6.1
- `simulation_noisy.ipynb`: Replicates the noisy predictions study in Section 6.1
- `flights_economy.ipynb`: Replicates the mean estimation experiment on the `flights` dataset in Section 6.2
- `forest.ipynb`: Replicates the mean estimation experiment on the `forest` dataset in Section 6.2
- `galaxies.ipynb`: Replicates the mean estimation experiment on the `galaxies` dataset in Section 6.2
- `simulation_biased_multivariate.ipynb`: Replicates the multivariate biased predictions study in Section S7.1.3
- `census_income.ipynb`: Replicates the linear regression estimation experiment on the `census` dataset in Section S7.2.2
- `health_insurance.ipynb`: Replicates the logistic regression estimation experiment on the `healthcare` dataset in Section S7.2.2
- `gene_expression.ipynb`: Replicates the quantile estimation experiment on the `genes` dataset mentioned in Section S7.2.2
