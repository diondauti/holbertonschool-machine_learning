# Clustering

Python clustering project for the Holberton School Machine Learning
curriculum.

## Description

This project implements clustering algorithms with `numpy` alone, one
small function per step, starting with K-means.

## Requirements

- Ubuntu 20.04 LTS, Python 3.9
- `numpy` 1.25.2, `scikit-learn` 1.5.0, `scipy` 1.11.4
- Code follows `pycodestyle` 2.11.1
- All files are executable and start with `#!/usr/bin/env python3`
- All modules, classes and functions are documented
- Unless a task says otherwise, the only import allowed is
  `import numpy as np`
- Code uses the minimum number of operations

## Tasks

| File              | Function           | Description                                                                 |
| ----------------- | ------------------ | --------------------------------------------------------------------------- |
| `0-initialize.py` | `initialize(X, k)` | Draw `k` starting centroids at random within the bounds of the dataset `X` |

## Usage

Each task has a matching test file. Run it from this directory:

```bash
./0-main.py
```

`0-main.py` opens a scatter plot of the dataset; close the window and it
prints the five initialized centroids.
