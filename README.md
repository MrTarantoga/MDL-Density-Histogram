[![Upload Python Package](https://github.com/MrTarantoga/MDL-Density-Histogram/actions/workflows/python-publish.yml/badge.svg?event=release)](https://github.com/MrTarantoga/MDL-Density-Histogram/actions/workflows/python-publish.yml)
[![Python application test](https://github.com/MrTarantoga/MDL-Density-Histogram/actions/workflows/python-app.yml/badge.svg)](https://github.com/MrTarantoga/MDL-Density-Histogram/actions/workflows/python-app.yml)

# MDL Optimal Histogram Density Estimation

This package provides a Cython-accelerated implementation of the **Minimum Description Length (MDL) optimal histogram density estimation** algorithm from Kontkanen & Myllymaki (2007). It uses information-theoretic principles to automatically determine optimal variable-width bins for density estimation.

![Freedman-Diaconis vs. MDL-Optimization](https://raw.githubusercontent.com/MrTarantoga/MDL-Density-Histogram/main/gmm5_idx_3.png)

## Features
- **MDL Principle**: Uses stochastic complexity for model selection
- **Dynamic Programming**: O(E²·K_max) optimization with cached parametric complexity
- **Score of each *K*th bin**: The score of each bin is returned to understand the performance of different properties of the same dataset.
- **Variable-Width Bins**: Adapts to data density variations
- **Automatic Bin Count**: No manual parameter tuning required (except maximum bin count to consider $K_{max}$ and data resolution $\epsilon$)
- **Cython Acceleration**: Critical operations compiled to C

## Installation
You can install the package using pip:
```bash
pip install MDL-Density-Histogram
```
Alternatively, you can install it from source by cloning the repository and running:
```bash
# From project root directory
pip install .
```

Requires:
- Python 3.11+
- NumPy
- Cython
- C compiler (GCC/Clang/MSVC)

## Usage Example
```python
import numpy as np
from mdl_density_hist import mdl_optimal_histogram

# Generate sample data
data = np.random.normal(0, 1, 1000)

# Compute optimal histogram
cut_points, K_scores = mdl_optimal_histogram(data, epsilon=0.1)

# Print score of each bin
print(f"K_scores: {K_scores}")

# Visualize result
import matplotlib.pyplot as plt
plt.hist(data, bins=cut_points, density=True)
plt.title('MDL Optimal Histogram')
plt.show()
```

## Parameters
- `data`: One-dimensional numeric iterable or NumPy array containing at least three finite values.
  Lists and numeric NumPy dtypes such as `float32` and `int64` are converted internally to
  contiguous `float64` arrays. The input array is not modified.
- `epsilon`: Finite, positive quantization precision (default: `0.1`).
- `K_max`: Maximum number of bins; must be at least `2` (default: `10`).

Passing a two-dimensional array, an empty array, fewer than three data points, a non-numeric
array, or data containing NaN or infinity raises a `ValueError`. An array that cannot be
converted to numeric values raises `TypeError`.

## Algorithm Highlights
- Uses **Ramanujan's factorial approximation** for efficient parametric complexity
- Caches parametric complexity to avoid repeated calculations
- Uses binary search for cumulative sample counts

## Implementation and Optimization Notes

The dynamic-programming recurrence and the MDL equations follow the Kontkanen and Myllymaki
method described in the paper. Binary search is an implementation optimization, not an
additional MDL model or a change to the paper's recurrence. It replaces the need to scan all
data points when a cumulative count `n_e` is required.

The implementation uses the following steps and complexities:

- Input normalization creates a one-dimensional, contiguous `float64` copy.
- `np.searchsorted` replaces repeated per-bin Boolean masks and `argwhere` calls while
  quantizing the data.
- Candidate cut points are generated and deduplicated with NumPy operations.
- For each candidate cut point `c`, `precompute_n_e` counts the sorted data points satisfying
  `x < c` with binary search.
  This is `O(E log N)` for `E` candidates and `N` data points, instead of the direct
  `O(E * N)` scan.
- Dynamic programming over cut points and bin counts remains `O(E² * K_max)`.
- Parametric complexity results are cached by `(n_e, K)`, avoiding repeated parameter
  complexity calculations for the same pair of values.

These optimizations preserve the same data boundary semantics and MDL results while reducing
Python and NumPy work in the counting portions of the implementation.

## Paper Citation
Kontkanen, P., & Myllymäki, P. (2007).  
*MDL Histogram Density Estimation*  
Journal of Machine Learning Research 8 (2007)
[PDF](https://proceedings.mlr.press/v2/kontkanen07a/kontkanen07a.pdf)

## License
Apache 2.0 License - See LICENSE file

## Project Structure
```
src/
├── mdl_density_hist/
│   ├── __init__.py
│   └── mdl_hist.pyx  # Core Cython implementation
└── pyproject.toml
```

## Performance Notes
- Quantization uses sorted boundary searches through `np.searchsorted`.
- Cumulative counts use binary search (`O(E log N)` for `E` cut-point candidates).
- Parametric complexity uses a cache and dynamic-programming tables.
- NumPy arrays avoid repeated Python-list and Boolean-mask construction.
- Candidate cut points are deduplicated and sorted before the DP search.


For implementation details, see the [paper](https://proceedings.mlr.press/v2/kontkanen07a/kontkanen07a.pdf) and inline code comments.
