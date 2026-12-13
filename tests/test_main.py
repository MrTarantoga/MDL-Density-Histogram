from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mdl_density_hist import mdl_optimal_histogram

K_MAX = 100
EPSILON = 0.1


@pytest.fixture
def rootdir_path(request):
    return request.config.rootdir


@pytest.mark.parametrize(
    ("component_count", "dataset_id"),
    [
        (3, 0),
        (3, 1),
        (3, 2),
        (4, 0),
        (4, 1),
        (4, 2),
        (4, 3),
        (5, 0),
        (5, 1),
        (5, 2),
        (5, 3),
        (5, 4),
    ],
)
def test_gmm_reference_histogram(rootdir_path, component_count, dataset_id):
    sample_file = Path(rootdir_path) / "tests" / f"gmm{component_count}_samples.parquet.brotli"
    reference_file = (
        Path(rootdir_path)
        / "tests"
        / f"gmm{component_count}_samples_MDL_lower_bins.parquet.brotli"
    )

    samples = pd.read_parquet(sample_file)
    reference = pd.read_parquet(reference_file)

    sample_dataset_ids = np.unique(samples["dataset_id"])
    reference_dataset_ids = np.unique(reference["dataset_id"])
    assert np.array_equal(sample_dataset_ids, reference_dataset_ids)

    dataset = samples[samples["dataset_id"] == dataset_id]["value"].to_numpy()
    reference_rows = reference[reference["dataset_id"] == dataset_id]
    lower_bins_true = reference_rows["lower_bin"].dropna().to_numpy()
    k_scores_true = reference_rows["K_score"].to_numpy()

    lower_bins_pred, k_scores_pred = mdl_optimal_histogram(
        dataset,
        K_max=K_MAX,
        epsilon=EPSILON,
    )

    np.testing.assert_array_almost_equal(lower_bins_pred, lower_bins_true, decimal=5)
    np.testing.assert_allclose(k_scores_pred, k_scores_true, rtol=1e-5)


@pytest.mark.parametrize("dtype", [np.float32, np.int64])
def test_numeric_dtypes_are_accepted(dtype):
    data = np.linspace(0.0, 1.0, 30).astype(dtype)
    lower_bins, k_scores = mdl_optimal_histogram(data, epsilon=0.1, K_max=5)

    assert lower_bins.dtype == np.float64
    assert k_scores.shape == (6,)


def test_python_list_is_accepted():
    lower_bins, k_scores = mdl_optimal_histogram(
        [float(value) for value in np.linspace(0.0, 1.0, 30)],
        epsilon=0.1,
        K_max=5,
    )

    assert lower_bins.dtype == np.float64
    assert k_scores.shape == (6,)


@pytest.mark.parametrize(
    ("data", "epsilon", "error"),
    [
        ([], 0.1, "empty"),
        ([0.0, np.nan, 1.0], 0.1, "finite"),
        ([0.0, np.inf, 1.0], 0.1, "finite"),
        ([0.0, 1.0], 0.1, "more than 2"),
        (np.ones((1, 30)), 0.1, "one-dimensional"),
        (np.linspace(0.0, 1.0, 30), 0.0, "positive"),
        (np.linspace(0.0, 1.0, 30), np.nan, "positive"),
        (np.linspace(0.0, 1.0, 30), np.inf, "positive"),
    ],
)
def test_invalid_inputs_raise_value_error(data, epsilon, error):
    with pytest.raises(ValueError, match=error):
        mdl_optimal_histogram(data, epsilon=epsilon, K_max=5)


def test_invalid_k_max_raises_value_error():
    data = np.linspace(0.0, 1.0, 30)
    with pytest.raises(ValueError, match="at least 2"):
        mdl_optimal_histogram(data, epsilon=0.1, K_max=1)


@pytest.mark.parametrize("k_max", [-1, 1.5, True])
def test_invalid_k_max_types_raise(k_max):
    data = np.linspace(0.0, 1.0, 30)
    with pytest.raises((TypeError, ValueError)):
        mdl_optimal_histogram(data, epsilon=0.1, K_max=k_max)


def test_constant_data_returns_valid_output():
    lower_bins, k_scores = mdl_optimal_histogram(
        np.ones(30),
        epsilon=0.1,
        K_max=5,
    )

    assert lower_bins.dtype == np.float64
    assert k_scores.shape == (6,)
