import numpy as np

from ocria_igpu.model_bench import compare_outputs, percentile


def test_percentile_interpolates_and_handles_one_value():
    assert percentile([4.0], 0.95) == 4.0
    assert percentile([1.0, 2.0, 3.0], 0.5) == 2.0


def test_float_output_comparison_detects_small_difference():
    result = compare_outputs(
        [np.asarray([1.0, 2.0], dtype=np.float32)],
        [np.asarray([1.0, 2.001], dtype=np.float32)],
    )[0]
    assert result["finite"]
    assert 0.0009 < result["max_absolute_difference"] < 0.0011


def test_integer_output_comparison_counts_matches():
    result = compare_outputs(
        [np.asarray([1, 2, 3])],
        [np.asarray([1, 2, 4])],
    )[0]
    assert result["exact_match_fraction"] == 2 / 3


def test_output_comparison_detects_shape_mismatch():
    result = compare_outputs([np.zeros((1, 2))], [np.zeros((2, 1))])[0]
    assert result["error"] == "output shapes differ"
