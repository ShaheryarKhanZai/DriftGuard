import json

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from models.drift_models._figspec import figure_to_spec  # noqa: E402


def test_bars_lines_heatmap_and_image_become_json_specs():
    fig, axes = plt.subplots(2, 2)
    axes[0, 0].hist(np.random.default_rng(0).normal(size=200), bins=10, alpha=.5, label="reference", color="#1f77b4")
    axes[0, 0].axvline(0, ls="--", label="mean"); axes[0, 0].set_title("hist")
    axes[0, 1].plot(np.arange(50), np.arange(50) ** .5, label="production", color="#d95f02")
    axes[1, 0].imshow(np.eye(3), vmin=-1, vmax=1); axes[1, 0].set_xticks([0, 1, 2], ["a", "b", "c"]); axes[1, 0].set_title("corr")
    axes[1, 1].imshow(np.random.default_rng(1).integers(0, 255, (20, 20, 3), dtype=np.uint8))
    spec = figure_to_spec(fig)
    plt.close(fig)
    kinds = {s["type"] for p in spec["panels"] for s in p["series"]}
    assert {"bar", "vline", "line", "heatmap", "image"} <= kinds
    json.dumps(spec, allow_nan=False)  # must be strict-JSON safe
    corr = next(p for p in spec["panels"] if p["title"] == "corr")
    assert corr["xticks"]["ticktext"] == ["a", "b", "c"]


def test_large_lines_are_downsampled_and_nan_safe():
    fig, ax = plt.subplots()
    y = np.sin(np.arange(40000) / 50.0); y[10] = np.nan
    ax.plot(np.arange(40000), y)
    spec = figure_to_spec(fig)
    plt.close(fig)
    s = spec["panels"][0]["series"][0]
    assert len(s["x"]) <= 500
    json.dumps(spec, allow_nan=False)


def test_empty_figure_returns_none():
    fig = plt.figure()
    assert figure_to_spec(fig) is None
    plt.close(fig)
