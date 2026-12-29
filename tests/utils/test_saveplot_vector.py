"""Vector output must stay small: save_plot embeds rasterized point clouds at a lower dpi."""

import matplotlib

matplotlib.use('Agg', force=True)

import numpy as np
from matplotlib import pyplot as plt

from metabeta.utils.plot import DPI, VECTOR_RASTER_DPI, save_plot


def _scatter_figure(n: int = 4000):
    x, y = np.random.default_rng(0).normal(size=(2, n))
    fig, ax = plt.subplots(figsize=(6, 6), dpi=DPI)
    ax.scatter(x, y, alpha=0.4, rasterized=True)
    return fig


def test_pdf_defaults_to_the_lower_raster_dpi(tmp_path):
    assert VECTOR_RASTER_DPI < DPI
    fig = _scatter_figure()
    try:
        save_plot(tmp_path, 'lo', ending='pdf')
        save_plot(tmp_path, 'hi', ending='pdf', dpi=DPI)
    finally:
        plt.close(fig)

    lo = (tmp_path / 'lo_latest.pdf').stat().st_size
    hi = (tmp_path / 'hi_latest.pdf').stat().st_size
    assert lo < hi


def test_png_keeps_full_dpi(tmp_path):
    fig = _scatter_figure(n=200)
    try:
        save_plot(tmp_path, 'raster', ending='png')
    finally:
        plt.close(fig)

    from PIL import Image

    width, _ = Image.open(tmp_path / 'raster_latest.png').size
    # 6 in wide plus tight-bbox padding; a drop to VECTOR_RASTER_DPI would land near 600 px
    assert width > 6 * DPI * 0.8
