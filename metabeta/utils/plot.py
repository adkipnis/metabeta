from pathlib import Path
import re
import numpy as np
from matplotlib import pyplot as plt
from matplotlib import colors as mcolors

DPI = 300

# Resolution for rasterized artists inside vector output. Comparison figures are ~30 in wide and
# land on a page at ~7 in, so this is still ~430 dpi in print while keeping the file an order of
# magnitude smaller than embedding the point clouds at DPI.
VECTOR_RASTER_DPI = 100

# tab20's ordering kept verbatim, then extended: tab20 stops at 20 but the largest models label 27
# series, so it used to wrap and repeat colours. Additions sit at tab20's pastel lightness (L* 78)
# so none reads darker than its neighbours. Used by the experiments' figures and as a fallback;
# parameter panels use param_colors below.
PALETTE = [
    '#1f77b4',
    '#ff7f0e',
    '#2ca02c',
    '#d62728',
    '#9467bd',
    '#8c564b',
    '#e377c2',
    '#7f7f7f',
    '#bcbd22',
    '#17becf',
    '#aec7e8',
    '#ffbb78',
    '#98df8a',
    '#ff9896',
    '#c5b0d5',
    '#c49c94',
    '#f7b6d2',
    '#c7c7c7',
    '#dbdb8d',
    '#9edae5',
    '#6fd4b2',
    '#d8be8f',
    '#6ad96a',
    '#a7cc8f',
    '#ecaced',
    '#93cdb9',
    '#afcd6a',
    '#dfb7c0',
    '#6dd696',
    '#e1baa2',
    '#71d1ce',
    '#90d0a3',
]


# Parameter colours. Panels colour a contiguous run of parameters and never share an axes, so
# separation only has to hold within a panel (<=16 colours), not across all 27. That slack pays for
# encoding meaning: hue identifies the predictor, so beta_j / sigma_j / alpha_j are three shades of
# one colour, and lightness identifies the role. rho_ij takes the hue between its two effects;
# sigma_eps has no matching predictor and is near-neutral.
#
# role -> (L*, chroma fraction, alternate chroma fraction). Chroma is a fraction of what sRGB can
# reach at that lightness and hue, never an absolute target: the ceiling swings from ~90 in the
# pinks to ~36 in the cyans, and a fixed target clips the cyans into each other.
_ROLE_STYLE = {
    'ffx': (66.0, 0.95, 0.65),
    'sigmas': (73.0, 0.95, 0.65),
    'rfx': (78.0, 0.95, 0.65),
    'corr': (70.0, 0.95, 0.65),
}
_SIGMA_EPS_STYLE = (73.0, 0.10)
_SIGMA_EPS_HUE = 80.0

# Chroma alternates by position around the hue circle, not by index: bit-reversal sends consecutive
# indices to opposite sides, so index parity would give hue-neighbours matching chroma.
_HUE_SLOTS = 16

_D65 = np.array([0.95047, 1.0, 1.08883])
_XYZ2RGB = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ]
)


def _lab2rgb(lab: np.ndarray) -> np.ndarray:
    """CIE-Lab to sRGB, unclipped so gamut violations stay detectable."""
    L, a, b = lab
    fy = (L + 16.0) / 116.0
    fx, fz = fy + a / 500.0, fy - b / 200.0
    e, k = 216 / 24389, 24389 / 27
    f = np.array([fx, fy, fz])
    xyz = np.where(f**3 > e, f**3, (116.0 * f - 16.0) / k) * _D65
    lin = _XYZ2RGB @ xyz
    return np.where(
        lin <= 0.0031308,
        12.92 * lin,
        1.055 * np.power(np.clip(lin, 0.0, None), 1 / 2.4) - 0.055,
    )


def _max_chroma(lightness: float, hue_deg: float) -> float:
    """Largest in-gamut C* at this lightness and hue."""
    rad = np.deg2rad(hue_deg)
    lo, hi = 0.0, 150.0
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        rgb = _lab2rgb(np.array([lightness, mid * np.cos(rad), mid * np.sin(rad)]))
        if np.all(rgb >= -1e-6) and np.all(rgb <= 1 + 1e-6):
            lo = mid
        else:
            hi = mid
    return lo


def _lch2hex(lightness: float, chroma: float, hue_deg: float) -> str:
    rad = np.deg2rad(hue_deg)
    rgb = _lab2rgb(np.array([lightness, chroma * np.cos(rad), chroma * np.sin(rad)]))
    return mcolors.to_hex(np.clip(rgb, 0.0, 1.0))


def _hue_position(index: int) -> float:
    """Bit-reversed position in [0, 1): every prefix stays well spread, so the first q hues are
    far apart whatever q is, while the full run of d lands on an even spacing."""
    fraction, denominator, n = 0.0, 1.0, index
    while n > 0:
        denominator /= 2.0
        fraction += denominator * (n % 2)
        n //= 2
    return fraction


def _hue(index: int) -> float:
    return 360.0 * _hue_position(index)


def _hue_rank(index: int) -> int:
    """Position of this hue around the circle."""
    return int(round(_hue_position(index) * _HUE_SLOTS))


_BETA_RE = re.compile(r'\\beta_\{(\d+)\}')
_SIGMA_RE = re.compile(r'\\sigma_(\d+)')
_ALPHA_RE = re.compile(r'\\alpha_\{(\d+)\}')
_RHO_RE = re.compile(r'\\rho_\{(\d)(\d)\}')
_SIGMA_EPS = r'\\sigma_\\epsilon'


def param_color(name: str, fallback: int = 0) -> str:
    """Colour for a parameter, derived from its name, so every panel agrees without bookkeeping."""
    if re.search(_SIGMA_EPS, name):
        lightness, fraction = _SIGMA_EPS_STYLE
        return _lch2hex(
            lightness, fraction * _max_chroma(lightness, _SIGMA_EPS_HUE), _SIGMA_EPS_HUE
        )
    for regex, role in ((_BETA_RE, 'ffx'), (_SIGMA_RE, 'sigmas'), (_ALPHA_RE, 'rfx')):
        match = regex.search(name)
        if match:
            index = int(match.group(1))
            lightness, full, alternate = _ROLE_STYLE[role]
            hue = _hue(index)
            fraction = full if _hue_rank(index) % 2 == 0 else alternate
            return _lch2hex(lightness, fraction * _max_chroma(lightness, hue), hue)
    match = _RHO_RE.search(name)
    if match:
        first, second = _hue(int(match.group(1))), _hue(int(match.group(2)))
        # circular midpoint: a correlation reads as a blend of the two effects it relates
        mid = (
            float(
                np.rad2deg(
                    np.angle(np.exp(1j * np.deg2rad(first)) + np.exp(1j * np.deg2rad(second)))
                )
            )
            % 360.0
        )
        lightness, full, _ = _ROLE_STYLE['corr']
        return _lch2hex(lightness, full * _max_chroma(lightness, mid), mid)
    return PALETTE[fallback % len(PALETTE)]


def param_colors(names: list[str]) -> list[str]:
    """Colours for a list of parameter names, in order."""
    return [param_color(name, fallback=i) for i, name in enumerate(names)]


def save_plot(
    plot_dir: Path,
    title: str,
    epoch: int | None = None,
    ending: str = 'png',
    dpi: float | None = None,
) -> Path:
    # vector formats only use dpi for rasterized artists, so a lower value shrinks them alone
    if dpi is None:
        dpi = VECTOR_RASTER_DPI if ending in ('pdf', 'svg', 'eps') else DPI
    fname = plot_dir / f'{title}_latest.{ending}'
    plt.savefig(fname, bbox_inches='tight', pad_inches=0.15, dpi=dpi)
    if epoch is not None:
        fname_e = plot_dir / f'{title}_e{epoch}.{ending}'
        plt.savefig(fname_e, bbox_inches='tight', pad_inches=0.15, dpi=dpi)
        return fname_e
    return fname
