from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from metabeta.utils.fits import (
    FIT_TAGS,
    available_fits,
    count_draws,
    fit_path,
    load_fits,
    save_fits,
)


@pytest.fixture
def data_path(tmp_path: Path) -> Path:
    path = tmp_path / 'test.npz'
    np.savez(path, m=np.array([2, 3, 2]), y=np.zeros((3, 4)))
    return path


def _nuts(n: int = 3) -> dict[str, np.ndarray]:
    return {
        'nuts_ffx': np.zeros((n, 2, 5)),
        'nuts_duration': np.arange(n, dtype=np.float64),
        'nuts_failed': np.array([False] * n),
    }


def test_fit_path_sits_next_to_the_data(data_path: Path):
    assert fit_path(data_path, 'nuts2') == data_path.parent / 'test.nuts2.npz'
    assert fit_path(Path('train_ep00001.npz'), 'laplace') == Path('train_ep00001.laplace.npz')
    with pytest.raises(ValueError, match='unknown fit tag'):
        fit_path(data_path, 'fit')


def test_save_and_load_round_trip(data_path: Path):
    path = save_fits(data_path, 'nuts', _nuts())
    assert path == fit_path(data_path, 'nuts')
    assert available_fits(data_path) == ('nuts',)

    fits = load_fits(data_path, 'nuts')
    assert set(fits) == set(_nuts())
    np.testing.assert_array_equal(fits['nuts_duration'], np.arange(3.0))

    subset = load_fits(data_path, 'nuts', keys=('nuts_duration', 'nuts_missing'))
    assert set(subset) == {'nuts_duration'}


def test_save_validates_prefix_and_length(data_path: Path):
    with pytest.raises(ValueError, match="must start with 'nuts'_"):
        save_fits(data_path, 'nuts', {**_nuts(), 'advi_ffx': np.zeros((3, 1))})
    with pytest.raises(ValueError, match='leading axis of 3 datasets'):
        save_fits(data_path, 'nuts', _nuts(n=2))
    with pytest.raises(ValueError, match='leading axis of 3 datasets'):
        save_fits(data_path, 'nuts', {**_nuts(), 'nuts_draws': np.array(1000)})
    assert available_fits(data_path) == ()


def test_save_refuses_to_overwrite_without_force(data_path: Path):
    save_fits(data_path, 'nuts', _nuts())
    with pytest.raises(FileExistsError):
        save_fits(data_path, 'nuts', _nuts())
    save_fits(data_path, 'nuts', {'nuts_ffx': np.ones((3, 1, 1))}, force=True)
    assert set(load_fits(data_path, 'nuts')) == {'nuts_ffx'}


def test_load_rejects_fits_of_other_data(data_path: Path):
    save_fits(data_path, 'nuts', _nuts())
    np.savez(data_path, m=np.array([2, 3, 2]), y=np.ones((3, 4)))
    with pytest.raises(ValueError, match='checksum mismatch'):
        load_fits(data_path, 'nuts')


def test_load_rejects_files_without_checksum(data_path: Path):
    np.savez(fit_path(data_path, 'advi0'), advi0_ffx=np.zeros((3, 1, 1)))
    with pytest.raises(ValueError, match='no source_sha'):
        load_fits(data_path, 'advi0')


def test_every_tag_has_a_distinct_prefix():
    # key prefixes must not shadow each other ('nuts_' vs 'nuts0_' are distinct by design)
    prefixes = [f'{tag}_' for tag in FIT_TAGS]
    assert not any(a != b and b.startswith(a) for a in prefixes for b in prefixes)


def test_count_draws_reads_no_draw(data_path: Path, monkeypatch):
    save_fits(data_path, 'nuts', _nuts())  # 5 draws per dataset

    def refuse(*args, **kwargs):
        raise AssertionError('an array was read')

    monkeypatch.setattr(np.lib.format, 'read_array', refuse)

    assert count_draws(data_path, 'nuts') == 5
