from metabeta.simulation.generate import _generation_seed


def test_generation_seed_preserves_legacy_mapping():
    assert _generation_seed('train', 1) == 1
    assert _generation_seed('train', 9999) == 9999
    assert _generation_seed('valid') == 10_000
    assert _generation_seed('test') == 20_000


def test_generation_seed_offsets_high_training_epochs():
    assert _generation_seed('train', 10_000) == 30_000
    assert _generation_seed('train', 10_001) == 30_001
