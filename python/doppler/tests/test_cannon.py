"""Tests of the loading of the Cannon models."""
import os

from doppler import cannon


def test_models_load_in_the_same_order_everywhere(monkeypatch):
    """The model order must not depend on the order of the files on disk."""
    loaded = []

    def fake_load(files):
        """Record the files instead of loading them."""
        loaded.append([os.path.basename(f) for f in files])
        return []

    disk_order = cannon.glob
    monkeypatch.setattr(cannon, 'load_cannon_model', fake_load)
    monkeypatch.setattr(cannon, 'DopplerCannonModelSet', lambda models: models)
    for reverse in [False, True]:
        monkeypatch.setattr(cannon, 'glob', lambda p, r=reverse: sorted(disk_order(p), reverse=r))
        cannon.load_models()
    assert loaded[0] == loaded[1]
    # the order of the existing SDSS installations
    assert 'coolstars' in loaded[0][0] and 'hotdwarfs' in loaded[0][1]
