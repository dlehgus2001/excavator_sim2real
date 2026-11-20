"""Portable measured terrain loading and preservation of its world coordinates."""
import numpy as np
import pytest
from pathlib import Path

from excavator_core import soil_height as SH


def _save(path, **changes):
    data = dict(height_m=np.array([[0.01, 0.02, 0.03], [0.04, 0.05, 0.06]]),
                x0_m=-0.12, y0_m=0.34, resolution_m=0.01, floor_z_m=0.0)
    data.update(changes)
    np.savez(path, **data)
    return data


def test_measured_terrain_axes_floor_volume_and_reset(tmp_path):
    path = tmp_path / 'terrain.npz'
    data = _save(path)
    site = SH.load_heightmap_site(path)
    f = site.field
    assert f.shape == (2, 3)
    assert f.height_at(-0.105, 0.365) == pytest.approx(0.06)
    assert f.xs() == pytest.approx([-0.115, -0.105])
    assert f.ys() == pytest.approx([0.345, 0.355, 0.365])
    assert f.volume() == pytest.approx(0.21e-4)
    assert np.all(f.floor == 0) and site.pad is None and site.target is None
    f.h[:] = 0.0
    site.reset()
    np.testing.assert_array_equal(f.h, data['height_m'])
    assert site.progress()['pile_m3'] == pytest.approx(f.volume())


@pytest.mark.parametrize('changes', [dict(height_m=[[float('nan'), 0], [0, 0]]),
                                   dict(height_m=[0, 1]), dict(resolution_m=0),
                                   dict(x0_m=float('inf')), dict(floor_z_m=1)])
def test_invalid_terrain_rejected(tmp_path, changes):
    path = tmp_path / 'bad.npz'
    _save(path, **changes)
    with pytest.raises(ValueError):
        SH.load_heightmap_site(path)


def test_reconstructed_asset_keeps_observations_support_and_default_material():
    path = Path(__file__).resolve().parents[1] / 'assets/terrain/soilbox_20261120.npz'
    site = SH.load_heightmap_site(path)
    with np.load(path, allow_pickle=False) as data:
        h, state = data['height_m'], data['state']
        assert str(data['material']) == 'default'
        assert set(np.unique(state)) == {0, 1, 2, 3}
        error = h[state == 0] - np.maximum(data['measured_m'][state == 0], 0)
        assert np.sqrt(np.mean(error**2)) < 0.01  # denoise scan spikes, retaining raw medians separately
        assert np.all(h[(state == 2) | (state == 3)] == 0)
        assert 0.35 < (state == 0).sum() / (state != 2).sum() < 0.45
    soil = SH.BucketSoil(site, SH.SoilParams.from_name('default'))
    original = site.field.h.copy()
    volume = site.field.volume()
    assert soil.relax() == 0  # material selection must not reshape the measured initial ground
    np.testing.assert_array_equal(site.field.h, original)
    assert soil.invariant() == pytest.approx(volume)
