"""The new missing-label protocol is causal, explicit, and legacy-compatible."""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import rememtree.data as data_module
from rememtree.data import Segment, derive_weather_clean, download, load_dataset
from rememtree.utils import sha256


def write_clean_fixture(root, values, name='weather_clean'):
    frame = pd.DataFrame(values, columns=[f'channel_{j}' for j in range(values.shape[1])])
    dates = pd.date_range('2020-01-01', periods=len(frame), freq='10min').astype(str)
    frame.insert(0, 'date', dates)
    path = root / f'{name}.csv'
    frame.to_csv(path, index=False)
    return path, dates.to_numpy()


def test_clean_inputs_fill_only_from_past_and_keep_original_label_mask(tmp_path):
    values = np.column_stack([np.arange(100, dtype=float)+10, np.arange(100, dtype=float)*2+30])
    values[:2, 0] = np.nan
    values[10:13, 0] = np.nan
    values[40, 1] = np.nan
    _, dates = write_clean_fixture(tmp_path, values)
    segments, scaler, manifest = load_dataset('weather_clean', tmp_path, 4, 3)
    actual = np.concatenate([segments[s].raw for s in ['train', 'val', 'test']])
    mask = np.concatenate([segments[s].label_mask for s in ['train', 'val', 'test']])
    np.testing.assert_array_equal(mask, np.isfinite(values))
    np.testing.assert_array_equal(actual[:2, 0], [0., 0.])
    np.testing.assert_array_equal(actual[10:13, 0], [19., 19., 19.])
    assert actual[40, 1] == values[39, 1]
    np.testing.assert_array_equal(np.concatenate([segments[s].dates for s in ['train', 'val', 'test']]), dates)
    assert manifest['boundaries'] == [0, 70, 80, 100]
    assert manifest['rows_dropped'] == 0
    assert manifest['initial_raw_zero_placeholder_cells'] == 2
    assert manifest['missing_cells_by_split'] == {'train': 6, 'val': 0, 'test': 0}
    assert manifest['observed_cells_by_split'] == {'train': 134, 'val': 20, 'test': 40}
    assert segments['train'].label_mask is segments['train'].observed_mask
    assert not segments['train'].label_mask[10:13, 0].any()
    # Reuse the previously fitted scaler to isolate the online input mechanism:
    # an observation later in the stream cannot alter any earlier input.
    future_changed = values.copy()
    future_changed[13:] = 5000 + np.arange(87)[:, None]
    write_clean_fixture(tmp_path, future_changed)
    changed, _, _ = load_dataset('weather_clean', tmp_path, 4, 3, scaler=scaler)
    np.testing.assert_array_equal(changed['train'].inputs()[:13], segments['train'].inputs()[:13])


def test_clean_scaler_uses_only_observed_training_cells_and_not_filled_inputs(tmp_path):
    values = np.column_stack([np.arange(100, dtype=float), np.arange(100, dtype=float)*3+10])
    values[:5, 0] = np.nan
    values[20:30, 1] = np.nan
    write_clean_fixture(tmp_path, values)
    segments, scaler, manifest = load_dataset('weather_clean', tmp_path, 2, 1)
    np.testing.assert_allclose(scaler.mean, np.nanmean(values[:70], axis=0), rtol=0, atol=1e-14)
    np.testing.assert_allclose(scaler.std, np.nanstd(values[:70], axis=0), rtol=0, atol=1e-14)
    assert not np.allclose(scaler.mean, segments['train'].raw.mean(axis=0))
    assert manifest['missing_label_policy'] == 'mask_original_missing'
    observed = segments['train'].label_mask
    standardized = (segments['train'].raw-scaler.mean)/scaler.std
    expected_clipping = (np.abs(standardized[observed]) > scaler.clip).mean()
    assert manifest['clipped_fraction_by_split']['train'] == expected_clipping
    # Heldout values cannot enter training mean/std.
    values[70:] += 100000
    write_clean_fixture(tmp_path, values)
    again, other, _ = load_dataset('weather_clean', tmp_path, 2, 1)
    np.testing.assert_array_equal(other.mean, scaler.mean)
    np.testing.assert_array_equal(other.std, scaler.std)
    np.testing.assert_array_equal(again['train'].y, segments['train'].y)


@pytest.mark.parametrize('missing_row,split_name', [(75, 'val'), (85, 'test')])
def test_missing_heldout_is_rejected_instead_of_evaluating_filled_truth(tmp_path, missing_row, split_name):
    values = np.arange(200, dtype=float).reshape(100, 2)
    values[missing_row, 1] = np.nan
    write_clean_fixture(tmp_path, values)
    with pytest.raises(ValueError, match=f'fully observed {split_name}'):
        load_dataset('weather_clean', tmp_path, 3, 2)


def test_no_observed_training_value_is_a_scaling_error_not_future_imputation(tmp_path):
    values = np.arange(200, dtype=float).reshape(100, 2)
    values[:70, 1] = np.nan
    write_clean_fixture(tmp_path, values)
    with pytest.raises(ValueError, match='observed training value'):
        load_dataset('weather_clean', tmp_path, 3, 2)


def test_default_segment_mask_is_all_observed_and_bad_shape_fails():
    values = np.ones((10, 2))
    args = ('train', values, values.copy(), np.arange(10), 0, 2, 1)
    segment = Segment(*args)
    assert segment.label_mask.dtype == np.bool_ and segment.label_mask.all()
    assert segment.label_mask.shape == values.shape
    with pytest.raises(ValueError, match='same .* shape'):
        Segment(*args, observed_mask=np.ones((10, 1), dtype=bool))


def test_derived_csv_retains_all_other_cell_text_and_provenance(tmp_path, monkeypatch):
    values = np.arange(200, dtype=float).reshape(100, 2)
    values[4, 0] = -9999
    values[20, 1] = -9999
    original, _ = write_clean_fixture(tmp_path, values, name='weather')
    original_bytes = original.read_bytes()
    parent_hash = sha256(original)
    original.with_suffix('.source.json').write_text(json.dumps({
        'dataset': 'weather', 'sha256': parent_hash, 'sources': [{'url': 'https://example.invalid/pinned-test-fixture'}],
        'rows': 100, 'columns': ['date', 'channel_0', 'channel_1'],
    }), encoding='utf-8')
    monkeypatch.setattr(data_module, 'WEATHER_SOURCE_SHA256', parent_hash)
    derived = derive_weather_clean(tmp_path)
    assert derived.name == 'weather_clean.csv'
    assert original.read_bytes() == original_bytes
    with original.open(newline='', encoding='utf-8') as f:
        before = list(csv.reader(f))
    with derived.open(newline='', encoding='utf-8') as f:
        after = list(csv.reader(f))
    expected = [row.copy() for row in before]
    expected[5][1] = ''
    expected[21][2] = ''
    assert after == expected
    metadata = json.loads(derived.with_suffix('.source.json').read_text(encoding='utf-8'))
    assert metadata['derivation']['parent_sha256'] == parent_hash
    assert metadata['derivation']['replacement_count'] == 2
    assert metadata['derivation']['missing_cells_by_split'] == {'train': 2, 'val': 0, 'test': 0}
    assert metadata['sha256'] == sha256(derived)
    assert download('weather_clean', tmp_path) == derived
    segments, _, manifest = load_dataset('weather_clean', tmp_path, 3, 2)
    assert not segments['train'].label_mask[4, 0]
    assert not segments['train'].label_mask[20, 1]
    assert manifest['mask_sha256'] == metadata['derivation']['observed_mask_sha256']
    derived.write_bytes(derived.read_bytes()+b'\n')
    with pytest.raises(ValueError, match='hash changed'):
        download('weather_clean', tmp_path)


def test_derived_version_refuses_unpinned_parent(tmp_path):
    original, _ = write_clean_fixture(tmp_path, np.ones((100, 2)), name='weather')
    original.with_suffix('.source.json').write_text(json.dumps({'sha256': sha256(original)}), encoding='utf-8')
    with pytest.raises(ValueError, match='pinned original'):
        derive_weather_clean(tmp_path)
    assert not (tmp_path/'weather_clean.csv').exists()


@pytest.mark.parametrize('name', ['etth1', 'exchange_rate', 'illness', 'weather', 'ecb_fx8'])
def test_original_five_dataset_numerics_match_legacy_loader_exactly(name):
    root = Path(__file__).resolve().parents[1]/'data'
    path = root/f'{name}.csv'
    if not path.exists():
        pytest.skip('Pinned real datasets are downloaded separately, not committed')
    before = sha256(path)
    original = pd.read_csv(path)
    legacy = original.iloc[:, 1:].apply(pd.to_numeric, errors='raise').replace([np.inf, -np.inf], np.nan).ffill()
    keep = legacy.notna().all(axis=1)
    values = legacy.loc[keep].to_numpy(dtype=np.float64)
    n = len(values)
    cuts = [0, int(n*.7), int(n*.8), n]
    mean = values[:cuts[1]].mean(0)
    std = np.maximum(values[:cuts[1]].std(0), 1e-6)
    expected = np.clip((values-mean)/std, -3., 3.)/np.sqrt(values.shape[1])
    segments, scaler, _ = load_dataset(name, root, 4, 3)
    np.testing.assert_array_equal(scaler.mean, mean)
    np.testing.assert_array_equal(scaler.std, std)
    np.testing.assert_array_equal(np.concatenate([segments[s].y for s in ['train', 'val', 'test']]), expected)
    np.testing.assert_array_equal(np.concatenate([segments[s].raw for s in ['train', 'val', 'test']]), values)
    assert all(segment.label_mask.all() for segment in segments.values())
    assert sha256(path) == before
