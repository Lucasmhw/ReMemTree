"""Guard full-channel data preservation and validation-only promotion arithmetic."""
import gzip
import importlib.util
from pathlib import Path
import numpy as np
import pytest


def module(name):
    path = Path(__file__).resolve().parents[1]/'scripts'/f'{name}.py'
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def test_ingestion_retains_zero_rows_and_all_channels():
    source = b'0,0,0\r\n1.234500,2e-3,0\r\n'
    encoded, values = module('prepare_solar_energy').parse(gzip.compress(source), (2, 3))
    assert encoded == b'date,plant_000,plant_001,plant_002\nstep_000000,0,0,0\nstep_000001,1.234500,2e-3,0\n'
    np.testing.assert_array_equal(values, [[0, 0, 0], [1.2345, .002, 0]])


@pytest.mark.parametrize('source,shape', [(b'0,1\n', (2, 2)), (b'0,nan\n', (1, 2)), (b'0,-9999\n', (1, 2))])
def test_ingestion_rejects_changed_shape_and_invalid_values(source, shape):
    with pytest.raises(ValueError):
        module('prepare_solar_energy').parse(gzip.compress(source), shape)


def test_promotion_uses_score_then_candidate_and_does_not_change_rows():
    rows = [dict(candidate=2, score=.5), dict(candidate=1, score=.5), dict(candidate=0, score=.8)]
    selected = module('run_solar_study').choose(rows, 2)
    assert [r['candidate'] for r in selected] == [1, 2]
    assert [r['candidate'] for r in rows] == [2, 1, 0]


@pytest.mark.parametrize('rows', [[dict(candidate=0, score=np.nan)],
                                 [dict(candidate=0, score=.5), dict(candidate=0, score=.6)]])
def test_promotion_rejects_nonfinite_or_duplicate_candidates(rows):
    with pytest.raises(ValueError):
        module('run_solar_study').choose(rows)
