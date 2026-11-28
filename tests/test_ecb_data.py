"""Official ECB snapshot provenance and strictly causal date ordering."""
import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from rememtree import data
from rememtree.utils import sha256


def archive_bytes(frame):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("eurofxref-hist.csv", frame.to_csv(index=False))
    return stream.getvalue()


def fixture_frame():
    dates = ["1999-12-31", "2000-01-03", "2000-01-04", "2000-01-05",
             "2000-01-06", "2000-01-07", "2026-11-27", "2026-11-28"]
    values = np.tile(np.array([1., 3., 4., 5., 6., 7., 27., 28.])[:, None], (1, 8))
    values[1, 0] = np.nan
    values[3, 0] = np.nan
    values[4] = np.nan
    frame = pd.DataFrame(values, columns=data.ECB_FX_COLUMNS)
    frame.insert(0, "Date", dates)
    return frame.iloc[::-1]  # Official export is newest first.


def test_dates_sorted_before_forward_fill_and_cutoff_enforced():
    frame, derivation = data.parse_ecb_archive(archive_bytes(fixture_frame()))
    assert list(frame.index) == ["2000-01-04", "2000-01-05", "2000-01-07", "2026-11-27"]
    assert list(frame.columns) == data.ECB_FX_COLUMNS
    assert frame.loc["2000-01-05", "USD"] == 4  # Never 7 from the descending raw file.
    assert frame.loc["2000-01-05", "JPY"] == 5
    assert derivation["missing_values_before_fill"] == 10
    assert derivation["rows_dropped_during_causal_cleaning"] == 2
    assert derivation["archive_last_date"] == "2026-11-28"
    assert derivation["requested_end"] == "2026-11-27"
    assert "1 EUR" in derivation["units"]


def test_official_archive_and_derived_csv_hashes_survive_cached_download(tmp_path, monkeypatch):
    calls = []
    content = archive_bytes(fixture_frame())

    def get(url):
        calls.append(url)
        return content

    monkeypatch.setattr(data, "request_bytes", get)
    path = data.download("ecb_fx8", tmp_path)
    info = json.loads(path.with_suffix(".source.json").read_text(encoding="utf-8"))
    archive_path = tmp_path / info["raw_archive"]["path"]
    assert archive_path.read_bytes() == content
    assert sha256(archive_path) == info["raw_archive"]["sha256"]
    assert sha256(path) == info["sha256"]
    assert info["sources"][0]["url"] == data.ECB_FX_ARCHIVE
    assert info["sources"][0]["provider"] == "European Central Bank"
    assert info["columns"] == ["date", *data.ECB_FX_COLUMNS]
    assert info["last_date"] == "2026-11-27"
    assert data.download("ecb_fx8", tmp_path) == path
    assert calls == [data.ECB_FX_ARCHIVE]
    with pytest.raises(ValueError, match="cutoff differs"):
        data.download("ecb_fx8", tmp_path, ecb_end="2026-11-26")
    archive_path.write_bytes(content + b"changed")
    with pytest.raises(ValueError, match="raw archive"):
        data.download("ecb_fx8", tmp_path)


def test_schema_date_and_rate_errors_cannot_silently_change_the_dataset():
    frame = fixture_frame()
    with pytest.raises(ValueError, match="required FX"):
        data.parse_ecb_archive(archive_bytes(frame.drop(columns=["NOK"])))
    with pytest.raises(ValueError, match="unique"):
        data.parse_ecb_archive(archive_bytes(pd.concat([frame, frame.iloc[:1]], ignore_index=True)))
    invalid = frame.copy()
    invalid.loc[invalid["Date"] == "2000-01-04", "USD"] = 0
    with pytest.raises(ValueError, match="positive"):
        data.parse_ecb_archive(archive_bytes(invalid))
    with pytest.raises(ValueError, match="on or after"):
        data.parse_ecb_archive(archive_bytes(frame), "1999-12-31")


def test_snapshot_derivation_is_byte_reproducible(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "request_bytes", lambda url: archive_bytes(fixture_frame()))
    one = data.download("ecb_fx8", tmp_path / "one")
    two = data.download("ecb_fx8", tmp_path / "two")
    assert one.read_bytes() == two.read_bytes()
    assert b"2026-11-28" not in one.read_bytes()
    assert b"1999-12-31" not in one.read_bytes()
