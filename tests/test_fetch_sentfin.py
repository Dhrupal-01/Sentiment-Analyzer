"""Tests for the SEntFiN download: pinned commit, checked bytes, licence kept with the data."""

import hashlib
import json
import shutil
from pathlib import Path

import httpx
import pytest
from scripts import fetch_sentfin

CSV = b"S No.,Title,Decisions,Words\r\n"
LICENCE = b"MIT License\n"


def _client(files: dict[str, bytes], requested: list[str] | None = None) -> httpx.Client:
    """A client that serves the given files by name and records the URLs it was asked for."""

    def handler(request: httpx.Request) -> httpx.Response:
        if requested is not None:
            requested.append(str(request.url))
        name = request.url.path.rsplit("/", 1)[-1]
        return httpx.Response(200, content=files[name]) if name in files else httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.fixture
def pinned_to_fixtures(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the hashes of the small fixture files in place of the real ones."""
    files = {
        "SEntFiN.csv": ("raw/SEntFiN.csv", hashlib.sha256(CSV).hexdigest()),
        "LICENSE": ("LICENSE", hashlib.sha256(LICENCE).hexdigest()),
    }
    monkeypatch.setattr(fetch_sentfin, "FILES", files)


def test_the_source_is_pinned_to_one_commit_and_one_file() -> None:
    assert fetch_sentfin.COMMIT == "eba43610fe3cb57a3e5773cd6c037da1f8992ad5"
    assert fetch_sentfin.FILES["SEntFiN.csv"][1] == (
        "570af7ba58f724f3fcc414dd5ba80da5b1a3b342134d76c6ebdf53a32c54a92f"
    )


@pytest.mark.usefixtures("pinned_to_fixtures")
def test_the_licence_is_saved_with_the_data(tmp_path: Path) -> None:
    requested: list[str] = []

    fetch_sentfin.download(tmp_path, _client({"SEntFiN.csv": CSV, "LICENSE": LICENCE}, requested))

    assert (tmp_path / "raw" / "SEntFiN.csv").read_bytes() == CSV
    assert (tmp_path / "LICENSE").read_bytes() == LICENCE
    assert requested and all(f"/{fetch_sentfin.COMMIT}/" in url for url in requested)


@pytest.mark.usefixtures("pinned_to_fixtures")
def test_a_changed_file_is_refused_and_nothing_is_written(tmp_path: Path) -> None:
    client = _client({"SEntFiN.csv": CSV + b"1,x,{},1\r\n", "LICENSE": LICENCE})

    with pytest.raises(ValueError, match="SHA-256"):
        fetch_sentfin.download(tmp_path, client)

    assert not list(tmp_path.rglob("*"))


@pytest.mark.usefixtures("pinned_to_fixtures")
def test_a_failed_download_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(httpx.HTTPStatusError):
        fetch_sentfin.download(tmp_path, _client({"LICENSE": LICENCE}))


@pytest.mark.usefixtures("pinned_to_fixtures")
def test_files_already_there_and_unchanged_are_not_downloaded_again(tmp_path: Path) -> None:
    fetch_sentfin.download(tmp_path, _client({"SEntFiN.csv": CSV, "LICENSE": LICENCE}))
    requested: list[str] = []

    fetch_sentfin.download(tmp_path, _client({}, requested))

    assert requested == []


def test_the_script_writes_the_sets_from_the_downloaded_file(tmp_path: Path) -> None:
    """With both files in place it needs no network (which the test suite blocks)."""
    shutil.copy(fetch_sentfin.DEFAULT_DIR / "LICENSE", tmp_path / "LICENSE")
    shutil.copytree(fetch_sentfin.DEFAULT_DIR / "raw", tmp_path / "raw")

    assert fetch_sentfin.main(["--dest", str(tmp_path)]) == 0

    metadata = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["rows"] == 10_753
    assert metadata["sha256"] == fetch_sentfin.FILES["SEntFiN.csv"][1]
    assert metadata["phrasebank_sentences_checked"] > 0
    counts = {
        **metadata["split_counts"],
        **{n: metadata["sets"][n]["count"] for n in ("agree", "mixed")},
    }
    for name, count in counts.items():
        assert len((tmp_path / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()) == count
