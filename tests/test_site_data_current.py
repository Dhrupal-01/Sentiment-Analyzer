"""The committed site data is what scripts/build_site_data.py makes of the committed inputs.

When a report or the site's schema changes, this fails until the script is rerun:
python scripts/build_site_data.py
"""

from pathlib import Path

import scripts.build_site_data as site

ROOT = Path(__file__).resolve().parents[1]


def test_the_committed_site_data_is_current() -> None:
    committed = (ROOT / site.OUTPUT).read_text(encoding="utf-8")
    assert committed == site.dumps(site.build(ROOT)), (
        f"{site.OUTPUT} differs from what the inputs give: run python scripts/build_site_data.py"
    )
