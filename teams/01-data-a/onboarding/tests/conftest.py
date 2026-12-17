"""Shared values the onboarding tests must read from their source, not hard-code."""
import json
from pathlib import Path

import pytest

TEAM = Path(__file__).resolve().parents[2]


def production_packs():
    """The packs of the production pack table; the dispatch bundle runs one control per pack."""
    return json.loads((TEAM / 'shards/pack_table.json').read_text())['packs']


@pytest.fixture(scope='session')
def pack_controls():
    return len(production_packs())


@pytest.fixture(scope='session')
def control_statuses():
    """How the pinned cleaner (cleaning_trial.PIN) treats each production pack: its own table decides."""
    import sys
    sys.path.insert(0, str(TEAM / 'onboarding'))
    from cleaning_trial import load_cleaner
    import production_dispatch_bundle as bundle
    known = set(load_cleaner(bundle.CLEAN)._FAMILY)
    packs = production_packs()
    cleaned = sum(pack in known for pack in packs)
    return {'cleaned': cleaned, 'unsupported_passthrough': len(packs) - cleaned}
