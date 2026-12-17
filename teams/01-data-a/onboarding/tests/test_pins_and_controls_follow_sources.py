"""The cleaner pins and the control count the onboarding code uses must match the files they name.

Tests used to carry hand-written copies (a cleaner hash tied to pipeline/clean.json, 38 controls) that went stale
when production moved on and the pack table grew. These fail the day a pin or a count drifts from its source, and
they need no edit when pipeline/clean.json moves to a newer cleaner: the onboarding work is tied to frozen cleaners.
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cleaning_trial
import integration_proposal as integration
import onboarding as b2
import production_dispatch_bundle as bundle

TEAM = ROOT.parent


def test_frozen_cleaner_pins_are_the_hashes_of_their_files():
    # The onboarding work is built on two frozen cleaners, not on the one pipeline/clean.json pins now.
    assert cleaning_trial.PIN == b2.sha256(TEAM / 'spec_v1_1/clean.py') == b2.sha256(bundle.CLEAN)
    assert integration.CLEAN == bundle.CLEAN
    assert integration.R6_PIN == b2.sha256(TEAM / 'spec_v1_3/clean.py') == b2.sha256(integration.R6_CLEAN)


def test_control_count_is_the_production_pack_table(tmp_path, monkeypatch, pack_controls):
    monkeypatch.chdir(tmp_path)
    file = tmp_path / 'decisions.json'
    file.write_text(json.dumps({'cleaner_sha256': cleaning_trial.PIN, 'packs': []}))
    spec = bundle.prepare(file, tmp_path / 'out/bundle')
    manifest = b2.read_json(tmp_path / 'out/bundle/manifest.json')
    controls = {s['pack_id'] for s in manifest['shards']}
    assert spec['existing_pack_controls'] == spec['parts'] == pack_controls == len(controls)
    assert controls == set(json.loads((TEAM / 'shards/pack_table.json').read_text())['packs'])
