"""Queue rules R2 (docs/queue_rules_v1.md): result.json's device_count takes the values `Devices:` takes.

    cd teams/07-infrastructure && python -m pytest queue/test_queue_device_counts.py -q

R2 allows 0 (CPU), 1, 2 or 8 devices, and result.json's device_count equals `Devices:`. When MAX_DEVICES went from
2 to 8 for the 8-GPU node, the result.json check kept "1 to MAX_DEVICES", so 3 to 7 GPUs passed (and a negative
count). test_queue_rules.py's over5-devices case (3 GPUs) has failed on main since.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import queue_rules as qr  # noqa: E402
from test_queue_rules import REQUEST, RID, good_result, make_out, write_request  # noqa: E402


@pytest.mark.parametrize("count", [1, 2, 8])
def test_result_json_accepts_each_gpu_count_r2_allows(tmp_path, count):
    assert qr.check_out(make_out(tmp_path, good_result(device_kind="gpu", device_count=count)), RID) == []


@pytest.mark.parametrize("count", [-1, 3, 4, 5, 6, 7, 9, 16])
def test_result_json_refuses_every_other_gpu_count(tmp_path, count):
    problems = qr.check_out(make_out(tmp_path, good_result(device_kind="gpu", device_count=count)), RID)
    assert any("devices" in p and "(R2)" in p for p in problems), problems


@pytest.mark.parametrize("devices,hardware", [("2", "2 GPUs"), ("8", "8 GPUs")])
def test_a_request_for_2_or_8_devices_passes(tmp_path, devices, hardware):
    text = REQUEST.replace("Devices:         1", f"Devices:         {devices}").replace(
        "Hardware:        1 GPU", f"Hardware:        {hardware}")
    assert qr.check_request(write_request(tmp_path, text)) == []


def test_the_devices_message_names_every_allowed_count(tmp_path):
    problems = qr.check_request(write_request(tmp_path, REQUEST.replace("Devices:         1", "Devices:         9")))
    assert any("must be 0 (CPU), 1, 2 or 8 (R2)" in p for p in problems), problems
