"""What a run's manifest recorded for dedup: the stages recorded, the dedup counts and the dedup checks.

  python3 -I show_dedup.py <label> <pipeline_manifest.json>"""
import json, sys

label, m = sys.argv[1], json.loads(open(sys.argv[2], encoding="utf-8").read())
dedup = next((s for s in m["stages"] if s["stage"] == "dedup"), None)
print(f"{label}: stages recorded {[s['stage'] for s in m['stages']]}")
print(f"  dedup counts: {dedup['counts'] if dedup else None}")
for c in (dedup or {}).get("checks", []):
    print(f"  {'ok  ' if c['ok'] else 'FAIL'} {c['check']}: {c['detail']}")
