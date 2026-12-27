"""Seven deliberate breaks of the swap in audit/medicine_replacement_check.py, and two correct changes of the code-go report: the
real-sheet test must fail on each break, and pass on the unbroken copy and on both report changes.

    python3 teams/01-data-a/jobs/logs/2026-12-15-medicine-test-fix/breaks.py      (from the repository root)

Each change is made in a copy of the files the test reads, in a temporary folder. The repository is not changed.
Exit code 0 only when the unbroken copy and both report changes pass and every break fails. A break counts as caught only
when pytest exits 1 (a test failed); any other exit (an import error, no test collected) is reported as an error, not as a
caught break.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TEAM = Path("teams/01-data-a")
CHECKER = TEAM / "audit" / "medicine_replacement_check.py"
REPORT = TEAM / "audit" / "code-go_audit_smitasasindran.md"
TEST = TEAM / "tests" / "audit" / "test_medicine_replacement_check.py"
COPY = [CHECKER, TEST, TEAM / "spec_v1_1" / "sheets" / "specv1_1.md", *sorted((TEAM / "audit").glob("code-go_audit_*.md"))]

END = "    return sheet\n\n\ndef run("
LOOP = "    for card in cards:\n        m = sheet_block(sheet, card.old_id)"
SWAP = "        sheet = sheet[:m.start(1)] + in_place(card, m.group(1)) + sheet[m.end(1):]"
RETURN = "    return code\n\n\ndef swapped_sheet("
E4_STATUS = ('RULE_ID = "DA-E4-011"\nSOURCE_RULE_ID = "DA-E4-005"\nCODE = "E4"\nACTION = "fix+drop"\nSTAGE = "30"\n'
             'STATUS = "PROPOSAL"\n')
A6_SPEC = ('    return _std(medicine_a6(doc), doc["text"])\n\n_spec_source_medicine = medicine\n\n'
           "SPEC_PACKS = {'code-cpp', 'code-go', 'code-java', 'code-js-ts', 'code-python', 'code-rust'}\n")
NEW_ID = "    code = code.replace(f'RULE_ID = \"{card.new_id}\"', f'RULE_ID = \"{card.old_id}\"', 1)"
BREAKS = [
    ("none (control)", CHECKER, None, None, "pass"),
    ("a heading outside the cards changes", CHECKER, END, '    return sheet.replace("## ", "##  ", 1)\n\n\ndef run(', "fail"),
    ("the second card is not swapped", CHECKER, LOOP, LOOP.replace("in cards:", "in cards[:1]:"), "fail"),
    ("the new code goes after the fence, not inside it", CHECKER, SWAP,
     '        sheet = sheet[:m.end(0)] + "\\n" + in_place(card, m.group(1)) + sheet[m.end(0):]', "fail"),
    ("a newline is added at the end of the sheet", CHECKER, END, '    return sheet + "\\n"\n\n\ndef run(', "fail"),
    ("the card keeps the new rule ID", CHECKER, NEW_ID, "    code = code", "fail"),
    ("a line is added to the report's code", CHECKER, RETURN, "    return code + 'garbage = 1\\n'\n\n\ndef swapped_sheet(", "fail"),
    ("a second STATUS line is added to the card", CHECKER, RETURN, "    return code + 'STATUS = \"ADOPTED\"\\n'\n\n\ndef swapped_sheet(", "fail"),
    ("report change: DA-E4-011's STATUS is ADOPTED", REPORT, E4_STATUS, E4_STATUS.replace('"PROPOSAL"', '"ADOPTED"'), "pass"),
    ("report change: DA-A6-004's SPEC_PACKS is computed from a SCOPE", REPORT, A6_SPEC, A6_SPEC.replace(
        "SPEC_PACKS = {", 'SCOPE = {"DA-A6-001": frozenset({').replace("}\n", '})}\nSPEC_PACKS = SCOPE["DA-A6-001"]\n'), "pass"),
]


def run_one(path, old, new):
    with tempfile.TemporaryDirectory() as tmp:
        for f in COPY:
            (Path(tmp) / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, Path(tmp) / f)
        if old is not None:
            p = Path(tmp) / path
            text = p.read_text(encoding="utf-8")
            if text.count(old) != 1:
                sys.exit(f"the text to change is not in {path} exactly once: {old!r}")
            p.write_text(text.replace(old, new), encoding="utf-8")
        r = subprocess.run([sys.executable, "-m", "pytest", str(TEST), "-q", "-p", "no:cacheprovider", "-k", "real_report"],
                           cwd=tmp, capture_output=True, text=True)
        out = r.stdout.splitlines()
        why = next((l.strip() for l in out if l.startswith(">")), "")  # the line of the test that failed
        message = next((l[1:].strip() for l in out if l.startswith("E ")), "")  # and what it reported
        got = {0: "pass", 1: "fail"}.get(r.returncode, f"error (pytest exit {r.returncode})")
        return got, (out[-1] if out else r.stderr.strip()), why, message


def main():
    bad = 0
    for name, path, old, new, want in BREAKS:
        got, last, why, message = run_one(path, old, new)
        bad += got != want
        print(f"{'ok ' if got == want else 'BAD'} {name}: expected {want}, got {got} ({last})")
        if why:
            print(f"      failing line: {why[1:].strip()}")
        if message:
            print(f"      message: {message}")
    print(f"{len(BREAKS) - bad} of {len(BREAKS)} as expected")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
