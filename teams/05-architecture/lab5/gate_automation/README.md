# Gates run on every run report, and block the next stage (Team 5, follow-up to #893)

**Status, 30 Nov: plan (draft PR).** TSAI's review of #893 (approved, 30 Nov):

> run the gate checker automatically on every run report, and make a failed gate block the next stage's job request.

## Today

`lab5/go_no_go/check_gates.py` (#951, @asraj) reads a run record and prints PASS, FAIL or PENDING for each gate in `gates_v1.yaml`, with exit codes 0, 1 and 2. It runs only when someone calls it. `harness/run_report.py` writes the run report separately.

## The change

1. **Every run report runs the gates.**
   - `run_report.py` calls the checker on the run's folder and writes its result next to the report: `gates.json`, with each gate's status and its inputs' sha256.
   - The report shows a gates section.
   - Any inputs the report already knows (restart test, eval, fit, Team 9 holds) are passed through.
2. **A failed gate blocks the next stage.**
   - A job request for the next stage names the run it follows (a "Follows:" line in the job template).
   - A check (`lab5/go_no_go/check_request.py`, also usable in CI) reads that run's `gates.json` and refuses the request when any gate is FAIL. PENDING blocks too, as the sheet already says ("PENDING is a no-go").
   - An explicit override needs the lead's and TSAI's names in the request.
3. **Tests:**
   - a report gets its `gates.json`;
   - a FAIL or PENDING blocks the request;
   - all PASS lets it through;
   - an override needs both names.

## With others

- The checker and sheet are @asraj's (#951). This wraps them; it doesn't change them.
- The job template and queue rules are Team 7's. The "Follows:" line is proposed to them.

## Plan and dates

| Step | What | By |
|---|---|---|
| 1 | This plan | Mon 30 Nov |
| 2 | Gates in every run report; `gates.json` | Wed 2 Dec |
| 3 | The request check, the template line, tests; PR ready | Thu 3 Dec |
