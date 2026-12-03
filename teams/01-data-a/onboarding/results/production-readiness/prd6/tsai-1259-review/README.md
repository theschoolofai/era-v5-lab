# TSAI #1259 review fixes

B1 correction #1263 is pinned at `c8cfa1784f18826ec1f45bed8f68a2f06a787266`.
Current eligibility reads the new inventory snapshot; historical snapshots and
replay outputs remain unchanged. The unchanged ranking still matches supply.
The new regression checks current supply equality, old/new identity agreement,
the corrected revision and rejection of a modified snapshot.

Four proposed exact-path hygiene exceptions cover synthetic retina filenames
and a portable temporary-output example, as requested. They are recorded in
[pr_hygiene_allowlist.txt](pr_hygiene_allowlist.txt), a full copy of the base list
plus the four requested entries. The required guard prohibits student edits to
`tools/`, so TSAI must apply these entries to the central allow-list. The central
file is unchanged by this PR. The local hygiene check with this proposed list
passes; CI continues to use its base list and reports the seven advisory false
hits until TSAI applies the exceptions. No detector or path restriction changes.

Validation command (repository environment with PyArrow, jsonschema and
tree-sitter-language-pack installed):

```bash
python3 -m pytest teams/01-data-a/onboarding/tests teams/01-data-a/spec_v1_1/tests/test_clean_regressions.py tests/test_pr_hygiene_check.py -v -ra
```

Full output: [tests.txt](tests.txt). Interpreter/checkout paths and synthetic email/token values in parametrized
test IDs were replaced with placeholders; trailing whitespace was stripped.
Every test result remains present. Result: 485 passed,
2 subtests passed, zero skipped. All six code-language parser regressions and
the generic-code clean-path regression ran. A focused intake rerun passed all
13 tests after a test-expression readability edit. No production configuration,
cleaner pin, accepted source or historical evidence changed.
