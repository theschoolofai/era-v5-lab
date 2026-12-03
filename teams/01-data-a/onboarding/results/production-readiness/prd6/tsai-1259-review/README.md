# TSAI #1259 review fixes

B1 correction #1263 is pinned at `c8cfa1784f18826ec1f45bed8f68a2f06a787266`.
Current eligibility reads the new inventory snapshot; historical snapshots and
replay outputs remain unchanged. The unchanged ranking still matches supply.
The new regression checks current supply equality, old/new identity agreement,
the corrected revision and rejection of a modified snapshot.

Four exact-path hygiene exceptions cover synthetic retina filenames and a
portable temporary-output example, as requested. The existing allow-list format
exempts content checks for those files; it does not change the detectors or size
checks. CI uses the base branch allow-list, so these entries must be merged before
that workflow uses them.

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
