"""Architecture arms at 49M on the KE2 model: one change each against the same base.

Arms (one change each against ``base``): vocabulary dropout rates, an n-gram memory on the input side (n = 2, 3, 4),
attention across earlier layers' outputs, and a shared multi-token-prediction block. Team 5's trainer
(``teams/05-architecture/harness/train_week2.py``) runs every arm unchanged; ``install`` patches its module globals for
the life of one process, so one process trains one arm (as ``teams/04-ke2/src/units/run_units.py`` does for #1098).
"""
