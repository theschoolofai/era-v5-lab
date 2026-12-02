Thanks @theschoolofai and @shankarpandala. All points are addressed in the latest commit.

TSAI:
1. Every id you listed is dropped (ids and reason only, in `CRIME` in `ke2_names_te_finalize.py`): `violent_death` 17 (homicide, murder, capital punishment or killed by, including Q3595158 and Q6167777) and `convicted` 6.
2. The 12 suicide ids are dropped too (reason `suicide`; Q2573793 is counted as `militant`).
3. I also screened every kept person on Wikidata myself (`ke2_te_wd_fetch.ipynb`: manner and cause of death, killed by, conviction, charge, place of detention, occupation, party, membership, events, description). That found 15 more: 9 suicide, 1 murder victim, 4 detained in a criminal case, 1 convicted by a colonial court. All 15 are dropped. Kept: illness, accident, death in battle, protest fasts, and political detention.
4. In all, 69 person ids are dropped, and all are removed from the kept raw pull, so no file in the repo has these rows.

Data B:
- Militants: Q2573793, Q1067913, Q3764858 and Q4750595 dropped (reason `militant`).
- Religious buildings are structures now (as #969): 22 rows dropped, plus 1 cathedral. `heritage` is no longer a place word: the palace and the orphanage are dropped, and the club is retagged `org`. The 3 forts stay as places.
- Header: 8 columns, written out explicitly.
- ZWNJ: `name_te` now uses the item's own Telugu label (wbgetentities, fetched 2 Dec into `ke2_te_wd_label_te.tsv`) where it differs only by U+200C: 551 rows fixed. Q5294837 is now మెక్‌గవ్రాన్.
- `translated()` loops over `sorted(...)`; the drop log is identical across hash seeds, and the md per-word table is recomputed.
- The 4 slips (Q6747692, Q6951766, Q1540640, Q15697533) are dropped with a reason.

New counts:
- `ke2_names_te_v1.csv`: 9,262 pairs (5,306 people, 3,903 places, 53 orgs), sha256 `df87ae2f396157445a3c3790bdd632c80df3c6030c26343016267dd188626a11`
- `ke2_names_te_raw_20261128.csv`: 11,075 rows, sha256 `aa74b5a89e9e689fe848c47d87c7083cd431b8d4b8efe0fbdbbf220952280cd4`
- Dropped: reader 163, review 16, translated 788, not aligned 575, place class 271. Kept plus dropped is 11,075.

Agreed on squash merge, so the full earlier pull stays out of main.
