# PRD-3 item 3, part B: phone and address privacy on the B2 routes

What each B2 cleaning route does to emails, phone numbers and street addresses, measured on synthetic strings, and a
proposed policy for each source group. The policy is a proposal for TEJASKUMAR-REDDY-J (policy), Kunal (rules) and
smitasasindran (quality and performance); nothing is decided, and no cleaner, scope or profile changes here.

```bash
python3 -I -B teams/01-data-a/onboarding/results/prd3-privacy-v1/probe_phone_address.py
```

`probe_phone_address.py` builds one representative pack of each route as B2 builds it (`source_profiles.Profile`,
`candidate_privacy.ExperimentalProfile`) with the pinned cleaner `b9e78f73…`, loaded in memory, and runs 488 cases:
twelve synthetic values in five contexts on eight routes, plus a filler-only control per route. `probe_results.csv`
holds one outcome per case (masked, kept or dropped) and no text.

Speed and tests: 0.41 s wall time on one laptop, CPU only; onboarding tests 449 passed. The run log, pins and output
hash are in [jobs/logs/2026-12-03-prd3-item3](../../../jobs/logs/2026-12-03-prd3-item3/README.md).

- **Values:** one email at a made-up domain, built at run time; four phones (US, US international, UK domestic, Indian
  mobile; the US and UK numbers are from ranges reserved for fiction); three made-up street addresses (US, UK, India);
  four values that are not contact data (an IP address, a part number, a timestamp, coordinates).
- **Contexts:** a private label ("Home phone: …"), a contact card (a name line, then the value alone), a first-person
  sentence ("My mobile number is …"), a plain label ("Phone: …") and a comment in a small function.
- **Two things the probe has to avoid:** the F1 rules exempt reserved and example domains (`.invalid`, `.test`,
  `example.*`) by design, and DA-F1-005 keeps every contact detail within six lines of an organisation word. The email
  domain and the filler are chosen so neither applies.

## What each route masks

| Route (packs) | Email | Phones | Addresses | Not contact data |
|---|---|---|---|---|
| email-only via `cadj-commits` (92), email experiment (17) | 5 of 5 | 0 of 20 | 0 of 15 | none masked |
| code parser (15) | 1 of 5: in the comment only | 3 of 20: in the comment only | 2 of 15: in the comment only | none masked |
| prose F1: science (5), math (7), Nemotron (1), markup experiment (9) | 5 of 5 | 3 of 20: with a private label only | 0 of 15 | none masked |
| `english-shared-v1`, which runs DA-F1-005 (18) | 5 of 5 | 15 of 20: all but the Indian mobile | 10 of 15: US and UK, not India | none masked |

Every control document was kept unchanged, and no case was dropped.

## Why, in the pinned cleaner

- **Email-only:** `cadj-commits` masks emails only, never a phone or address and never a drop. The cleaner records why:
  on its sample the phone and address patterns hit IP addresses, part numbers, colour values and pixel arrays.
- **Code parser:** a value is masked only inside a comment or a string, found with tree-sitter.
- **Prose F1:** a phone is masked when a private label sits on it ("Home:", "Cell", "Mobile", "Personal" and similar),
  or when it stands alone on its line below at least two personal fields (a name plus an address, email or handle); a
  name with a phone alone is not enough, because directories of organisations look the same, and "Phone:" alone is
  not private evidence. An address is masked only after "Home:" or with a masked phone or email close behind it. The
  UK domestic form (`020 7946 0018`) fits neither phone pattern.
- **DA-F1-005 (the English F1):** masks any phone, and any street address of the "number, name, street word" form on a
  line of up to 120 characters, unless an organisation word is within six lines or the whole page speaks as an
  organisation ("call us", "our office"). Indian mobiles and Indian addresses fit neither of its patterns. The Indic
  path (`ind-*` packs only) has its own mobile rule.

## Proposed policy, by source group

| Source group | Route today | Proposal | Evidence still needed |
|---|---|---|---|
| English web and prose (18) | DA-F1-005 | keep as is | none beyond item 4's gold |
| Markup and OPC web code (9) | prose F1 outside markup | candidate: DA-F1-005 on the prose spans the markup route already separates, in place of prose F1; code and math spans stay as they are | real-row counts of phone and address matches in markup prose, and gold, to see whether numbers in prose about code are masked |
| Code, compiler IR, shell and build (email-only and code parser) | email-only, or the parser's comments and strings | keep: the false-positive risk the cleaner records applies here | none |
| Notebooks and GitHub issues (part of the 17 on the email experiment) | email-only | open: issue text and notebook markdown are prose, where a person may post a phone or address | real-row counts of candidate matches on the issue and notebook samples, read by two people |
| Science (5) and math (8) | prose F1 | keep: author contacts in papers are mostly public roles; addresses stay unmasked | none beyond item 4's gold |
| Any English route with Indian numbers or addresses | not matched (prose F1: only with a private label) | open: whether the Indic mobile rule should also run on English text | real-row counts of `+91` numbers on the English and markup samples |

The markup proposal is Smita's point 3 on `218737cf`, now measured: prose F1 keeps a US or UK phone unless a private
label sits on it, and every street address, where DA-F1-005 masks both. Running DA-F1-005 on more packs is a scope change
in the production cleaner, which is its owner's call; here it is listed as the option to test, not made.

## Not covered

- Synthetic strings only: no real B2 row was read, so nothing here measures harm or how often each case occurs.
- One pack per route; the route, not the pack, decides the outcome for these strings.
- Secret rules (keys and tokens) are part A's finding, not tested here.
- Side note for the B2 owner: the OpenWebMath trial's synthetic F1 check (`cleaning_trial.py`) uses an `example.net`
  address, which the prose F1 exempts, so its "email not masked" result does not show whether F1 runs.
