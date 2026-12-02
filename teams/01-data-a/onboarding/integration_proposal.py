"""Build a standalone, unadopted cleaner proposal from explicitly scoped B2 routes.

The default selects only applicable unanimous proceed votes with executed pilots.
Extra hypothesis packs are opt-in experiments, never final reviewer decisions.
No production cleaner, scope, pack table or configuration is written.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import batch_onboarding as batch
import cleaning_decisions
from cleaning_trial import PIN, load_cleaner
import onboarding as b2
from output_safety import protect_raw_directory
from review_import import DEFAULT_LEDGER
from source_profiles import Profile

ROOT = Path(__file__).resolve().parent
CLEAN = ROOT.parent / 'spec_v1_1/clean.py'

# Appended to a verified copy of the pinned cleaner. All original packs still
# use its original entry point; new routes use actual IDs, never reference IDs.
EXTENSION = '''

# B2 EXPERIMENTAL PROPOSAL ONLY. No source acceptance or cleaner adoption.
_B2_PROPOSAL_ONLY = True
_B2_ROUTES = __ROUTES__
_B2_BASE_CLEAN = clean
_B2_BASE_SHARED_FACTORY = _shared_f1_rule

@cache
def _b2_blank_rule():
    def rule(doc):
        return ('keep' if doc['text'].strip() else 'drop', doc['text'])
    return rule

@cache
def _shared_f1_rule():
    original = _B2_BASE_SHARED_FACTORY()
    def rule(doc):
        route = _B2_ROUTES.get(doc.get('pack_id'))
        if route is None:
            return original(doc)
        text = doc['text']
        if route['f1_path'] == 'prose':
            out = _f1_prose(text)
            if isinstance(out, tuple):
                return ('drop', text)
            return ('fix' if out != text else 'keep', out)
        if route['f1_path'] == 'email_only':
            out = _f1_emails_only(text)
            return ('fix' if out != text else 'keep', out)
        if route['f1_path'] == 'code_parser':
            return original(dict(doc, lang_label=route['parser_label']))
        return original(doc)
    return rule

_RULE['f1_rule.py'] = _shared_f1_rule
_ID[_shared_f1_rule] = 'f1_rule.py'
_RULE['B2-PROPOSAL-BLANK-001'] = _b2_blank_rule
_ID[_b2_blank_rule] = 'B2-PROPOSAL-BLANK-001'
SCOPE['B2-PROPOSAL-BLANK-001'] = frozenset(_B2_ROUTES)
for _pack, _route in _B2_ROUTES.items():
    for _rid in _route['rule_ids']:
        SCOPE[_rid] = SCOPE[_rid] | frozenset({_pack})
    _FAMILY[_pack] = _route['family']

def clean(doc):
    route = _B2_ROUTES.get(doc.get('pack_id'))
    if route is None:
        return _B2_BASE_CLEAN(doc)
    return _run(doc, _b2_blank_rule, *(_RULE[rid] for rid in route['rule_ids']))
'''


def route_for(row, cleaner):
    if not row['metadata_complete']:
        return None
    profile = Profile(row['proposed_profile'], cleaner, privacy=row['privacy_reference'])
    rules = [rid for rid, _, _ in profile.rules]
    if not rules or len(rules) != len(set(rules)):
        raise ValueError('proposal requires nonempty unique production rules')
    privacy = row['privacy_reference']
    if privacy:
        ref = privacy['reference_pack']
        path = ('code_parser' if ref.startswith('code-') else
                'email_only' if ref == 'cadj-commits' else 'prose')
        family = cleaner._FAMILY.get(ref, 'sci' if path == 'prose' else 'code')
    else:
        path = 'prose' if row['proposed_profile'] == 'math-shared-v1' else 'english'
        family = 'math' if path == 'prose' else 'english'
    return {'f1_path': path, 'parser_label': privacy['lang_label'] if privacy else None,
            'family': family, 'rule_ids': rules, 'blank_policy': 'drop; proposed, not adopted'}


def prepare(output, *, reviews=DEFAULT_LEDGER, hypothesis_packs=()):
    output = Path(output)
    if output.exists():
        raise ValueError('use a fresh integration proposal directory')
    if not output.resolve().is_relative_to((Path.cwd() / 'out').resolve()):
        raise ValueError('experimental cleaner must stay under local out/')
    cleaner = load_cleaner(CLEAN)
    rows = cleaning_decisions.decisions(reviews=reviews)
    hypotheses = set(hypothesis_packs)
    if len(hypotheses) != len(hypothesis_packs) or not hypotheses <= {r['pack_id'] for r in rows}:
        raise ValueError('duplicate or unknown hypothesis pack')
    routes, proposals = {}, []
    for row in rows:
        route = route_for(row, cleaner)
        consensus = (row.get('review_subject_matches') is True
            and row.get('review_agreement') == 'AGREEMENT'
            and len(row.get('review_votes', [])) == len(row['per_pack_reviewers'])
            and all(v['applicable'] and v['disposition'] == 'PROCEED_TO_INTEGRATION_CANDIDATE'
                    for v in row['review_votes'])
            and row['historical_execution_status'] == 'executed_candidate')
        explicit = row['pack_id'] in hypotheses
        if explicit and route is None:
            raise ValueError('hypothesis cannot override unresolved metadata')
        selected = route is not None and (consensus or explicit)
        if selected:
            routes[row['pack_id']] = route
        proposals.append({'pack_id': row['pack_id'], 'selected': selected,
            'selection': 'EXPLICIT_HYPOTHESIS' if explicit and not consensus else
                         'UNANIMOUS_PROFILE_PROPOSAL' if selected else 'WITHHELD',
            'review_agreement': row.get('review_agreement'),
            'review_subject_matches': row.get('review_subject_matches'),
            'historical_execution_status': row['historical_execution_status'],
            'route': route, 'review_disposition': 'PENDING',
            'approval_status': 'PENDING', 'training_admission': 'BLOCKED'})
    if not routes:
        raise ValueError('no explicitly scoped proposal routes selected')
    protect_raw_directory(output)
    code = CLEAN.read_text(encoding='utf-8') + EXTENSION.replace('__ROUTES__', repr(dict(sorted(routes.items()))))
    candidate = output / 'candidate_clean.py'
    candidate.write_text(code, encoding='utf-8')
    # Byte/hash verification and real entry-point execution happen again in the
    # dispatch runner. This compile check never writes to the production module.
    compile(code, str(candidate), 'exec')
    proposal = {'schema_version': 1, 'production_base_sha256': PIN,
        'candidate_sha256': b2.sha256(candidate), 'builder_sha256': b2.sha256(Path(__file__)),
        'review_ledger_sha256': b2.sha256(reviews), 'selected_packs': sorted(routes),
        'selected_rows': len(routes), 'withheld_rows': len(rows) - len(routes),
        'f1_paths': dict(Counter(r['f1_path'] for r in routes.values())),
        'packs': proposals, 'approval_status': 'PENDING', 'training_admission': 'BLOCKED',
        'production_ready': False,
        'limitations': ['proposal votes are not gold/harm or adoption approval',
                       'secret-rule coverage and disputed profile changes are not resolved',
                       'blank drop and internal F1 routing require cleaner-owner review',
                       'converter NFC is assumed; no cleaner NFC rule is added']}
    batch.save_json(output / 'proposal.json', proposal)
    return proposal


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reviews', type=Path, default=DEFAULT_LEDGER)
    parser.add_argument('--hypothesis-pack', action='append', default=[],
                        help='Explicit experimental route; does not override metadata or approve a profile')
    args = parser.parse_args()
    result = prepare(args.out, reviews=args.reviews, hypothesis_packs=args.hypothesis_pack)
    print(json.dumps({k: result[k] for k in ('selected_rows', 'withheld_rows', 'f1_paths',
                                           'candidate_sha256', 'approval_status')}))
