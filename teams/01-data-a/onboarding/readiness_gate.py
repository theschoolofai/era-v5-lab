"""Offline preflight only; never launches jobs or grants training admission."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import jsonschema
from readiness_tracker import GATES, APPROVALS

ROOT = Path(__file__).resolve().parent


class GateError(ValueError):
    """Safe diagnostic authored by the validator, never raw report contents."""


STAGES = {
    'acquisition': (('metadata_terms',), ('source_selection', 'acquisition')),
    'production': (GATES, APPROVALS[:-1]),
    'training': (GATES, APPROVALS),
}


def require(condition, message):
    if not condition:
        raise GateError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, 'duplicate JSON key: ' + key)
            result[key] = value
        return result
    return json.loads(path.read_text(), object_pairs_hook=unique)


def pinned_file(root, reference):
    relative = Path(reference['path'])
    require(not relative.is_absolute() and '..' not in relative.parts,
            'evidence path must be relative without traversal')
    path = (root / relative).resolve()
    require(path.is_relative_to(root.resolve()) and path.is_file(),
            'evidence file missing or outside evidence root')
    require(re.fullmatch('[0-9a-f]{64}', reference['sha256']) is not None,
            'invalid evidence hash')
    require(digest(path) == reference['sha256'], 'evidence hash mismatch')
    return path


def require_gold_harm_tiers(reports, decision, pack_id):
    plans = decision.get('gold_harm_tiers')
    require(isinstance(plans, dict), 'gold/harm requires a reviewed tier plan by pack')
    approved = plans.get(pack_id)
    require(approved in (['R', 'T'], ['R', 'N']),
            'gold/harm requires an approved R+T or R+N plan for this pack')
    tiers = [report.get('tier') for report in reports]
    require(len(tiers) == len(approved) and all(tier in approved for tier in tiers)
            and all(tier in tiers for tier in approved),
            'gold/harm requires exactly one passing report per approved tier')
    for report in reports:
        if report['tier'] == 'R':
            continue
        reviewers, authors = report.get('reviewers'), report.get('authors')
        require(all(isinstance(names, list) and names
                    and all(isinstance(name, str) and name.strip() for name in names)
                    for names in (reviewers, authors)),
                'gold/harm reader and author lists must be nonempty')
        readers = {name.strip().casefold() for name in reviewers}
        author_ids = {name.strip().casefold() for name in authors}
        require(len(readers) >= 2 and readers.isdisjoint(author_ids),
                'gold/harm requires two independent readers distinct from authors')


def validate(request_path, assessment, decisions, evidence_root, stage):
    request = read(request_path)
    schema = read(ROOT / 'contracts/execution-request.schema.json')
    jsonschema.Draft202012Validator(schema).validate(request)
    request_hash = digest(request_path)
    require(re.fullmatch('[0-9a-f]{40}', request['implementation_revision'] or '') is not None,
            'implementation revision unresolved')
    require(re.fullmatch('[0-9a-f]{64}', request['cleaner_sha256'] or '') is not None,
            'cleaner hash unresolved')
    require(all(type(v) is int and v > 0 for v in request['resources'].values()),
            'resource limits unresolved')
    require(all(request['outputs'].values()), 'output locations unresolved')
    require(assessment['schema_version'] == 1 and decisions['schema_version'] == 1,
            'unsupported assessment/decision schema')
    require(assessment['execution_request_sha256'] == request_hash,
            'assessment scope is stale')
    sources = request['sources']
    ids = [s['pack_id'] for s in sources]
    require(len(set(ids)) == len(ids), 'duplicate request pack ID')
    for source in sources:
        require(source['pack_id'].startswith('b2-') and source['selection'] == 'proposed',
                'pack must be an explicitly proposed B2 candidate')
        require(source['revision'] and source['volume']['limit'] is not None,
                'source revision or volume unresolved')
        require(source['source_id'] != 'UNRESOLVED' and all(
            a['path'] != 'UNRESOLVED' and a['sha256'] for a in source['assets']),
            'source assets unresolved')
    packs = assessment['packs']
    require(len({p['pack_id'] for p in packs}) == len(packs), 'duplicate assessment pack ID')
    require({p['pack_id'] for p in packs} == set(ids), 'assessment pack scope differs')
    decision_rows = decisions['decisions']
    require(len({d['id'] for d in decision_rows}) == len(decision_rows), 'duplicate decision ID')
    by_decision = {d['id']: d for d in decision_rows}
    gates, approvals = STAGES[stage]
    for pack in packs:
        require(pack['implementation_revision'] == request['implementation_revision'],
                'pack implementation revision mismatch')
        for name in gates:
            gate = pack['gates'][name]
            require(gate['status'] == 'PASS' and not gate['blockers'],
                    pack['pack_id'] + ': gate not passed: ' + name)
            require(bool(gate['evidence']), 'missing gate evidence: ' + name)
            reports = []
            for evidence in gate['evidence']:
                report = read(pinned_file(evidence_root, evidence))
                require(report['result'] == 'PASS' and report['gate'] == name
                        and report['pack_id'] == pack['pack_id'], 'report result or scope mismatch')
                require(report['implementation_revision'] == request['implementation_revision']
                        and report['cleaner_sha256'] == request['cleaner_sha256']
                        and report['execution_request_sha256'] == request_hash,
                        'stale report revision, cleaner or input scope')
                reports.append(report)
            if name == 'gold_harm':
                adoption = by_decision[request['decision_references']['cleaner_adoption']]
                require_gold_harm_tiers(reports, adoption, pack['pack_id'])
        for name in approvals:
            approval = pack['approvals'][name]
            require(approval['status'] == 'APPROVED', 'approval pending: ' + name)
            ref = approval['decision_reference']
            require(ref == request['decision_references'][name], 'decision reference mismatch')
            decision = by_decision[ref]
            require(decision['status'] == 'APPROVED' and decision['kind'] == name
                    and decision['execution_request_sha256'] == request_hash
                    and pack['pack_id'] in decision['pack_ids']
                    and decision['authority'] and decision['reference'],
                    'decision pending, revoked or scope mismatch')
    return {'schema_version': 1, 'result': 'PASS', 'stage': stage,
            'execution_request_sha256': request_hash, 'packs': sorted(ids),
            'limitation': 'Offline preflight; decision authenticity and authority require human review.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('request', 'assessment', 'decisions', 'evidence-root'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--decisions-sha256', required=True)
    parser.add_argument('--stage', choices=STAGES, required=True)
    args = parser.parse_args()
    try:
        require(digest(args.decisions) == args.decisions_sha256, 'decision registry hash mismatch')
        result = validate(args.request, read(args.assessment), read(args.decisions),
                          args.evidence_root, args.stage)
        result['assessment_sha256'] = digest(args.assessment)
        result['decisions_sha256'] = args.decisions_sha256
    except (ValueError, KeyError, TypeError, OSError, jsonschema.ValidationError) as exc:
        # Do not echo input payloads or report content into terminal logs.
        print(json.dumps({'result': 'BLOCKED', 'error_type': type(exc).__name__,
                          'reason': str(exc) if isinstance(exc, GateError)
                          else 'Malformed or missing input; check the documented contract.'}))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
