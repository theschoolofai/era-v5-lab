"""Experimental privacy helpers, embedded into isolated cleaners only.

Recognised login targets are retained; explicit URL passwords are masked.
Notebook/issue forms are recognised too: IPython ``!``/``%sx`` escapes, pasted
terminal prompts, driver-qualified connection URLs and quoted argv lists.
Markup prose uses the pinned prose rule. Embedded math and unsupported code
receive email-only treatment, so their phone/address coverage remains open.
No production policy, cleaner pin or reviewer disposition is changed here.
"""
import bisect as _b2_bisect
import json as _b2_json
import os as _b2_os
import re as _b2_re
import shlex as _b2_shlex
import unicodedata as _b2_ud

_B2_SCHEMES = {'http', 'https', 'git+https', 'ssh', 'git', 'ftp', 'ftps', 'sftp',
               'postgres', 'postgresql', 'mysql', 'mongodb', 'redis'}
# Driver-qualified connection strings (mysql+pymysql://, mongodb+srv://) are
# matched by their base scheme; notebooks use them for database logins.
_B2_DRIVER_BASES = {'postgres', 'postgresql', 'mysql', 'mariadb', 'mongodb', 'redis', 'rediss',
                    'mssql', 'oracle', 'amqp', 'amqps'}
_B2_URL = _b2_re.compile(r'''(?i)\b(?P<scheme>[a-z][a-z0-9+.-]*)://(?P<authority>(?:<SECRET>|[^\s/\?#"'`<>])+)''')
_B2_HOST = _b2_re.compile(r'(?:[A-Za-z0-9][A-Za-z0-9.-]*|\[[0-9A-Fa-f:]+\])(?::[0-9]+)?\Z')
_B2_USER_HOST = r'[A-Za-z0-9._-]+@[A-Za-z0-9][A-Za-z0-9.-]*'
# Pasted terminal prompts: "user@host:~/dir$" and "[user@host dir]$", with an
# optional "(venv)" prefix. Only the prompt's login is protected.
_B2_PROMPT_BODY = (r'(?:\([\w.-]+\)[ \t]+)?(?:(?P<plogin>' + _B2_USER_HOST + r'):[^\s]*'
                   r'|\[(?P<blogin>' + _B2_USER_HOST + r')(?:[ \t][^\]\n]*)?\])[$#](?=[ \t]|$)')
_B2_PROMPT = _b2_re.compile(r'(?m)^[ \t]*' + _B2_PROMPT_BODY)
# SCP-style git remotes (git@host:org/repo). The pinned email-only rule already
# keeps them; the pinned prose rule masks them, so web pages about code need this.
_B2_GIT_REMOTE = _b2_re.compile(r'(?<![\w.+-])git@[A-Za-z0-9][A-Za-z0-9.-]*(?=:[\w~./-])')
_B2_COMMAND = _b2_re.compile(
    r'(?m)(?:^|[;&|]|\$\()[ \t]*(?:(?:RUN|COMMAND|then|do|exec|env|time)[ \t]+)*(?:' + _B2_PROMPT_BODY.replace('?P<plogin>', '?:').replace('?P<blogin>', '?:') + r'[ \t]*)?'
    r'(?:\$[ \t]+|@[ \t]*|![ \t]*|%(?:sx|system)[ \t]+)?(?:sudo[ \t]+)?'
    r'(?P<command>ssh|scp|rsync|sftp|psql|mysql|plink|pscp|mosh)(?:\.exe)?\b(?P<args>[^\n;&|)]*)')
# subprocess-style argument lists: ["ssh", "user@host", ...]. Elements with
# quotes or escapes inside are not mapped and stay under email-only privacy.
_B2_ARGV = _b2_re.compile(r'''\[[ \t]*(?P<q>["'])(?P<command>ssh|scp|rsync|sftp|psql|mysql)(?P=q)'''
                          r'''(?:[ \t]*,[ \t]*(?:"[^"'\\\n]*"|'[^"'\\\n]*'))+''')
_B2_TOKEN = _b2_re.compile(r'''(?:[^\s"'\\]+|\\.|"(?:[^"\\]|\\.)*"|'[^']*')+''')
_B2_TARGET = _b2_re.compile(r'(?P<login>[A-Za-z0-9._-]+@(?:[A-Za-z0-9][A-Za-z0-9.-]*|\[[0-9A-Fa-f:]+\]))(?P<path>:[^\s]*)?\Z')
_B2_VALUE_OPTIONS = {
    'ssh': {'-p', '-i', '-l', '-o', '-F', '-J', '-L', '-R', '-D', '-S', '-W', '-b', '-c', '-m'},
    'scp': {'-P', '-i', '-o', '-F', '-J', '-S', '-c', '-l'},
    'rsync': {'-e', '--rsh', '--port', '--exclude', '--include'},
    'sftp': {'-P', '-i', '-o', '-F', '-J', '-b'},
    'psql': {'-h', '-p', '-U', '-d', '--host', '--port', '--username', '--dbname'},
    'mysql': {'-h', '-P', '-u', '--host', '--port', '--user'},
}
_B2_FLAG_OPTIONS = {
    'ssh': set('-4 -6 -A -a -C -f -G -g -K -k -M -N -n -q -s -T -t -V -v -X -x -Y -y'.split()),
    'scp': set('-3 -4 -6 -B -C -O -p -q -r -R -s -T -v'.split()),
    'rsync': set('-a -r -v -z -P -av -avz --archive --recursive --verbose --compress --dry-run'.split()),
    'sftp': set('-4 -6 -a -C -f -q -r -v'.split()),
    'psql': set('-A -q -t -X -w -W'.split()), 'mysql': set('-A -B -N -q --ssl'.split()),
}
_B2_PARSERS = {'python': 'python', 'py': 'python', 'javascript': 'javascript', 'js': 'javascript',
               'typescript': 'typescript', 'ts': 'typescript', 'cpp': 'cpp', 'c++': 'cpp',
               'java': 'java', 'go': 'go', 'rust': 'rust'}


def _b2_urls(text, *, require_literal_host=True):
    for match in _B2_URL.finditer(text):
        authority = match.group('authority')
        userinfo, sep, host = authority.rpartition('@')
        scheme = match.group('scheme').lower()
        known = scheme in _B2_SCHEMES or scheme.split('+')[0] in _B2_DRIVER_BASES
        if known and sep and userinfo and host and (not require_literal_host or _B2_HOST.fullmatch(host)):
            yield match, userinfo, host


# Explicit variable/template forms are preserved; defaults and lowercase bare
# dollar strings are not exempt. Bare uppercase $NAME remains syntactically
# ambiguous and is a documented limit, not proof that a password is absent.
_B2_PASSWORD_PLACEHOLDER = _b2_re.compile(
    r'\{[A-Za-z_]\w*\}|\$\{[A-Za-z_]\w*\}|\$[A-Z_][A-Z0-9_]*|'
    r'\$\([A-Za-z_]\w*\)|%[A-Za-z_]\w*%|\$env:[A-Za-z_]\w*|'
    r'\{\{[A-Za-z_]\w*\}\}|%\([A-Za-z_]\w*\)s|%s|<[A-Za-z_]\w*>|\*+')
# A user part that is itself a credential (https://<token>@github.com, Sentry DSN
# keys): known token prefixes, or 20+ word characters mixing letters and digits.
_B2_TOKEN_USER = _b2_re.compile(r'(?:gh[pousr]_|github_pat_|glpat-|xox[abprs]-)[\w-]+'
                                r'|(?=[\w-]*\d)(?=[\w-]*[A-Za-z])[\w-]{20,}')
# Protect only retina image names. Source suffixes md/py/rs are also real country
# domains, so the candidate must not inherit the broad filename exemption.
_B2_FILE_NAME = _b2_re.compile(r'(?i)(?<![\w.+-])[\w.+-]+@\d+x\.(?:png|jpe?g|svg|gif|webp)(?![\w-])')
_B2_FILE_TLD_EMAIL = _b2_re.compile(
    r'(?i)(?<![\w.+-])[A-Za-z0-9][A-Za-z0-9._%+-]*@(?:[A-Za-z0-9-]+\.)+(?:md|py|rs)(?![\w.-])')


def _b2_url_credentials(text):
    """Narrow proposed credential rule; not a replacement for the secret rules."""
    spans = []
    for match, userinfo, host in _b2_urls(text, require_literal_host=False):
        if ':' in userinfo:
            user, password = userinfo.split(':', 1)
            if password and not _B2_PASSWORD_PLACEHOLDER.fullmatch(password):
                start = match.start('authority') + len(user) + 1
                spans.append((start, start + len(password)))
        elif _B2_TOKEN_USER.fullmatch(userinfo):
            start = match.start('authority')
            spans.append((start, start + len(userinfo)))
    if not spans:
        return text
    pieces, cursor = [], 0
    for start, end in spans:  # ascending and disjoint: one match yields at most one span
        pieces.extend((text[cursor:start], '<SECRET>'))
        cursor = end
    pieces.append(text[cursor:])
    return ''.join(pieces)


def _b2_jump_spans(value, raw, start, option):
    """Protect only validated ProxyJump login prefixes, never an option's prose."""
    if option == '-o':
        match = _b2_re.fullmatch(r'(?i)ProxyJump(?:=|\s+)(.+)', value)
        if not match:
            return []
        value = match[1]
    if '\\' in raw:
        return []  # Escaped spellings need an explicit source-offset mapping.
    logins = []
    for hop in value.split(','):
        target = _B2_TARGET.fullmatch(hop)
        if target:
            if target['path'] and not _b2_re.fullmatch(r':[0-9]+', target['path']):
                return []
            logins.append(target['login'])
        elif not _B2_HOST.fullmatch(hop):
            return []
    spans, cursor = [], 0
    for login in logins:
        offset = raw.find(login, cursor)
        if offset < 0:
            return []
        spans.append((start + offset, start + offset + len(login)))
        cursor = offset + len(login)
    return spans


def _b2_command_spans(text):
    spans = []
    for command in _B2_COMMAND.finditer(text):
        kind = {'plink': 'ssh', 'pscp': 'scp', 'mosh': 'ssh'}.get(command['command'], command['command'])
        pending, options_done = None, False
        for token in _B2_TOKEN.finditer(command['args']):
            raw = token.group()
            try:
                values = _b2_shlex.split(raw)
            except ValueError:
                break
            if len(values) != 1:
                break
            value = values[0]
            start = command.start('args') + token.start()
            if pending:
                if pending in ('-J', '-o') and kind in ('ssh', 'scp', 'sftp'):
                    spans.extend(_b2_jump_spans(value, raw, start, pending))
                pending = None
                continue
            if not options_done and value == '--':
                options_done = True
                continue
            if not options_done and value in _B2_VALUE_OPTIONS[kind]:
                pending = value
                continue
            if not options_done and value.startswith('-'):
                if value in _B2_FLAG_OPTIONS[kind]:
                    continue
                if kind in ('ssh', 'scp', 'sftp') and value[:2] in ('-J', '-o'):
                    spans.extend(_b2_jump_spans(value[2:], raw, start, value[:2]))
                    continue
                if any(value.startswith(o) and len(value) > len(o) for o in _B2_VALUE_OPTIONS[kind] if o.startswith('-') and not o.startswith('--')):
                    continue
                if any(value.startswith(o + '=') for o in _B2_VALUE_OPTIONS[kind] if o.startswith('--')):
                    continue
                break  # Unknown options must not exempt arbitrary following text.
            target = _B2_TARGET.fullmatch(value)
            # Remote copy targets require a colon; only their login prefix is
            # protected, never a path or a later quoted remote command.
            if target and (kind not in ('scp', 'rsync') or target['path']):
                if '\\' not in raw:
                    quoted = int(raw[:1] in ('"', "'"))
                    start = command.start('args') + token.start() + quoted
                    spans.append((start, start + len(target['login'])))
            if kind not in ('scp', 'rsync'):
                break
    return spans


def _b2_argv_spans(text):
    """Map a quoted argv list onto one command line and reuse the command parser."""
    spans = []
    for match in _B2_ARGV.finditer(text):
        elements = list(_b2_re.finditer(r"""\"[^"'\\\n]*\"|'[^"'\\\n]*'""", match.group()))
        line, offsets = match['command'], []
        for element in elements[1:]:
            offsets.append((len(line) + 1, match.start() + element.start(), len(element.group())))
            line += " '" + element.group()[1:-1] + "'"
        for a, b in _b2_command_spans(line):
            for pseudo, source, size in offsets:
                if pseudo <= a and b <= pseudo + size:
                    spans.append((a - pseudo + source, b - pseudo + source))
    return spans


def _b2_login_spans(text):
    spans = [(m.start('authority'), m.end('authority')) for m, _, _ in _b2_urls(text)]
    spans.extend(_b2_command_spans(text))
    spans.extend(_b2_argv_spans(text))
    spans.extend(m.span() for m in _B2_GIT_REMOTE.finditer(text))
    spans.extend(m.span() for m in _B2_FILE_NAME.finditer(text))
    for prompt in _B2_PROMPT.finditer(text):
        group = 'plogin' if prompt['plogin'] else 'blogin'
        spans.append(prompt.span(group))
    # Quoted command examples (including code strings and inline markup) are
    # parsed as commands, not as a blanket exemption for everything in quotes.
    for match in _b2_re.finditer(r'''(?P<q>["'`])(?P<body>[^\n]*?)(?P=q)''', text):
        spans.extend((match.start('body') + a, match.start('body') + b)
                     for a, b in _b2_command_spans(match['body']))
    merged = []
    for start, end in sorted(spans):
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


class B2Quarantine(ValueError):
    """A document that cannot be cleaned safely. It carries a stable reason code.

    Subclassing ValueError keeps older ``except ValueError`` callers working.
    """
    def __init__(self, reason):
        super().__init__(reason + '; text suppressed')
        self.reason = reason


class B2DropLedger:
    """Why documents were dropped by the privacy path: reasons and sizes, never text.

    Set the environment variable B2_DROP_LEDGER to a file path to also append one
    JSON line per drop; that survives worker processes, which an in-memory list cannot.
    """
    LIMIT = 10000  # entries kept in memory; counts stay exact

    def __init__(self):
        self.reset()

    def reset(self):
        self.counts, self.entries = {}, []

    def record(self, doc, reason, *, quarantined=False):
        self.counts[reason] = self.counts.get(reason, 0) + 1
        entry = {'doc_id': doc.get('doc_id'), 'pack_id': doc.get('pack_id'), 'reason': reason,
                 'chars': len(doc['text']), 'quarantined': quarantined}
        if len(self.entries) < self.LIMIT:
            self.entries.append(entry)
        sink = _b2_os.environ.get('B2_DROP_LEDGER')
        if sink:
            with open(sink, 'a', encoding='utf-8') as stream:
                stream.write(_b2_json.dumps(entry, sort_keys=True) + '\n')


B2_DROPS = B2DropLedger()


def _b2_guarded(doc, work):
    """Run one document's privacy cleaning. A failure drops that document, with a reason.

    Nothing escapes: an exception here would abort the whole part in clean_job, and
    returning the text unchanged would bypass privacy cleaning. The dropped text is
    withheld ('') so no consumer can mistake it for cleaned output.
    """
    try:
        action, out = work()
    except B2Quarantine as exc:
        reason = exc.reason
    except Exception as exc:  # deliberate: one bad document must not stop the job
        reason = 'unexpected-' + type(exc).__name__
    else:
        if action == 'drop':
            B2_DROPS.record(doc, 'prose-rule-drop')
        return action, out
    B2_DROPS.record(doc, reason, quarantined=True)
    return 'drop', ''


_B2_NOT_NEWLINE = _b2_re.compile(r'[^\r\n]')


def _b2_marker_pair(text):
    """Two private-use characters that do not occur in text."""
    taken = set() if text.isascii() else {c for c in set(text) if '\U000F0000' <= c <= '\U000FFFFD'}
    free = []
    for point in range(0xF0000, 0xFFFFE):
        if chr(point) not in taken:
            free.append(chr(point))
            if len(free) == 2:
                return free
    raise B2Quarantine('no-unused-marker-characters')


def _b2_protect(text, replacements, transform):
    """Length/newline-preserving opaque masks; no placeholder may escape.

    Each span becomes a run of one private-use character. Neighbouring spans
    alternate between two characters, so any number of spans stays distinguishable
    and the cost is linear in the text. The transform must return every mask intact
    and in order; otherwise B2Quarantine is raised and the text is suppressed.
    """
    if not replacements:
        out = transform(text)
        if isinstance(out, tuple):
            if out[0] == 'drop':
                return 'drop', text
            out = out[1]
        return ('fix' if out != text else 'keep'), out
    markers = _b2_marker_pair(text)
    pieces, tokens, cursor = [], [], 0
    for index, (start, end, replacement) in enumerate(replacements):
        if start < cursor or not 0 <= start < end <= len(text):
            raise B2Quarantine('invalid-protection-spans')
        token = _B2_NOT_NEWLINE.sub(markers[index & 1], text[start:end])
        pieces.extend((text[cursor:start], token))
        tokens.append((token, replacement))
        cursor = end
    pieces.append(text[cursor:])
    masked = ''.join(pieces)
    expected = masked.count(markers[0]) + masked.count(markers[1])
    out = transform(masked)
    if isinstance(out, tuple):
        if out[0] == 'drop':
            return 'drop', text
        out = out[1]
    restored, position = [], 0
    for token, replacement in tokens:
        found = out.find(token, position)
        if found < 0:
            raise B2Quarantine('protection-marker-mismatch')
        restored.extend((out[position:found], replacement))
        position = found + len(token)
    restored.append(out[position:])
    if out.count(markers[0]) + out.count(markers[1]) != expected:
        raise B2Quarantine('protection-marker-mismatch')
    out = ''.join(restored)
    return ('fix' if out != text else 'keep'), out


def _b2_safe_emails(text, email_rule):
    # Every recognised login target contains an '@', so text without one has none.
    spans = _b2_login_spans(text) if '@' in text else []
    return _b2_protect(text, [(a, b, text[a:b]) for a, b in spans],
                       lambda value: email_rule(_B2_FILE_TLD_EMAIL.sub('<EMAIL>', value)))[1]


def _b2_after_last(literal):
    """Offset just past the last occurrence of literal, or 0 when it never occurs."""
    def end(text):
        found = text.rfind(literal)
        return found + len(literal) if found >= 0 else 0
    return end


def _b2_after_last_match(closer):
    pattern = _b2_re.compile(closer)
    def end(text):
        return max((m.end() for m in pattern.finditer(text)), default=0)
    return end


def _b2_paired(pattern, text, closer):
    """finditer for `opener ... closer` constructs, never scanning past the last closer.

    A lazy ".*?" starting at an opener with no closer ahead scans to the end of the
    text, once per such opener: quadratic on a page of unmatched openers. Every match
    ends at a closer, so stopping at the last one finds exactly the same matches.
    """
    limit = closer(text)
    return _b2_re.compile(pattern).finditer(text, 0, limit) if limit else iter(())


_B2_END_ENV = _b2_after_last_match(r'\\end\{[^}\n]*\}')
_B2_END_TAG = _b2_after_last_match(r'(?i)</(?:pre|code|script|style)\s*>')


def _b2_markup_spans(text, syntax):
    """Recognise bounded explicit markup; malformed/unrecognised syntax is prose."""
    spans = []
    def add(a, b, kind, body=None, language=None):
        spans.append((a, b, kind, body, language))
    unclosed = {}  # fence character -> shortest fence length already known to have no closer ahead
    for opener in _b2_re.finditer(r'(?m)^[ \t]{0,3}(?P<f>`{3,}|~{3,})(?P<lang>[^\n]*)\n', text):
        mark, size = opener['f'][0], len(opener['f'])
        if size >= unclosed.get(mark, size + 1):
            continue  # a longer fence cannot close where a shorter one could not
        closer = _b2_re.compile(r'(?m)^[ \t]{0,3}' + _b2_re.escape(mark) + '{' + str(size) + r',}[ \t]*$')
        close = closer.search(text, opener.end())
        if close:
            language = opener['lang'].strip().strip('{}').split(',')[0].split(' ')[0].lower()
            add(opener.start(), close.end(), 'code', (opener.end(), close.start()), language)
        else:
            unclosed[mark] = size
    for m in _b2_paired(r'(?s)\\begin\{(?P<env>verbatim|Verbatim|lstlisting|minted|code)\}(?:\[[^\]]*\])?(?:\{(?P<lang>[^}]+)\})?(?P<body>.*?)\\end\{(?P=env)\}', text, _B2_END_ENV):
        add(m.start(), m.end(), 'code', m.span('body'), m['lang'])
    for m in _b2_paired(r'(?is)<(?P<tag>pre|code|script|style)\b[^>]*>(?P<body>.*?)</(?P=tag)\s*>', text, _B2_END_TAG):
        add(m.start(), m.end(), 'code', m.span('body'), 'javascript' if m['tag'].lower() == 'script' else None)
    for m in _b2_re.finditer(r'(?m)^\.\.\s+(?P<kind>code(?:-block)?|math)::\s*(?P<lang>[^\n]*)\n(?:[ \t]*\n)*(?P<body>(?:[ \t]+[^\n]*(?:\n|$)|\n(?=[ \t]+))+)', text):
        add(m.start(), m.end(), 'math' if m['kind'] == 'math' else 'code', m.span('body'), m['lang'].strip())
    # Each pattern is paired with a function giving the furthest offset a match can end at.
    math = [(r'(?s)\\\(.*?\\\)', _b2_after_last('\\)')), (r'(?s)\\\[.*?\\\]', _b2_after_last('\\]')),
            (r'(?s)\\begin\{(?P<env>equation\*?|align\*?|gather\*?|displaymath|math)\}.*?\\end\{(?P=env)\}', _B2_END_ENV)]
    if syntax in ('tex', 'markdown', 'rmarkdown'):
        math += [(r'(?s)(?<!\\)\$\$(?:(?!\n[ \t]*\n).)*?(?<!\\)\$\$', _b2_after_last('$$')),
                 (r'(?<![\\\w$])\$(?![\s$])(?:\\.|[^$\\\n])*?(?<![\s\\])\$(?![\w$])', None)]
    for pattern, closer in math:
        matches = _b2_paired(pattern, text, closer) if closer else _b2_re.finditer(pattern, text)
        for m in matches: add(m.start(), m.end(), 'math')
    for m in _b2_re.finditer(r'(?<!`)(?P<f>`+)(?P<body>[^\n]*?)(?P=f)(?!`)', text):
        add(m.start(), m.end(), 'code', m.span('body'), None)
    for m in _b2_re.finditer(r'\\verb(?P<delimiter>[^\w\s])(?P<body>[^\n]*?)(?P=delimiter)', text):
        add(m.start(), m.end(), 'code', m.span('body'), None)
    if syntax == 'literate-haskell':
        for m in _b2_re.finditer(r'(?m)(?:^>[^\n]*(?:\n|$))+', text): add(m.start(), m.end(), 'code')
    if syntax in ('markdown', 'rmarkdown', 'literate-coffeescript'):
        for m in _b2_re.finditer(r'(?m)(?:^(?: {4}|\t)[^\n]*(?:\n|$))+', text): add(m.start(), m.end(), 'code')
    if syntax == 'html':
        for m in _b2_re.finditer(r'''</?[A-Za-z][A-Za-z0-9:-]*(?:[^"'<>]|"[^"]*"|'[^']*')*>''', text):
            add(m.start(), m.end(), 'tag')
    # Prefer the outer explicit construct. A contained formula/inline span must
    # not independently rewrite text already classified as code.
    chosen = []
    for span in sorted(spans, key=lambda s: (s[0], -s[1])):
        if not chosen or span[0] >= chosen[-1][1]:
            chosen.append(span)
    return chosen


def _b2_markup_clean(doc, prose_rule, email_rule, code_rule, syntax):
    text, protected = doc['text'], []
    for start, end, kind, body, language in _b2_markup_spans(text, syntax):
        segment = text[start:end]
        label = _B2_PARSERS.get((language or '').lower())
        if kind == 'code' and body and label:
            a, b = body
            inner = text[a:b]
            action, output = _b2_protect(inner,
                [(x, y, inner[x:y]) for x, y in _b2_login_spans(inner)],
                lambda value: code_rule(dict(doc, text=value, lang_label=label)))
            if action == 'drop':
                return 'drop', text
            segment = text[start:a] + output + text[b:end]
        else:
            segment = _b2_safe_emails(segment, email_rule)
        protected.append((start, end, segment))
    # Login targets in ordinary prose-adjacent command lines are protected too.
    # Markup spans are sorted and disjoint, so only the last one starting before b can overlap [a, b).
    starts = [start for start, _, _ in protected]
    for a, b in _b2_login_spans(text):
        before = _b2_bisect.bisect_left(starts, b) - 1
        if before < 0 or protected[before][1] <= a:
            protected.append((a, b, text[a:b]))
    return _b2_protect(text, sorted(protected), prose_rule)


class ExperimentalProfile:
    """Diagnostic expectation for explicitly requested profile experiments."""
    def __init__(self, experiment, cleaner):
        self.experiment, self.cleaner = experiment, cleaner
        self.rule_ids = ['B2-NFC-001', 'B2-BLANK-001', 'B2-PROPOSAL-URL-CREDENTIAL-001', 'f1_rule.py']

    def clean(self, doc, *, count=False):
        mode = self.experiment['mode']
        if mode not in ('email_login_safe', 'markup_prose'):
            raise ValueError('unknown experimental privacy mode')
        initial = doc['text']
        text = _b2_ud.normalize('NFC', initial)
        if not text.strip():
            B2_DROPS.record(doc, 'blank-text')
            return 'drop', text

        def work():
            masked = _b2_url_credentials(text)
            if mode == 'email_login_safe':
                out = _b2_safe_emails(masked, self.cleaner._f1_emails_only)
                return ('fix' if out != initial else 'keep'), out
            action, out = _b2_markup_clean(dict(doc, text=masked), self.cleaner._f1_prose,
                self.cleaner._f1_emails_only, self.cleaner._shared_f1, self.experiment['syntax'])
            return ('drop', out) if action == 'drop' else ('fix' if out != initial else 'keep', out)
        return _b2_guarded(doc, work)
