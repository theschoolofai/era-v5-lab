"""Experimental privacy helpers, embedded into isolated cleaners only.

Recognised login targets are retained; explicit URL passwords are masked.
Notebook/issue forms are recognised too: IPython ``!``/``%sx`` escapes, pasted
terminal prompts, driver-qualified connection URLs and quoted argv lists.
Markup prose uses the pinned prose rule. Embedded math and unsupported code
receive email-only treatment, so their phone/address coverage remains open.
No production policy, cleaner pin or reviewer disposition is changed here.
"""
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
_B2_COMMAND_NAMES = r'(?:ssh-copy-id|autossh|ssh|scp|rsync|sftp|psql|mysql|plink|pscp|mosh)'
# Wrappers that run the next word as a command (PRD-2): Dockerfile RUN, CMake COMMAND
# (also inline after "(" or other arguments), shell keywords, env/timeout/nohup/sudo
# with their options, leading VAR=value assignments, sshpass, batch call/start and
# make's "@"/"-" recipe prefixes. A command held in a variable ($(SSH)) stays unknown.
_B2_WRAPPER = (r'(?:(?:RUN|COMMAND|then|do|exec|time|nohup|call|start)[ \t]+'
               r'|env(?:[ \t]+-\S+)*[ \t]+'
               r'|timeout(?:[ \t]+-[sk][ \t]+\S+|[ \t]+-\S+)*[ \t]+[0-9][\w.]*[ \t]+'
               r'|sudo(?:[ \t]+-[A-Za-z]+(?:[ \t]+(?!-|' + _B2_COMMAND_NAMES + r'\b)[\w.:@-]+)?)*[ \t]+'
               r'|sshpass(?:[ \t]+(?:-[ev]|-[pfdP][ \t]*(?:"[^"\n]*"|\'[^\'\n]*\'|\S+)))*[ \t]+'
               r'|[A-Za-z_]\w*=(?:"[^"\n]*"|\'[^\'\n]*\'|[^\s;&|]*)[ \t]+)')
_B2_COMMAND = _b2_re.compile(
    r'(?m)(?:^|[;&|]|\$\(|(?<![\w$-])(?=COMMAND[ \t]))[ \t]*' + _B2_WRAPPER + r'*(?:' + _B2_PROMPT_BODY.replace('?P<plogin>', '?:').replace('?P<blogin>', '?:') + r'[ \t]*)?'
    r'(?:\$[ \t]+|[@-]+[ \t]*|![ \t]*|%(?:sx|system)[ \t]+)?' + _B2_WRAPPER + r'*'
    r'(?P<command>' + _B2_COMMAND_NAMES + r')(?:\.exe)?(?![\w-])(?P<args>[^\n;&|)]*)')
# ssh_config "ProxyJump user@host[,user@host]" lines (not only the -o/-J options).
_B2_PROXYJUMP_LINE = _b2_re.compile(r'(?mi)^[ \t]*ProxyJump(?:[ \t]*=[ \t]*|[ \t]+)(?P<value>[^\s#]+)')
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
    'ssh-copy-id': {'-i', '-p', '-o', '-F'},
    'autossh': {'-M', '-p', '-i', '-l', '-o', '-F', '-J', '-L', '-R', '-D', '-S', '-W', '-b', '-c', '-m'},
}
_B2_FLAG_OPTIONS = {
    'ssh': set('-4 -6 -A -a -C -f -G -g -K -k -M -N -n -q -s -T -t -V -v -X -x -Y -y'.split()),
    'scp': set('-3 -4 -6 -B -C -O -p -q -r -R -s -T -v'.split()),
    'rsync': set('-a -r -v -z -P -av -avz --archive --recursive --verbose --compress --dry-run'.split()),
    'sftp': set('-4 -6 -a -C -f -q -r -v'.split()),
    'psql': set('-A -q -t -X -w -W'.split()), 'mysql': set('-A -B -N -q --ssl'.split()),
    'ssh-copy-id': set('-f -n -s -x'.split()),
    'autossh': set('-4 -6 -A -a -C -f -G -g -K -k -N -n -q -s -T -t -V -v -X -x -Y -y'.split()),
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


# Explicit variable/template forms are preserved; shell defaults (${X:-literal})
# are not exempt. A bare $name is a variable in shell, Julia, PHP and Perl strings:
# PRD-2's 92k-row scan found 3 lowercase $name URL passwords, all shell variables,
# and no literal password spelled like one. Such a literal is a documented limit.
_B2_PASSWORD_PLACEHOLDER = _b2_re.compile(
    r'\{[A-Za-z_][\w.]*(?:\[[^\]\s{}@:/]*\])*\}|\$\{(?:[A-Za-z_][\w.]*|[0-9]+)\}|\$[A-Za-z_]\w*|\$[0-9]|'
    r'\$\([^()\s]+\)|%[A-Za-z_]\w*%|\$env:[A-Za-z_]\w*|'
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


# HTML-entity spellings of "@" (B7): the pinned rules see no "@", so a personal address
# written as name&#64;domain survives. The decoded address is judged by the email rule
# itself (role and example exemptions still apply); only a masked one is replaced.
_B2_ENTITY_AT = _b2_re.compile(r'(?i)&#0*64;|&#x0*40;|&commat;')
_B2_ENTITY_EMAIL = _b2_re.compile(r'(?i)(?<![\w.%+-])[A-Za-z0-9][A-Za-z0-9._%+-]*(?:&#0*64;|&#x0*40;|&commat;)'
                                  r'(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}(?![\w-])')


def _b2_entity_emails(text, email_rule):
    def judge(match):
        plain = _B2_ENTITY_AT.sub('@', match.group())
        return '<EMAIL>' if email_rule(plain) != plain else match.group()
    return _B2_ENTITY_EMAIL.sub(judge, text)


def _b2_url_credentials(text):
    """Narrow proposed credential rule; not a replacement for the secret rules."""
    spans = []
    for match, userinfo, host in _b2_urls(text, require_literal_host=False):
        if _B2_PASSWORD_PLACEHOLDER.fullmatch(userinfo):
            continue  # one template expression, e.g. https://$($env:GH_TOKEN)@github.com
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


# PRD-2 proposal B2-PROPOSAL-CLI-CREDENTIAL-001: literal passwords on command lines and in
# password variables, found unmasked on real shell/build rows (mysql -p, --password=,
# sshpass -p, curl/wget -u user:pass, ENV/-e/export *PASSWORD=). Only the value is
# replaced. Variables, templates, file paths, empty values and switches stay, and so does the
# prompt text of a batch `set /p NAME=...` (recognised by `set /p`, never by the value's shape).
_B2_Q = r'''(?:"(?P<{0}d>[^"\n]*)"|'(?P<{0}s>[^'\n]*)'|(?P<{0}b>[^\s"';&|<>()\[\]`]+))'''
_B2_CLI_CREDENTIAL = _b2_re.compile(
    r'(?m)(?:(?:^|(?<=[\s;&|(`\'"!@]))(?:(?!-)[^\s;&|\'"]*[/\\])?(?:mysql|mysqldump|mysqladmin)(?:\.exe)?(?=[ \t])'
    r'[^\n;&|<>]*?[ \t]-p' + _B2_Q.format('m')
    + r'|(?<![\w-])--(?:password|passwd)=' + _B2_Q.format('o')
    + r'|\bsshpass[ \t]+-p[ \t]*' + _B2_Q.format('s')
    + r'|\b(?:curl|wget)(?:\.exe)?\b[^\n;&|]*?[ \t](?:-u|--user)[ \t]*(?P<cq>["\']?)[^\s:"\'$%{<]+:' + _B2_Q.format('c')
    + r'|(?:^|(?<=[\s;]))(?:(?P<prompt>(?:set|SET)[ \t]+/[pP][ \t]+)|(?:ENV|export|set|SET)[ \t]+)?'
    r'(?:[A-Z][A-Z0-9_]*)?(?<!ASK)PASS(?:WORD|WD)?='
    + _B2_Q.format('e') + r'|^[ \t]*ENV[ \t]+(?:[A-Z][A-Z0-9_]*)?(?<!ASK)(?:PASSWORD|PASSWD|PASS)[ \t]+' + _B2_Q.format('v') + r')')
_B2_NOT_SECRET = _b2_re.compile(r'(?i)(?:true|false|yes|no|on|off|0|1|\.{2,}|x{3,}|none|null|prompt)\Z')


def _b2_cli_credentials(text):
    spans = []
    for match in _B2_CLI_CREDENTIAL.finditer(text):
        group = next((g for g, v in match.groupdict().items() if v is not None and len(g) == 2 and g[1] in 'dsb'), None)
        if group is None or match['prompt']:
            continue
        value = match[group]
        if group == 'cb' and match['cq']:
            value = value.rstrip('"\'')
        if (not value or value[0] in '$%{<`*~/.\\' or _B2_PASSWORD_PLACEHOLDER.fullmatch(value)
                or _B2_NOT_SECRET.fullmatch(value) or value == '<SECRET>'
                or text[match.end(group):match.end(group) + 1] in ('(', '[')):  # code, not a literal
            continue
        start = match.start(group)
        spans.append((start, start + len(value)))
    if not spans:
        return text
    pieces, cursor = [], 0
    for start, end in spans:  # ascending and disjoint: at most one span per match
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
                if pending in ('-J', '-o') and kind in ('ssh', 'scp', 'sftp', 'autossh', 'ssh-copy-id'):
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
                if kind in ('ssh', 'scp', 'sftp', 'autossh', 'ssh-copy-id') and value[:2] in ('-J', '-o'):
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
    for line in _B2_PROXYJUMP_LINE.finditer(text):
        spans.extend(_b2_jump_spans(line['value'], line['value'], line.start('value'), '-J'))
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


def _b2_protect(text, replacements, transform):
    """Length/newline-preserving opaque masks; no placeholder may escape."""
    masked, restoration, cursor, point = [], [], 0, 0xF0000
    for start, end, replacement in replacements:
        if start < cursor or not 0 <= start < end <= len(text):
            raise ValueError('invalid privacy protection spans')
        while chr(point) in text:
            point += 1
        if point > 0xFFFFD:
            raise ValueError('privacy protection capacity exceeded')
        char = chr(point)
        point += 1
        token = ''.join(c if c in '\r\n' else char for c in text[start:end])
        masked.extend((text[cursor:start], token))
        restoration.append((token, replacement))
        cursor = end
    masked.append(text[cursor:])
    out = transform(''.join(masked))
    if isinstance(out, tuple):
        if out[0] == 'drop':
            return 'drop', text
        out = out[1]
    for token, replacement in restoration:
        if out.count(token) != 1:
            raise ValueError('privacy protection marker mismatch; text suppressed')
        out = out.replace(token, replacement)
    return ('fix' if out != text else 'keep'), out


def _b2_safe_emails(text, email_rule):
    return _b2_protect(text, [(a, b, text[a:b]) for a, b in _b2_login_spans(text)],
                       lambda value: email_rule(_B2_FILE_TLD_EMAIL.sub('<EMAIL>', value)))[1]


def _b2_markup_spans(text, syntax):
    """Recognise bounded explicit markup; malformed/unrecognised syntax is prose."""
    spans = []
    def add(a, b, kind, body=None, language=None):
        spans.append((a, b, kind, body, language))
    for opener in _b2_re.finditer(r'(?m)^[ \t]{0,3}(?P<f>`{3,}|~{3,})(?P<lang>[^\n]*)\n', text):
        close = _b2_re.search(r'(?m)^[ \t]{0,3}' + _b2_re.escape(opener['f'][0]) + '{' + str(len(opener['f'])) + r',}[ \t]*$', text[opener.end():])
        if close:
            language = opener['lang'].strip().strip('{}').split(',')[0].split(' ')[0].lower()
            add(opener.start(), opener.end() + close.end(), 'code', (opener.end(), opener.end() + close.start()), language)
    for m in _b2_re.finditer(r'(?s)\\begin\{(?P<env>verbatim|Verbatim|lstlisting|minted|code)\}(?:\[[^\]]*\])?(?:\{(?P<lang>[^}]+)\})?(?P<body>.*?)\\end\{(?P=env)\}', text):
        add(m.start(), m.end(), 'code', m.span('body'), m['lang'])
    for m in _b2_re.finditer(r'(?is)<(?P<tag>pre|code|script|style)\b[^>]*>(?P<body>.*?)</(?P=tag)\s*>', text):
        add(m.start(), m.end(), 'code', m.span('body'), 'javascript' if m['tag'].lower() == 'script' else None)
    for m in _b2_re.finditer(r'(?m)^\.\.\s+(?P<kind>code(?:-block)?|math)::\s*(?P<lang>[^\n]*)\n(?:[ \t]*\n)*(?P<body>(?:[ \t]+[^\n]*(?:\n|$)|\n(?=[ \t]+))+)', text):
        add(m.start(), m.end(), 'math' if m['kind'] == 'math' else 'code', m.span('body'), m['lang'].strip())
    math = [r'(?s)\\\(.*?\\\)', r'(?s)\\\[.*?\\\]',
            r'(?s)\\begin\{(?P<env>equation\*?|align\*?|gather\*?|displaymath|math)\}.*?\\end\{(?P=env)\}']
    if syntax in ('tex', 'markdown', 'rmarkdown'):
        math += [r'(?s)(?<!\\)\$\$(?:(?!\n[ \t]*\n).)*?(?<!\\)\$\$',
                 r'(?<![\\\w$])\$(?![\s$])(?:\\.|[^$\\\n])*?(?<![\s\\])\$(?![\w$])']
    for pattern in math:
        for m in _b2_re.finditer(pattern, text): add(m.start(), m.end(), 'math')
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
            action, output = _b2_protect(text[a:b],
                [(x, y, text[a:b][x:y]) for x, y in _b2_login_spans(text[a:b])],
                lambda value: code_rule(dict(doc, text=value, lang_label=label)))
            if action == 'drop':
                return 'drop', text
            segment = text[start:a] + output + text[b:end]
        else:
            segment = _b2_safe_emails(segment, email_rule)
        protected.append((start, end, segment))
    # Login targets in ordinary prose-adjacent command lines are protected too.
    for a, b in _b2_login_spans(text):
        if not any(a < end and start < b for start, end, _ in protected):
            protected.append((a, b, text[a:b]))
    return _b2_protect(text, sorted(protected), prose_rule)


class ExperimentalProfile:
    """Diagnostic expectation for explicitly requested profile experiments."""
    def __init__(self, experiment, cleaner):
        self.experiment, self.cleaner = experiment, cleaner
        self.rule_ids = ['B2-NFC-001', 'B2-BLANK-001', 'B2-PROPOSAL-URL-CREDENTIAL-001',
                         'B2-PROPOSAL-CLI-CREDENTIAL-001', 'f1_rule.py']

    def clean(self, doc, *, count=False):
        initial = doc['text']
        text = _b2_ud.normalize('NFC', initial)
        if not text.strip(): return 'drop', text
        text = _b2_entity_emails(_b2_cli_credentials(_b2_url_credentials(text)), self.cleaner._f1_emails_only)
        if self.experiment['mode'] == 'email_login_safe':
            out = _b2_safe_emails(text, self.cleaner._f1_emails_only)
            action = 'fix' if out != initial else 'keep'
        elif self.experiment['mode'] == 'markup_prose':
            action, out = _b2_markup_clean(dict(doc, text=text), self.cleaner._f1_prose,
                self.cleaner._f1_emails_only, self.cleaner._shared_f1,
                self.experiment['syntax'])
        else:
            raise ValueError('unknown experimental privacy mode')
        return ('drop', out) if action == 'drop' else ('fix' if out != initial else 'keep', out)
