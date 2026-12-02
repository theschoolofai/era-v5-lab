"""Synthetic desired-behaviour controls; these are not independent source gold."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cleaning_trial import load_cleaner
import candidate_privacy as privacy
import integration_proposal as integration

MAIL = '@'.join(('jane.doe', 'gmail.com'))
LOGIN = '@'.join(('ubuntu', 'host.internal.io'))
JUMP = '@'.join(('alice', 'jump.internal.io'))
PADDING = ('The note explains a calculation and gives a reproducible result. ' * 8) + '\n\n'
CONTACT = 'Personal email: ' + MAIL + '\nHome phone: 212-555-0199\nHome: 123 Cedar Street\n'


@pytest.fixture(scope='module')
def cleaner():
    return load_cleaner(integration.CLEAN)


def safe(text, cleaner):
    return privacy._b2_safe_emails(privacy._b2_url_credentials(text), cleaner._f1_emails_only)


@pytest.mark.parametrize('text', [
    'ssh ' + LOGIN + " 'uptime'", 'ssh -p 2222 -i key.pem ' + LOGIN,
    'ssh -p2222 ' + LOGIN, 'ssh -o StrictHostKeyChecking=no ' + LOGIN,
    '@ssh ' + LOGIN, 'ssh.exe ' + LOGIN, '$ ssh ' + LOGIN, 'sudo ssh ' + LOGIN,
    'scp ' + LOGIN + ':/srv/app.tar .', 'scp -P 2222 file ' + LOGIN + ':/srv/app.tar',
    'rsync -avz file ' + LOGIN + ':/srv/', 'sftp ' + LOGIN,
    'psql ' + LOGIN, 'mysql ' + LOGIN,
    'value = "ssh ' + LOGIN + '"', '`ssh ' + LOGIN + '`',
    '<ssh://' + LOGIN + '>', 'ssh://' + LOGIN + ':2222/path',
    # Notebook and issue forms.
    '!ssh ' + LOGIN + ' uptime', '!scp ' + LOGIN + ':/srv/x.csv .', '%sx ssh ' + LOGIN,
    '@'.join(('root', 'web01.internal.io')) + ':~# ssh ' + LOGIN,
    '[' + '@'.join(('deploy', 'web01.internal.io')) + ' app]$ psql ' + LOGIN,
    '(venv) ' + LOGIN + ':~/repo$ ls',
    'subprocess.run(["ssh", "' + LOGIN + '", "uptime"])',
    "subprocess.run(['scp', 'a b', '" + LOGIN + ":/srv/'])",
    'subprocess.run(["ssh", "-o", "ProxyJump=' + JUMP + '", "' + LOGIN + '"])',
    'git clone ' + '@'.join(('git', 'github.com')) + ':org/repo.git',
])
def test_connection_targets_survive(text, cleaner):
    assert safe(text, cleaner) == text
    assert safe(safe(text, cleaner), cleaner) == text


@pytest.mark.parametrize('text', [
    'Personal email: ' + MAIL, 'mailto:' + MAIL, 'A note mentioning ssh then ' + MAIL,
    'ssh server "echo Personal email: ' + MAIL + '"',
    'ssh --unknown-option ' + MAIL, 'A quoted contact "' + MAIL + '"',
    'https://server.internal.io/contact?email=' + MAIL,
    'scp local-file-' + MAIL + ' ./destination',
    '!echo ' + MAIL, 'x = ["echo", "' + MAIL + '"]', 'Personal email: ' + MAIL + ':~# ls',
    'subprocess.run(["ssh", "' + LOGIN + '", "echo ' + MAIL + '"])',
    'Contact ' + MAIL + ': she maintains the repo',
])
def test_login_guard_does_not_exempt_contact_emails(text, cleaner):
    output = safe(text, cleaner)
    assert MAIL not in output and '<EMAIL>' in output


def test_login_and_contact_on_same_line_keep_separate_roles(cleaner):
    text = 'ssh ' + LOGIN + ' "echo Personal email: ' + MAIL + '"'
    output = safe(text, cleaner)
    assert LOGIN in output and MAIL not in output and '<EMAIL>' in output


@pytest.mark.parametrize('command', ['ssh', 'scp', 'sftp'])
@pytest.mark.parametrize('option', [
    '-J {hops}', '-J{hops}', '-J "{hops}"',
    '-o ProxyJump={hops}', '-oProxyJump={hops}',
    '-o "ProxyJump={hops}"', '-o "ProxyJump {hops}"',
    '-o \'proxyjump={hops}\'',
])
def test_jump_hosts_survive_with_ports_quotes_and_multiple_hops(command, option, cleaner):
    hops = JUMP + ':2222,gateway.internal.io,' + '@'.join(('bob', '[2001:db8::1]')) + ':22'
    destination = LOGIN + (':/srv/app.tar .' if command == 'scp' else '')
    text = command + ' ' + option.format(hops=hops) + ' ' + destination
    assert safe(text, cleaner) == text
    assert safe(safe(text, cleaner), cleaner) == text


@pytest.mark.parametrize('command', ['scp', 'rsync'])
@pytest.mark.parametrize('sources', ['one two', '"one file" two three', '-- -one two'])
def test_copy_target_after_multiple_sources_preserves_only_login(command, sources, cleaner):
    text = command + ' ' + sources + ' ' + LOGIN + ':/tmp/' + MAIL
    out = safe(text, cleaner)
    assert out == text.replace(MAIL, '<EMAIL>')
    assert safe(out, cleaner) == out


@pytest.mark.parametrize('text', [
    'ssh -J ' + JUMP + ' ' + LOGIN + ' "echo Personal email: ' + MAIL + '"',
    'ssh -oProxyJump=' + JUMP + ' ' + LOGIN + ' "echo ' + MAIL + '"',
    'scp -J ' + JUMP + ' one two ' + LOGIN + ':/tmp/' + MAIL,
])
def test_jump_hosts_do_not_exempt_remote_commands_or_copy_paths(text, cleaner):
    out = safe(text, cleaner)
    assert out == text.replace(MAIL, '<EMAIL>')
    assert safe(out, cleaner) == out


@pytest.mark.parametrize('option', [
    '-o UserKnownHostsFile=' + MAIL,
    '-o "ProxyCommand=echo ' + MAIL + '"',
    '-o "ProxyJump=' + JUMP + ',Personal email: ' + MAIL + '"',
    '-J "' + JUMP + ',Personal email: ' + MAIL + '"',
    '-J ' + MAIL + ':/contact',
    '--unknown-option ' + MAIL,
])
def test_unrelated_or_invalid_jump_options_do_not_exempt_contacts(option, cleaner):
    out = safe('ssh ' + option + ' ' + LOGIN, cleaner)
    assert MAIL not in out and '<EMAIL>' in out


@pytest.mark.parametrize('scheme', ['https', 'git+https', 'ssh', 'postgresql', 'mysql',
                                    'mysql+pymysql', 'postgresql+psycopg2', 'mongodb+srv'])
def test_url_passwords_are_masked_without_corrupting_structure(scheme, cleaner):
    text = scheme + '://user:' + '@'.join(('synthetic-password', 'host.internal.io')) + ':2222/path?q=value'
    expected = scheme + '://user:<SECRET>@host.internal.io:2222/path?q=value'
    assert safe(text, cleaner) == expected
    assert safe(expected, cleaner) == expected


@pytest.mark.parametrize('password', ['{DB_PASS}', '${PW}', '$PW', '%(pw)s', '%s', '<password>', '***',
                                      '$(DB_PASS)', '%DB_PASS%', '$env:DB_PASS', '{{password}}', '$(pw)'])
def test_url_password_template_placeholders_are_code_not_secrets(password, cleaner):
    text = 'create_engine(f"postgresql://{user}:' + password + '@localhost:5432/db")'
    assert safe(text, cleaner) == text


@pytest.mark.parametrize('host', ['$HOST', '${HOST}', '{{host}}', '%HOST%', '$env:HOST'])
@pytest.mark.parametrize('password', ['synthetic-password', '$ecret123', '${DB_PASS:-fallback123}', '{literal:password}'])
def test_credentials_are_masked_with_template_hosts_and_literal_defaults(host, password, cleaner):
    text = 'postgres://app:' + password + '@' + host + '/db'
    expected = 'postgres://app:<SECRET>@' + host + '/db'
    assert safe(text, cleaner) == expected
    assert safe(expected, cleaner) == expected


@pytest.mark.parametrize('prefix', ['RUN ', 'COMMAND ', 'then ', 'do ', 'exec ', 'env ', 'time ', '$('])
def test_build_and_shell_command_wrappers_preserve_targets(prefix, cleaner):
    text = prefix + 'ssh ' + LOGIN + (')' if prefix == '$(' else '')
    assert safe(text, cleaner) == text


@pytest.mark.parametrize('command', ['mosh', 'plink', 'pscp'])
def test_additional_remote_commands_preserve_only_their_target(command, cleaner):
    text = command + ' ' + LOGIN + (':/srv/x .' if command == 'pscp' else ' "echo ' + MAIL + '"')
    assert safe(text, cleaner) == text.replace(MAIL, '<EMAIL>')


@pytest.mark.parametrize('suffix', ['md', 'py', 'rs', 'ac.rs'])
def test_real_domain_emails_are_not_exempt_as_file_names(suffix, cleaner):
    address = '@'.join(('personal.contact', 'private-domain.' + suffix))
    assert safe('Contact: ' + address, cleaner) == 'Contact: <EMAIL>'
    longer_domain = '@'.join(('personal.contact', 'private-domain.' + suffix + '.com'))
    assert safe('Contact: ' + longer_domain, cleaner) == 'Contact: <EMAIL>'
    profile = privacy.ExperimentalProfile({'mode': 'markup_prose', 'syntax': 'markdown'}, cleaner)
    _, output = profile.clean({'pack_id': 'b2-prose-control', 'text': PADDING + 'Contact: ' + address})
    assert address not in output and '<EMAIL>' in output


@pytest.mark.parametrize('syntax', ['html', 'markdown', 'restructuredtext', 'tex', 'rmarkdown'])
@pytest.mark.parametrize('body', ['$5\nHome phone: 212-555-0199\n$10',
                                 '$HOME\nHome phone: 212-555-0199\n$PATH'])
def test_currency_and_shell_variables_do_not_hide_private_prose(syntax, body, cleaner):
    profile = privacy.ExperimentalProfile({'mode': 'markup_prose', 'syntax': syntax}, cleaner)
    _, output = profile.clean({'pack_id': 'b2-prose-control', 'text': PADDING + body + '\n' + PADDING})
    assert '212-555-0199' not in output and '<PHONE>' in output


@pytest.mark.parametrize('user', ['ghp_' + 'A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8',
                                  '0bab4064545e4a95b35d4e73f20f7632'])
def test_token_in_url_user_part_is_masked_not_preserved_as_login(user, cleaner):
    text = '!git remote add origin https://' + user + '@github.com/org/repo'
    expected = '!git remote add origin https://<SECRET>@github.com/org/repo'
    assert safe(text, cleaner) == expected
    assert safe(expected, cleaner) == expected


@pytest.mark.parametrize('text', ['@'.join(('https://$GITHUB_AUTH', 'github.com/org/repo')),
                                  'ssh://' + LOGIN + ':2222/path', '@'.join(('https://ec2-user', 'host.internal.io/'))])
def test_short_or_placeholder_url_users_stay(text, cleaner):
    assert safe(text, cleaner) == text


def test_retina_file_names_survive_prose_path(cleaner):
    text = PADDING + 'Use Default.png, Default@2x.png and icon@3x.jpeg for the launch image.\n' + CONTACT
    profile = privacy.ExperimentalProfile({'mode': 'markup_prose', 'syntax': 'markdown'}, cleaner)
    _, out = profile.clean({'pack_id': 'b2-web-code-control', 'text': text})
    assert 'Default@2x.png' in out and 'icon@3x.jpeg' in out and MAIL not in out


def markup(syntax):
    expression = '555-010-0199'
    return {
        'markdown': '```python\nx = ' + expression + '\n```\n\n$' + expression + '$',
        'html': '<pre><code>x = ' + expression + '</code></pre>\n<p data-value="' + expression + '">A result</p>',
        'restructuredtext': '.. code-block:: python\n\n    x = ' + expression + '\n\n.. math::\n\n    ' + expression + '\n',
        'rmarkdown': '```{r}\nx <- ' + expression + '\n```\n\n$$' + expression + '$$',
        'tex': '\\begin{verbatim}\nx = ' + expression + '\n\\end{verbatim}\n\\begin{equation} ' + expression + ' \\end{equation}',
        'literate-agda': '\\begin{code}\nx = ' + expression + '\n\\end{code}',
        'literate-coffeescript': '    x = ' + expression + '\n',
        'literate-haskell': '> x = ' + expression + '\n',
    }[syntax]


@pytest.mark.parametrize('syntax', integration.MARKUP_SYNTAXES)
def test_eight_markup_formats_mask_prose_but_preserve_code_math_and_layout(syntax, cleaner):
    body = markup(syntax)
    text = PADDING + CONTACT + '\n' + PADDING + body + '\n\n' + PADDING
    profile = privacy.ExperimentalProfile({'mode': 'markup_prose', 'syntax': syntax}, cleaner)
    action, out = profile.clean({'pack_id': 'b2-markup-control', 'text': text})
    assert action == 'fix'
    assert MAIL not in out and '212-555-0199' not in out and '123 Cedar Street' not in out
    assert all(tag in out for tag in ('<EMAIL>', '<PHONE>', '<ADDRESS>'))
    assert body in out
    assert not any(0xF0000 <= ord(c) <= 0xFFFFD for c in out)
    assert profile.clean({'pack_id': 'b2-markup-control', 'text': out}) == ('keep', out)


def test_python_fence_privacy_checks_strings_without_masking_expressions(cleaner):
    body = 'x = 555-010-0199\nemail = "' + MAIL + '"\ncommand = "ssh ' + LOGIN + '"\n'
    text = PADDING + '```python\n' + body + '```\n'
    profile = privacy.ExperimentalProfile({'mode': 'markup_prose', 'syntax': 'markdown'}, cleaner)
    action, out = profile.clean({'pack_id': 'b2-markup-control', 'text': text})
    assert action == 'fix' and '<EMAIL>' in out and MAIL not in out
    assert 'x = 555-010-0199' in out and LOGIN in out
    assert out.count('```') == 2


def test_existing_private_use_characters_and_joiners_survive(cleaner):
    text = PADDING + '\U000f0000 a\u200db\u200cc ﬁ Ａ x²\n`ssh ' + LOGIN + '`\n'
    profile = privacy.ExperimentalProfile({'mode': 'markup_prose', 'syntax': 'markdown'}, cleaner)
    assert profile.clean({'pack_id': 'b2-markup-control', 'text': text}) == ('keep', text)


def test_web_code_prose_path_keeps_git_remotes_unfenced_code_and_upstream_masks(cleaner):
    remote = 'git clone ' + '@'.join(('git', 'github.com')) + ':org/repo.git\n'
    code = 'app.run(host="0.0.0.0", port=5000)\nip = "192.168.1.10"\nprint(2023-10-01)\n'
    upstream = 'Reported by <EMAIL> from <IP_ADDRESS> with key <KEY>; cc @alice-dev\n'
    text = PADDING + remote + code + upstream + PADDING + CONTACT
    profile = privacy.ExperimentalProfile({'mode': 'markup_prose', 'syntax': 'markdown'}, cleaner)
    action, out = profile.clean({'pack_id': 'b2-web-code-control', 'text': text})
    assert action == 'fix' and remote in out and code in out and upstream in out
    assert MAIL not in out and '212-555-0199' not in out
    assert profile.clean({'pack_id': 'b2-web-code-control', 'text': out}) == ('keep', out)


def test_unsupported_code_coverage_is_explicit_not_claimed_as_prose(cleaner):
    text = PADDING + '```unrecognised\nvalue = "Home phone: 212-555-0199"\nemail = "' + MAIL + '"\n```'
    profile = privacy.ExperimentalProfile({'mode': 'markup_prose', 'syntax': 'markdown'}, cleaner)
    _, out = profile.clean({'pack_id': 'b2-markup-control', 'text': text})
    assert '<EMAIL>' in out and '212-555-0199' in out  # This limit must block full privacy approval.
