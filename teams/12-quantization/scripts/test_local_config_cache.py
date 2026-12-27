"""Real CLI subprocess regression; expensive conversion/runtime/scoring are stand-ins."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


def cli_worker(folder):
    import quantize_eval as q
    root = Path(folder)
    work, model = root / 'work', root / 'model'
    q.find_bin = lambda *a: 'stub'
    q.llama_build = lambda *a: (1, 'stub')
    q.llama_tag = lambda *a: 'stub'
    q.machine_string = lambda: 'CPU'
    q.convert_env = lambda *a: (root, Path(sys.executable))
    calls = []
    def convert(py, src, source, output, *args):
        calls.append(str(output))
        output.write_text((source / 'config.json').read_text())
    q.convert = convert
    q.gguf_meta = lambda *a: {'n_ctx_train': 24, 'pre': q.PRE_TOKENIZER, 'n_vocab': 300}
    q.tensor_types = lambda *a: {'router': 'BF16', 'output': 'BF16'}
    q.load_eval = lambda *a: []
    consumed = []
    def evaluate(binary, path, *args):
        consumed.append(json.loads(path.read_text())['rope_theta'])
        return dict(score=0, by_kind={}, eval_time=0, tps=0, rejected=0)
    q.evaluate = evaluate
    sys.argv = ['quantize_eval.py', '--checkpoint', str(model), '--work', str(work),
                '--eval', str(root / 'items.json'), '--ctx', '24', '--formats', 'bf16',
                '--no-record', '--no-a3']
    q.main()
    (root / 'observed.json').write_text(json.dumps(dict(calls=calls, consumed=consumed)))


class LocalConfigCacheTests(unittest.TestCase):
    def test_matching_reuses_and_changed_config_converts_in_fresh_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / 'model'
            model.mkdir()
            (model / 'model.safetensors').write_bytes(b'bounded synthetic weights')
            (root / 'items.json').write_text('{"name":"synthetic","items":[]}')
            def run(theta):
                (model / 'config.json').write_text(json.dumps(dict(vocab_size=300, rope_theta=theta)))
                child = subprocess.run([sys.executable, __file__, '--worker', tmp],
                                       capture_output=True, text=True)
                self.assertEqual(child.returncode, 0, child.stdout + child.stderr)
                return json.loads((root / 'observed.json').read_text())
            first = run(20000)
            self.assertEqual(len(first['calls']), 1)
            self.assertEqual(first['consumed'], [20000])
            matching = run(20000)
            self.assertEqual(matching, dict(calls=[], consumed=[20000]))
            old = Path(first['calls'][0])
            original = old.read_bytes()
            changed = run(30000)
            self.assertEqual(len(changed['calls']), 1)
            self.assertNotEqual(changed['calls'], first['calls'])
            self.assertEqual(changed['consumed'], [30000])
            self.assertEqual(old.read_bytes(), original)
            self.assertEqual(run(30000), dict(calls=[], consumed=[30000]))
            self.assertEqual(run(20000), dict(calls=[], consumed=[20000]))
            self.assertEqual(len(old.name.split('-meta-')[1].split('-')[0]), 8)
            for name in ('tokenizer.json', 'tokenizer_config.json'):
                path = model / name
                path.write_text(json.dumps({'model': {'vocab': {'x': 0}}, 'added_tokens': []} if name == 'tokenizer.json' else {'add_bos_token': False}))
                self.assertEqual(len(run(20000)['calls']), 1)
                self.assertEqual(run(20000)['calls'], [])
                path.write_text(json.dumps({'model': {'vocab': {'y': 0}}, 'added_tokens': []} if name == 'tokenizer.json' else {'add_bos_token': True}))
                self.assertEqual(len(run(20000)['calls']), 1)
                path.unlink()
                self.assertEqual(run(20000)['calls'], [])



if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--worker':
        cli_worker(sys.argv[2])
    else:
        unittest.main()
