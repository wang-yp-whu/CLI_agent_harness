"""Exercise memory migration, selection, and model destination boundaries."""

import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from harness.cli import main
from harness.memory import GLOBAL_MEMORY_DIR, MemoryStore
from harness.model_adapter import OpenAICompatibleModel
from harness.session import AssistantMessage, Session, UserMessage
from harness.session_persistence import save_session


class MemoryTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.home = root / 'home'
        self.home.mkdir()
        self.root = self.home / 'project'
        self.root.mkdir()
        self.workspace = ('--workspace', str(self.root))
        self.project = MemoryStore.project(self.root)
        self.enterContext(patch('pathlib.Path.home', return_value=self.home))

    def cli(self, *args):
        with redirect_stdout(StringIO()) as stdout, redirect_stderr(StringIO()) as stderr:
            code = main([*args, '--no-turn-stats'])
        return code, stdout.getvalue(), stderr.getvalue()

    def recorded_context(self, *args):
        with patch('harness.cli.respond', return_value=AssistantMessage('ok')) as model:
            code, _, stderr = self.cli(*self.workspace, *args)
        self.assertEqual(code, 0, stderr)
        return model.call_args.args[0], stderr

    def test_legacy_read_and_write_migration_preserve_source(self):
        self.project.path.parent.mkdir()
        self.project.path.write_text(json.dumps({'version': 1, 'entries': [
            {'key': 'Report', 'value': 'as text', 'source': 'legacy source'},
        ]}))
        code, out, err = self.cli(*self.workspace, '--memory-list')
        self.assertEqual(code, 0, err)
        entry, = json.loads(out)
        self.assertEqual((entry['source'], entry['created_at'], entry['updated_at'], entry['scope']),
                         ('legacy source', None, None, 'project'))
        code, _, err = self.cli(*self.workspace, '--memory-set', 'REPORT', '--memory-value', 'as Markdown',
                                '--memory-source', 'new preference', '--memory-confidence', '0.85',
                                '--memory-ttl-days', '7', '--memory-visibility', 'local-only')
        self.assertEqual(code, 0, err)
        updated, = self.project.entries()
        self.assertEqual((updated.value, updated.source, updated.confidence), ('as Markdown', 'new preference', 0.85))
        self.assertIsNotNone(updated.updated_at)
        self.assertGreater(updated.expires_at, updated.updated_at)
        self.assertTrue(updated.confirmed and updated.local_only)
        self.assertEqual(json.loads(self.project.path.read_text())['version'], 2)
        self.project.update('Report', value='as plain text', source='user', ttl_days=0)
        persisted, = self.project.entries()
        self.assertIsNone(persisted.expires_at)
        self.assertTrue(persisted.local_only)

    def test_global_opt_in_project_override_expiration_and_deletion(self):
        code, _, stderr = self.cli('--memory-scope', 'global', '--memory-set', 'report format',
                                   '--memory-value', 'global-value', '--memory-source', 'global source')
        self.assertEqual(code, 0, stderr)
        self.project.update('Report format', value='project-value', source='project source')
        self.project.update('report draft', value='unconfirmed-value', source='draft', confirmed=False)
        self.project.update('report retired', value='expired-value', source='old source')
        document = json.loads(self.project.path.read_text())
        document['entries'][-1]['expires_at'] = '2000-01-01T00:00:00+00:00'
        self.project.path.write_text(json.dumps(document))
        active, stderr = self.recorded_context('--use-memory', '--use-global-memory', 'report format')
        self.assertEqual([ref.excerpt for ref in active.retrieved_references], ['Report format：project-value'])
        self.assertIn('覆盖', stderr)
        self.assertEqual(self.cli(*self.workspace, '--memory-delete', 'REPORT FORMAT')[0], 0)
        without_global, _ = self.recorded_context('--use-memory', 'report format')
        self.assertEqual(without_global.retrieved_references, ())
        fallback, _ = self.recorded_context('--use-memory', '--use-global-memory', 'report format')
        reference, = fallback.retrieved_references
        self.assertEqual((reference.source, reference.excerpt), ('global: global source', 'report format：global-value'))
        self.assertEqual(len(self.project.entries()), 2)

    def test_cloud_payload_excludes_sensitive_entry_and_its_superseded_global_value(self):
        self.project.update('report format', value='private-value', source='private-source', local_only=True)
        self.project.update('report timezone', value='public-value', source='user')
        MemoryStore.global_store().update('REPORT FORMAT', value='superseded-value', source='user')
        reply = b'{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}'
        with patch.object(OpenAICompatibleModel, '_send', return_value=BytesIO(reply)) as send:
            with patch.dict('os.environ', {'DEEPSEEK_API_KEY': 'offline-only'}):
                code, _, err = self.cli(*self.workspace, '--provider', 'deepseek', '--use-memory', '--use-global-memory',
                                        'report format timezone')
        self.assertEqual(code, 0, err)
        payload = send.call_args.args[0].data
        self.assertIn(b'public-value', payload)
        for secret in ('private-value', 'private-source', 'superseded-value'):
            self.assertNotIn(secret.encode(), payload)
        self.assertIn('已过滤 1 条', err)
        self.assertIn('覆盖', err)

    def test_sensitive_checkpoint_and_derived_session_remain_local(self):
        self.project.update('report format', value='marker', source='user', local_only=True)
        session_dir = self.root / '.harness/sessions'
        source = session_dir / 'original.json'
        with patch('harness.cli.respond', return_value=AssistantMessage('marker')):
            code, _, err = self.cli(*self.workspace, '--session', 'original.json', '--use-memory', 'report format')
        self.assertEqual(code, 0, err)
        self.assertIs(json.loads(source.read_text())['local_only'], True)
        with patch.object(OpenAICompatibleModel, '_send') as send:
            code, _, err = self.cli(*self.workspace, '--session', 'original.json', '--provider', 'deepseek', 'continue')
            send.assert_not_called()
        self.assertEqual(code, 2, err)
        self.assertIn('请选择本地模型', err)
        with patch('harness.cli.respond', return_value=AssistantMessage('ok')):
            code, _, err = self.cli(*self.workspace, '--session', 'derived.json', '--retrieve-sessions', 'report format')
        self.assertEqual(code, 0, err)
        self.assertIs(json.loads((session_dir / 'derived.json').read_text())['local_only'], True)
        ordinary = Session()
        ordinary.append(UserMessage('report format ordinary'))
        ordinary.append(AssistantMessage('ok'))
        save_session(ordinary, session_dir / 'ordinary.json')
        code, out, err = self.cli(*self.workspace, '--provider', 'deepseek', '--retrieve-sessions', '--show-context',
                                  '--compare-context', 'report format')
        self.assertEqual(code, 0, err)
        self.assertIn('ordinary.json', out)
        self.assertNotIn('original.json', out)
        self.assertNotIn('derived.json', out)

    def test_global_store_hidden_from_workspace_file_tools(self):
        MemoryStore.global_store().update('key', value='private-marker', source='user', local_only=True)
        code, out, err = self.cli('--workspace', str(self.home), '--file-tools', '--call-tool', 'read_file',
                                  '--tool-args', json.dumps({'path': f'{GLOBAL_MEMORY_DIR}/memory.json'}))
        self.assertEqual(code, 2, err)
        self.assertNotIn('private-marker', out + err)
