"""Exercise the restricted tool's approval and workspace boundary without Docker."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from harness.session import ToolCall
from harness.shell_tool import _collect, register_shell_tool
from harness.tools import ToolRegistry
from harness.workspace import Workspace


class ShellToolTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.root / '-input.txt'
        self.source.write_bytes(b'one\r\ntwo\n')
        self.registry = ToolRegistry()
        register_shell_tool(self.registry, Workspace.open(str(self.root)))

    @staticmethod
    def call(operation='count_lines', path='-input.txt', **extra):
        return ToolCall('call', 'run_shell', {'operation': operation, 'path': path, **extra})

    def test_only_approved_snapshot_is_executed(self):
        def approve(_call, preview):
            self.assertIn('/usr/bin/wc -l', preview)
            self.assertNotIn('one', preview)
            self.source.write_bytes(b'changed after approval')
            return True

        with patch('harness.shell_tool._run', return_value={'status': 'exited', 'exit_code': 0, 'output': '2'}) as run:
            self.assertEqual(self.registry.dispatch(self.call(), approve=lambda *_: False).status, 'approval_denied')
            run.assert_not_called()
            outcome = self.registry.dispatch(self.call(), approve=approve)
            run.assert_called_once_with('count_lines', b'one\r\ntwo\n')
        self.assertEqual(json.loads(outcome.result.content)['output'], '2')
        self.assertEqual(outcome.log_fields, {'operation': 'count_lines', 'snapshot_bytes': 9})
        self.assertEqual(outcome.result.receipt.effect, 'external_read')

    def test_rejects_commands_and_workspace_escape_before_approval(self):
        (self.root / 'linked.txt').symlink_to(self.source)
        for call in (self.call(operation='sh'), self.call(args=['--help']), self.call(path='../outside'),
                     self.call(path='linked.txt'), self.call(path='.harness/memory.json')):
            with self.subTest(arguments=call.arguments), patch('harness.shell_tool._run') as run:
                result = self.registry.dispatch(call, approve=lambda *_: self.fail('unexpected approval'))
                self.assertTrue(result.result.is_error)
                run.assert_not_called()

    def test_timeout_and_output_limit(self):
        for code, timeout, expected in (('import time; time.sleep(10)', 0.05, 'timeout'),
                                        ("print('x' * 10000, flush=True)", 2, 'output_limit')):
            with self.subTest(expected=expected), patch('harness.shell_tool.TIME_LIMIT', timeout):
                with subprocess.Popen([sys.executable, '-c', code], stdout=subprocess.PIPE) as process:
                    try:
                        output = bytearray()
                        self.assertEqual(_collect(process, output), expected)
                        self.assertLessEqual(len(output), 4097)
                    finally:
                        process.kill()
