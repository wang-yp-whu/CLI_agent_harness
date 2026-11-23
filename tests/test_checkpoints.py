"""Exercise checkpoint durability and CLI recovery across processes."""

import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from harness import cli
from harness.session import AssistantMessage
from harness.session_persistence import SessionPersistenceError, lock_session, save_session
from harness.tools import ToolRegistry


# Exit without unwinding the stack at a precisely controlled boundary.
_CRASH_AFTER_TOOL = """
import os
import sys
from pathlib import Path
from harness import cli
from harness.session import ToolResultMessage
from harness.tools import ToolRegistry

session, marker, boundary = sys.argv[1:]
execute = ToolRegistry.execute
save = cli.save_session


def record_execution(registry, call):
    result = execute(registry, call)
    Path(marker).write_text(result.content, encoding='utf-8')
    if boundary == 'before_save':
        os._exit(91)
    return result


def save_and_exit(current, path):
    save(current, path)
    if isinstance(current.messages[-1], ToolResultMessage):
        os._exit(92)


ToolRegistry.execute = record_execution
cli.save_session = save_and_exit
raise SystemExit(cli.main(['--session', session, '计算 2+3']))
"""


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.session = self.root / 'session.json'

    def cli(self, *args, input=None):
        return subprocess.run(
            [sys.executable, '-m', 'harness', '--session', str(self.session), *args],
            input=input, capture_output=True, encoding='utf-8', timeout=10,
        )

    def crash(self, boundary):
        marker = self.root / 'tool-executed'
        process = subprocess.run(
            [sys.executable, '-c', _CRASH_AFTER_TOOL, str(self.session), str(marker), boundary],
            capture_output=True, encoding='utf-8', timeout=10,
        )
        self.assertEqual(process.returncode, 91 if boundary == 'before_save' else 92, process.stderr)
        self.assertEqual(marker.read_text(encoding='utf-8'), '5')

    def messages(self):
        return json.loads(self.session.read_text(encoding='utf-8'))['messages']

    def test_crash_after_saving_tool_result_resumes_without_a_tool_call(self):
        self.crash('after_save')
        self.assertEqual([m['role'] for m in self.messages()], ['user', 'assistant', 'tool'])
        log = self.root / 'resume.jsonl'
        result = self.cli('--resume', '--run-log', str(log))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), '计算结果：5')
        self.assertEqual([m['role'] for m in self.messages()], ['user', 'assistant', 'tool', 'assistant'])
        events = [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines()]
        self.assertEqual([event['event'] for event in events], ['run_start', 'model_start', 'model_end', 'run_end'])
        self.assertIs(events[0]['resumed'], True)
        self.assertEqual(events[-1]['tool_calls'], 0)
        self.assertEqual(self.cli('--resume').returncode, 2)

    def test_crash_before_saving_tool_result_refuses_resume_and_new_turn(self):
        self.crash('before_save')
        checkpoint = self.session.read_bytes()
        self.assertEqual([m['role'] for m in self.messages()], ['user', 'assistant'])
        for args in (('--resume',), ('继续',)):
            with self.subTest(args=args):
                result = self.cli(*args)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn('执行状态未知', result.stderr)
                self.assertEqual(self.session.read_bytes(), checkpoint)

    def test_persisted_chat_stops_at_limit_and_can_resume(self):
        result = self.cli('--chat', '--max-rounds', '1', input='计算 2+3\n下一条\n')
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn('--resume', result.stderr)
        self.assertEqual(self.messages()[0]['content'], '计算 2+3')
        self.assertEqual(len(self.messages()), 3)
        self.assertIn('最近一轮尚未完成', self.cli('新回合').stderr)
        self.assertEqual(self.cli('--resume', '--max-rounds', '1').stdout.strip(), '计算结果：5')
        self.assertEqual(self.cli('新回合').stdout.strip(), '收到：新回合')

    def test_existing_user_only_session_can_resume(self):
        self.session.write_text(json.dumps({
            'version': 1, 'messages': [{'role': 'user', 'content': '你好'}],
        }), encoding='utf-8')
        result = self.cli('--resume')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), '收到：你好')
        self.assertEqual([m['role'] for m in self.messages()], ['user', 'assistant'])

    def test_writer_lock_rejects_another_cli_process_and_releases_on_close(self):
        with lock_session(self.session):
            result = self.cli('你好')
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn('正被另一个进程使用', result.stderr)
            self.assertFalse(self.session.exists())
        self.assertEqual(self.cli('你好').returncode, 0)

    def test_missing_session_fails_without_creating_a_file(self):
        result = self.cli('--resume')
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn('没有可恢复的未完成回合', result.stderr)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_unwritten_tool_request_stops_execution(self):
        def save_or_fail(session, path):
            if isinstance(session.messages[-1], AssistantMessage):
                raise SessionPersistenceError('模拟检查点写入失败')
            save_session(session, path)

        with (
            patch('harness.cli.save_session', side_effect=save_or_fail),
            patch.object(ToolRegistry, 'execute') as execute,
            redirect_stderr(StringIO()) as stderr,
        ):
            result = cli.main(['--session', str(self.session), '计算 2+3'])
        self.assertEqual(result, 1)
        self.assertIn('模拟检查点写入失败', stderr.getvalue())
        execute.assert_not_called()
        self.assertEqual([m['role'] for m in self.messages()], ['user'])
