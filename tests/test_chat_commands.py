"""Verify slash command routing and read-only inspection through the CLI."""

import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from harness import cli
from harness.session import AssistantMessage, ToolCall


class ChatCommandTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.session = self.root / 'session.json'

    def chat(self, lines, *options):
        with (patch('sys.stdin', StringIO(lines)), redirect_stdout(StringIO()) as out,
              redirect_stderr(StringIO()) as err):
            code = cli.main(['--chat', '--workspace', str(self.root), '--session', str(self.session), *options])
        self.assertEqual(code, 0, err.getvalue())
        return out.getvalue(), err.getvalue()

    def test_inspection_skips_agent_and_invalid_exit_keeps_chat_open(self):
        log = self.root / 'events.jsonl'
        with (patch('harness.cli.reply_to_user', side_effect=AssertionError('agent called')),
              patch('harness.cli.save_session', side_effect=AssertionError('session written'))):
            out, err = self.chat('/exit extra\n/help tools\n/status\n/context\n/tools\n/skills\n/diff\n'
                                 '/history\n/checkpoint\n/unknown\n/quit\nignored\n', '--run-log', str(log))
        self.assertIn('用法：/exit', err)
        self.assertIn('未知命令：/unknown', err)
        self.assertNotIn('[本轮]', err)
        self.assertIn('/tools：', out)
        self.assertIn('turns: 0', out)
        self.assertIn('尚未组装过模型上下文', out)
        self.assertIn('"status": "empty"', out)
        self.assertFalse(self.session.exists())
        self.assertEqual([json.loads(line)['event'] for line in log.read_text().splitlines()], ['runtime_config'])

    def test_context_and_checkpoint_follow_model_and_slash_escape(self):
        log = self.root / 'events.jsonl'
        out, err = self.chat('/status\n请计算 2 + 3\n/context\n/history\n/checkpoint\n'
                             '//help\n/status\n/exit\n', '--run-log', str(log), '--context-window', '16384')
        messages = json.loads(self.session.read_text())['messages']
        self.assertEqual([m['content'] for m in messages if m['role'] == 'user'], ['请计算 2 + 3', '/help'])
        self.assertIn('context_window: 16384 tokens', out)
        self.assertIn('round: 2', out)
        self.assertIn('budget_dropped_turns: 0', out)
        self.assertIn('tool_results_clipped: 0', out)
        self.assertIn('"tool": "add"', out)
        self.assertIn('turns: 2', out)
        self.assertEqual(err.count('[本轮]'), 2)
        events = [json.loads(line)['event'] for line in log.read_text().splitlines()]
        self.assertEqual(events.count('model_start'), 3)
        self.assertEqual(events.count('tool_start'), 1)

    def test_tools_and_skills_show_effective_permissions_and_activation(self):
        policy = self.root / 'policy.json'
        policy.write_text('{"deny":["add"],"require_approval":["text_stats"]}')
        skill = self.root / 'skills' / 'files'
        skill.mkdir(parents=True)
        (skill / 'SKILL.md').write_text('---\nname: files\ndescription: workspace files\n---\nsecret instructions\n')
        out, _ = self.chat('/tools\n/skills\nworkspace files\n/skills\n/exit\n', '--permissions-config', str(policy),
                           '--auto-skills', '--skill-matching', 'lexical')
        self.assertIn('add [策略禁止]', out)
        self.assertIn('text_stats [需要审批]', out)
        self.assertIn('- files: workspace files', out)
        self.assertIn('* files [自动]: workspace files', out)
        self.assertNotIn('secret instructions', out)

    def test_diff_uses_successful_receipt_after_rejection_and_reopen(self):
        approved = ToolCall('write-first', 'create_file', {'path': 'approved.txt', 'content': 'line\n'})
        rejected = ToolCall('write-second', 'create_file', {'path': 'rejected.txt', 'content': 'other\n'})
        replies = [AssistantMessage(tool_calls=(approved,)), AssistantMessage('ok'),
                   AssistantMessage(tool_calls=(rejected,)), AssistantMessage('denied')]
        with (patch('harness.cli.respond', side_effect=replies),
              patch('harness.cli.approve_tool', side_effect=[True, False]) as approve):
            out, _ = self.chat('create\ncreate again\n/diff\n/exit\n', '--file-tools')
        self.assertEqual(approve.call_count, 2)
        self.assertIn('added_lines: 1', out)
        self.assertIn('approved.txt', out)
        self.assertNotIn('rejected.txt', out)
        before = self.session.read_bytes()
        (self.root / 'approved.txt').unlink()
        out, _ = self.chat('/diff\n/exit\n')
        self.assertIn('approved.txt', out)
        self.assertEqual(self.session.read_bytes(), before)
        self.assertFalse((self.root / 'rejected.txt').exists())
