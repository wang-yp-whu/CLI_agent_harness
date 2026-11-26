from __future__ import annotations

import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from harness.cli import main
from harness.embeddings import EmbeddingError, OllamaEmbeddingProvider, _parse_embeddings
from harness.session import AssistantMessage
from harness.skill_matching import (
    QWEN3_EMBEDDING_THRESHOLD, QWEN3_QUERY_PREFIX,
    HybridSkillSelector,
    LexicalSkillSelector,
    SemanticSkillSelector,
)
from harness.skills import Skill, SkillCatalog


class MappingEmbeddingProvider:
    def __init__(self, vectors: dict[str, tuple[float, ...]], default=(0.0, 1.0)) -> None:
        self.vectors = vectors
        self.default = default
        self.calls: list[tuple[str, ...]] = []

    def embed(self, texts):
        batch = tuple(texts)
        self.calls.append(batch)
        return tuple(self.vectors.get(text, self.default) for text in batch)


class SkillMatchingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.file = Skill(
            "files", "Manage local project documents and filesystem content",
            "File workflow instructions", Path("files/SKILL.md"),
        )
        self.math = Skill(
            "math", "Solve equations and perform numeric calculations",
            "Math workflow instructions", Path("math/SKILL.md"),
        )
        self.web = Skill(
            "web", "Search public websites and summarize sourced results",
            "Web workflow instructions", Path("web/SKILL.md"),
        )
        self.catalog = SkillCatalog((self.file, self.math, self.web))

    def test_semantic_ranking_selects_synonym_by_cosine_similarity(self) -> None:
        query = "帮我修改一下这个项目文件"
        provider = MappingEmbeddingProvider({
            query: (1.0, 0.0),
            self.file.description: (0.99, 0.01),
            self.math.description: (0.0, 1.0),
            self.web.description: (-1.0, 0.0),
        })
        selector = SemanticSkillSelector(provider, threshold=0.6)

        selected = selector.select(self.catalog, query)

        self.assertEqual(tuple(skill.name for skill in selected), ("files",))
        ranked = selector.rank(self.catalog, query)
        self.assertEqual(tuple(match.skill.name for match in ranked), ("files", "math", "web"))
        self.assertGreater(ranked[0].score, ranked[1].score)

    def test_threshold_and_maximum_skill_count_are_applied(self) -> None:
        query = "task"
        provider = MappingEmbeddingProvider({
            query: (1.0, 0.0),
            self.file.description: (1.0, 0.0),
            self.math.description: (0.8, 0.6),
            self.web.description: (0.0, 1.0),
        })

        selected = SemanticSkillSelector(provider, threshold=0.75, max_skills=1).select(
            self.catalog, query,
        )

        self.assertEqual(tuple(skill.name for skill in selected), ("files",))

    def test_description_vectors_are_cached_between_turns(self) -> None:
        first_prompt, second_prompt = "first prompt", "second prompt"
        provider = MappingEmbeddingProvider({
            first_prompt: (1.0, 0.0), second_prompt: (0.0, 1.0),
            self.file.description: (1.0, 0.0),
            self.math.description: (0.0, 1.0),
            self.web.description: (0.0, -1.0),
        })
        selector = SemanticSkillSelector(provider, threshold=0.5)

        selector.select(self.catalog, first_prompt)
        selector.select(self.catalog, second_prompt)

        self.assertEqual(provider.calls[0], tuple(skill.description for skill in self.catalog.skills))
        self.assertEqual(provider.calls[1], (first_prompt,))
        self.assertEqual(provider.calls[2], (second_prompt,))
        self.assertEqual(len(provider.calls), 3)

    def test_changed_description_is_reembedded_without_refreshing_others(self) -> None:
        prompt = "query"
        changed = Skill(self.file.name, "Updated description", "new instructions", self.file.path)
        updated_catalog = SkillCatalog((changed, self.math, self.web))
        provider = MappingEmbeddingProvider({
            prompt: (1.0, 0.0), self.file.description: (1.0, 0.0),
            changed.description: (-1.0, 0.0), self.math.description: (0.0, 1.0),
            self.web.description: (0.0, -1.0),
        })
        selector = SemanticSkillSelector(provider)
        self.assertEqual(selector.select(self.catalog, prompt), (self.file,))
        self.assertEqual(selector.select(updated_catalog, prompt), ())
        self.assertEqual(provider.calls[2:], [(changed.description,), (prompt,)])

    def test_semantic_debug_reports_threshold_and_limit_rejections(self) -> None:
        prompt = "query"
        events = []
        provider = MappingEmbeddingProvider({
            prompt: (1.0, 0.0), self.file.description: (1.0, 0.0),
            self.math.description: (0.8, 0.6), self.web.description: (0.0, 1.0),
        })
        selector = SemanticSkillSelector(provider, threshold=0.7, max_skills=1, on_report=events.append)
        self.assertEqual(selector.select(self.catalog, prompt), (self.file,))
        self.assertEqual([row.reason for row in events[0].candidates], ["selected", "limit", "below_threshold"])

    def test_incompatible_dimensions_and_zero_vectors_fail_closed(self) -> None:
        prompt = "query"
        provider = MappingEmbeddingProvider({
            prompt: (1.0, 0.0, 0.0),
            self.file.description: (1.0, 0.0),
            self.math.description: (0.0, 1.0),
            self.web.description: (-1.0, 0.0),
        })
        with self.assertRaisesRegex(EmbeddingError, "维度不一致"):
            SemanticSkillSelector(provider).select(self.catalog, prompt)

        zero_provider = MappingEmbeddingProvider({
            prompt: (0.0, 0.0),
            self.file.description: (1.0, 0.0),
            self.math.description: (0.0, 1.0),
            self.web.description: (-1.0, 0.0),
        })
        with self.assertRaisesRegex(EmbeddingError, "零向量"):
            SemanticSkillSelector(zero_provider).select(self.catalog, prompt)

    def test_hybrid_mode_visibly_reports_and_uses_lexical_fallback(self) -> None:
        lexical_skill = Skill(
            "file-tools", "读取、编辑和搜索工作区文件", "文件技能指令", Path("file-tools/SKILL.md"),
        )
        catalog = SkillCatalog((lexical_skill, self.math))

        class BrokenProvider:
            def embed(self, texts):
                raise EmbeddingError("Ollama unavailable")

        messages: list[str] = []
        traces = []
        selector = HybridSkillSelector(
            SemanticSkillSelector(BrokenProvider()), LexicalSkillSelector(on_report=traces.append), messages.append,
        )
        selected = selector.select(catalog, "请读取工作区里的配置文件")

        self.assertEqual(tuple(skill.name for skill in selected), ("file-tools",))
        self.assertEqual([str(message) for message in messages], ["Ollama unavailable"])
        self.assertEqual(traces[0].method, "lexical")
        self.assertEqual([row.reason for row in traces[0].candidates], ["selected", "insufficient_overlap"])

    def test_ollama_url_is_restricted_to_loopback(self) -> None:
        OllamaEmbeddingProvider(base_url="http://localhost:11435")
        OllamaEmbeddingProvider(base_url="http://[::1]:11435")
        for url in (
            "https://localhost:11435", "http://example.com:11435", "http://192.168.1.4:11435",
            "http://localhost:0", "http://user@localhost:11435", "http://localhost:11435/v1",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                OllamaEmbeddingProvider(base_url=url)

    def test_embedding_response_rejects_invalid_vector_payload(self) -> None:
        valid = _parse_embeddings({"embeddings": [[1, 0], [0.5, 0.5]]}, expected=2)
        self.assertEqual(valid, ((1.0, 0.0), (0.5, 0.5)))
        with self.assertRaises(EmbeddingError):
            _parse_embeddings({"embeddings": [[1], [1, 2]]}, expected=2)
        with self.assertRaises(EmbeddingError):
            _parse_embeddings({"embeddings": [[True]]}, expected=1)
        with self.assertRaises(EmbeddingError):
            _parse_embeddings({"embeddings": [[float("inf")]]}, expected=1)
        with self.assertRaises(EmbeddingError):
            _parse_embeddings({"embeddings": [[10 ** 1000]]}, expected=1)

    def test_cli_injects_semantically_selected_skill_with_mock_embeddings(self) -> None:
        prompt = "帮我处理一个项目文件"
        with TemporaryDirectory() as directory:
            skill_dir = Path(directory) / "files"
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(
                "---\nname: files\ndescription: Manage local project documents and filesystem content\n---\n"
                "Injected file instructions",
                encoding="utf-8",
            )
            provider = MappingEmbeddingProvider({
                QWEN3_QUERY_PREFIX + prompt: (1.0, 0.0),
                "Manage local project documents and filesystem content": (1.0, 0.0),
            })
            contexts = []

            def model(context):
                contexts.append(context)
                return AssistantMessage("Done.")

            with (patch("harness.cli.OllamaEmbeddingProvider", return_value=provider),
                  patch("harness.cli.respond", side_effect=model),
                  redirect_stdout(StringIO()), redirect_stderr(StringIO()) as stderr):
                code = main([
                    "--skills-dir", directory, "--auto-skills", "--skill-matching", "semantic",
                    "--no-turn-stats", "--skill-debug", prompt,
                ])

        self.assertEqual(code, 0)
        self.assertEqual(len(contexts), 1)
        self.assertIn('<skill name="files">', contexts[0].system_prompt)
        self.assertIn("Injected file instructions", contexts[0].system_prompt)
        trace = next(line.removeprefix("[Skill debug] ") for line in stderr.getvalue().splitlines()
                     if line.startswith("[Skill debug] "))
        self.assertEqual(json.loads(trace), {
            "method": "semantic", "threshold": QWEN3_EMBEDDING_THRESHOLD,
            "candidates": [{"name": "files", "score": 1.0, "reason": "selected"}],
        })
        self.assertNotIn(prompt, trace)
        self.assertNotIn("Injected file instructions", trace)

    def test_semantic_service_failure_is_clear_and_does_not_silently_fallback(self) -> None:
        with TemporaryDirectory() as directory:
            skill_dir = Path(directory) / "files"
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(
                "---\nname: files\ndescription: local files\n---\ninstructions",
                encoding="utf-8",
            )
            stdout, stderr = StringIO(), StringIO()
            with (patch("harness.cli.OllamaEmbeddingProvider", side_effect=lambda **kwargs: _RaisingProvider()),
                  patch("harness.cli.respond", return_value=AssistantMessage("Not reached")),
                  redirect_stdout(stdout), redirect_stderr(stderr)):
                code = main([
                    "--skills-dir", directory, "--auto-skills", "--no-turn-stats", "read a file",
                ])

        self.assertEqual(code, 1)
        self.assertIn("不会自动下载模型", stderr.getvalue())
        self.assertIn("--skill-matching lexical", stderr.getvalue())
        self.assertNotIn("<skill name=", stdout.getvalue())


class _RaisingProvider:
    def embed(self, texts):
        raise EmbeddingError("Ollama unavailable")


if __name__ == "__main__":
    unittest.main()
