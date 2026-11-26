"""Run the labeled Skill selection experiment against local Ollama."""

from collections.abc import Sequence
import json
from pathlib import Path

from harness.embeddings import EmbeddingError, OllamaEmbeddingProvider
from harness.skill_matching import (
    DEFAULT_SEMANTIC_THRESHOLD, QWEN3_EMBEDDING_THRESHOLD, QWEN3_QUERY_PREFIX,
    HybridSkillSelector, LexicalSkillSelector, SemanticSkillSelector, SkillSelector,
)
from harness.skills import Skill, SkillCatalog


def metrics(predictions):
    missed = sum(len(expected - actual) for expected, actual in predictions)
    extra = sum(len(actual - expected) for expected, actual in predictions)
    return {
        "cases": len(predictions),
        "exact": sum(expected == actual for expected, actual in predictions),
        "missed": missed,
        "expected_skills": sum(len(expected) for expected, _ in predictions),
        "extra": extra,
        "predicted_skills": sum(len(actual) for _, actual in predictions),
        "multiple": sum(len(actual) > 1 for _, actual in predictions),
        "expected_multiple": sum(len(expected) > 1 for expected, _ in predictions),
    }


def evaluate(selector: SkillSelector, catalog: SkillCatalog, cases):
    return metrics([(set(expected), {skill.name for skill in selector.select(catalog, prompt)})
                    for prompt, expected in cases])


class UnavailableEmbedding:
    def embed(self, texts: Sequence[str]):
        raise EmbeddingError("simulated service outage")


def main() -> None:
    fixture = json.loads(Path(__file__).with_name("cases.json").read_text(encoding="utf-8"))
    catalog = SkillCatalog(tuple(Skill(name, description, "", Path(name))
                                 for name, description in fixture["skills"].items()))
    lexical = LexicalSkillSelector()
    provider = OllamaEmbeddingProvider()
    baseline = SemanticSkillSelector(provider)
    calibrated = SemanticSkillSelector(provider, threshold=QWEN3_EMBEDDING_THRESHOLD, query_prefix=QWEN3_QUERY_PREFIX)
    fallbacks: list[EmbeddingError] = []
    hybrid = HybridSkillSelector(calibrated, lexical, fallbacks.append)
    offline = HybridSkillSelector(SemanticSkillSelector(UnavailableEmbedding()), lexical, fallbacks.append)

    ranked = [(set(expected), calibrated.rank(catalog, prompt)) for prompt, expected in fixture["calibration"]]
    sweep = {}
    for hundredths in range(35, 76):
        threshold = hundredths / 100
        sweep[threshold] = metrics([(expected, {match.skill.name for match in matches[:calibrated.max_skills]
                                                if match.score >= threshold}) for expected, matches in ranked])
    chosen = min(sweep, key=lambda t: (sweep[t]["missed"] + 2 * sweep[t]["extra"], -sweep[t]["exact"], t))
    print(json.dumps({"selection": {"threshold": chosen, **sweep[chosen]}}, ensure_ascii=False))
    print(json.dumps({"threshold_grid": sweep}, ensure_ascii=False))

    for split in ("calibration", "holdout"):
        cases = fixture[split]
        modes = [("lexical", lexical), (f"raw_{DEFAULT_SEMANTIC_THRESHOLD}", baseline), ("semantic", calibrated),
                 ("hybrid", hybrid), ("hybrid_outage", offline)]
        for mode, selector in modes:
            fallbacks.clear()
            stats = evaluate(selector, catalog, cases)
            print(json.dumps({"split": split, "mode": mode, **stats, "fallbacks": len(fallbacks)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
