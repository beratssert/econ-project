"""Guards for the instructor's academic-integrity rules (presentation announcement, item 3).

- no question -> prepared answer mapping on the run-time path,
- no answer produced outside the delivered model presented as the model's output,
- no number in an answer that is not in a tool output.
"""

import ast
from pathlib import Path

from bist_harness.finetune.exam import EXAM
from bist_harness.llm.local import OllamaClient

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = sorted((ROOT / "bist_harness" / "qa").glob("*.py")) + [
    ROOT / "bist_harness" / "llm" / "local.py", ROOT / "bist_harness" / "rag" / "retriever.py",
    ROOT / "scripts" / "ask.py"]


def imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module)
        elif isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
    return out


def test_runtime_never_imports_teacher_or_reference_plans():
    for p in RUNTIME:
        assert not any(m.startswith("bist_harness.finetune") for m in imports(p)), p.name


def test_runtime_contains_no_exam_question_text_or_answers():
    for p in RUNTIME:
        text = p.read_text()
        for item in EXAM:
            assert item.question[:60] not in text, p.name
        assert "Analitik durum: WATCH" not in text and "Analitik durum: INVESTIGATE" not in text


def test_local_client_has_no_response_cache():
    llm = OllamaClient("m", http_post=lambda *a, **k: None)
    assert llm.cache is None
    assert "ResponseCache" not in (ROOT / "bist_harness" / "llm" / "local.py").read_text()


def test_fallback_is_always_labelled():
    from types import SimpleNamespace

    from bist_harness.qa.harness import template_answer

    run = SimpleNamespace(allowed_actions=["INVESTIGATE"], evidence=[], notes=[])
    text, action = template_answer(run, "test")
    assert text.startswith("[ŞABLON YANIT — model çıktısı değildir")
    assert action == "INVESTIGATE"


def test_delivered_requirements_have_no_cloud_sdk():
    req = (ROOT / "requirements.txt").read_text().lower()
    for sdk in ("google-genai", "openai", "anthropic", "google-generativeai"):
        assert sdk not in req
    assert "google-genai" in (ROOT / "requirements-experiments.txt").read_text()
