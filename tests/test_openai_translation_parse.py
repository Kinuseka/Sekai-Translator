import pytest

from app.core.config import Settings
from app.pipeline.translation.openai_client import OpenAITranslationClient


@pytest.fixture
def client() -> OpenAITranslationClient:
    return OpenAITranslationClient(Settings())


def test_parse_translations_with_reason_accepts_valid_contract(client: OpenAITranslationClient) -> None:
    raw = '{"translations":[{"index":0,"translated_text":"Hello"}]}'
    parsed, reason = client._parse_translations_with_reason(raw, expected_count=1, suggestion_count=0)
    assert reason is None
    assert parsed == (["Hello"], None)


def test_parse_translations_with_reason_reports_missing_indices(client: OpenAITranslationClient) -> None:
    raw = '{"translations":[{"index":0,"translated_text":"Hello"}]}'
    _, reason = client._parse_translations_with_reason(raw, expected_count=2, suggestion_count=0)
    assert reason == "missing translations for indices [1]"


def test_require_valid_translations_logs_and_raises(client: OpenAITranslationClient) -> None:
    with pytest.raises(RuntimeError, match="invalid JSON"):
        client._require_valid_translations(
            raw_text="not-json",
            expected_count=1,
            suggestion_count=0,
            api_path="chat.completions",
        )
