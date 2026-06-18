import logging
import json
from dataclasses import dataclass
from typing import Any

from app.core.config import Settings

logger = logging.getLogger(__name__)


@dataclass
class TranslationUsage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


@dataclass
class TranslationBatchResult:
    translations: list[str]
    suggestions: list[list[str]] | None = None
    usage: TranslationUsage | None = None


class OpenAITranslationClient:
    _DESTINATION_LANGUAGE_LABELS = {
        "english": "English",
        "spanish": "Spanish",
        "filipino": "Filipino",
    }

    @classmethod
    def _system_prompt(cls, destination_language: str) -> str:
        target_language = cls._DESTINATION_LANGUAGE_LABELS.get(destination_language, "English")
        return (
            "You are a translation engine for manga OCR text.\n"
            f"Task: translate each input item into concise natural {target_language}.\n"
            "Rules:\n"
            "- Return ONLY valid JSON.\n"
            "- Keep one output per input, preserving order and count exactly.\n"
            "- Do not add explanations, options, notes, or metadata.\n"
            f"- For punctuation/symbol-only items (e.g. '?', '...'), return natural manga-style {target_language} equivalent.\n"
            "- Keep names consistent and avoid over-localization.\n"
        )

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._responses_support_cache: dict[str, bool] = {}

    def translate(
        self,
        texts: list[str],
        model: str,
        temperature: float,
        api_key: str | None = None,
        base_url: str | None = None,
        organization: str | None = None,
        project: str | None = None,
        source_language: str = "auto",
        destination_language: str = "english",
        suggestion_count: int = 0,
    ) -> TranslationBatchResult:
        if not texts:
            return TranslationBatchResult(translations=[])

        client = self._build_client(
            api_key=api_key or self.settings.openai_api_key,
            base_url=base_url if base_url is not None else self.settings.openai_base_url,
            organization=organization if organization is not None else self.settings.openai_organization,
            project=project if project is not None else self.settings.openai_project,
        )
        if client is None:
            raise RuntimeError("OpenAI client is unavailable. Provide a valid API key and provider configuration.")

        try:
            return self._translate_batch(
                client=client,
                texts=texts,
                model=model,
                temperature=temperature,
                source_language=source_language,
                destination_language=destination_language,
                suggestion_count=suggestion_count,
            )
        except Exception as exc:  # pragma: no cover - network/runtime variability
            raise RuntimeError(f"OpenAI batch translation failed: {exc}") from exc

    def _build_client(
        self,
        api_key: str | None,
        base_url: str | None,
        organization: str | None,
        project: str | None,
    ) -> Any | None:
        if not api_key:
            return None
        try:
            from openai import OpenAI  # type: ignore

            return OpenAI(
                api_key=api_key,
                base_url=base_url,
                organization=organization,
                project=project,
            )
        except Exception as exc:  # pragma: no cover - runtime optional dependency
            logger.warning("OpenAI client unavailable, fallback translation enabled: %s", exc)
            return None

    def _translate_batch(
        self,
        client: Any,
        texts: list[str],
        model: str,
        temperature: float,
        source_language: str,
        destination_language: str,
        suggestion_count: int,
    ) -> TranslationBatchResult:
        language_hint = {
            "auto": "AUTO (detect language per item)",
            "japanese": "Japanese",
            "chinese": "Chinese",
            "korean": "Korean",
        }.get(source_language, "AUTO (detect language per item)")
        destination_hint = self._DESTINATION_LANGUAGE_LABELS.get(destination_language, "English")
        system_prompt = self._system_prompt(destination_language)

        user_payload = {
            "task": "translate_manga_text",
            "source_language_mode": language_hint,
            "destination_language": destination_hint,
            "return_format": {
                "translations": [
                    {
                        "index": 0,
                        "translated_text": "string",
                        "suggestions": ["string"],
                    }
                ]
            },
            "items": [{"index": idx, "source_text": text} for idx, text in enumerate(texts)],
            "multi_suggest": suggestion_count,
        }
        if suggestion_count > 0:
            output_contract = (
                '{"translations":[{"index":0,"translated_text":"...","suggestions":["...","..."]}]}'
            )
            suggestion_rule = (
                f"- For each item, include `suggestions` with exactly {suggestion_count} strings.\n"
                "- Set `translated_text` equal to the best suggestion.\n"
            )
        else:
            output_contract = '{"translations":[{"index":0,"translated_text":"..."}]}'
            suggestion_rule = "- Do not include `suggestions`.\n"
        user_prompt = (
            "Translate all items and return JSON with this exact top-level shape:\n"
            f"{output_contract}\n"
            "Requirements:\n"
            "- Include every index exactly once.\n"
            "- Keep output count equal to input count.\n"
            "- No extra keys.\n\n"
            f"{suggestion_rule}\n"
            f"Language mode: {language_hint}\n"
            f"Destination language: {destination_hint}\n\n"
            f"Input:\n{json.dumps(user_payload, ensure_ascii=False)}"
        )

        logger.info(
            "Starting OpenAI batch translation: model=%s items=%d suggestion_count=%d source_language=%s destination_language=%s",
            model,
            len(texts),
            suggestion_count,
            source_language,
            destination_language,
        )

        # Prefer Responses API first for OpenAI native support. Cache unsupported providers.
        provider_key = self._provider_key(client)
        try_responses = self._responses_support_cache.get(provider_key, True)
        if try_responses:
            try:
                response = client.responses.create(
                    model=model,
                    temperature=temperature,
                    input=f"{system_prompt}\n\n{user_prompt}",
                )
                output_text = (response.output_text or "").strip()
                parsed, reason = self._parse_translations_with_reason(
                    output_text,
                    expected_count=len(texts),
                    suggestion_count=suggestion_count,
                )
                if parsed is not None:
                    translations, suggestions = parsed
                    self._responses_support_cache[provider_key] = True
                    return TranslationBatchResult(
                        translations=translations,
                        suggestions=suggestions,
                        usage=self._extract_usage(response),
                    )
                self._log_translation_contract_failure(
                    reason=reason or "unknown parse failure",
                    raw_text=output_text,
                    expected_count=len(texts),
                    suggestion_count=suggestion_count,
                    api_path="responses",
                )
                logger.warning("Responses API output failed contract validation; falling back to chat completions.")
            except Exception as exc:
                if self._is_responses_unsupported(exc):
                    self._responses_support_cache[provider_key] = False
                    logger.debug("Responses API not supported for provider '%s'; using chat fallback.", provider_key)
                else:
                    logger.debug("Responses API unavailable for batch JSON mode: %s", exc)

        # Fallback to Chat Completions for OpenAI-compatible providers.
        completion = client.chat.completions.create(
            model=model,
            temperature=temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        output_text = self._extract_chat_text(completion)
        translations, suggestions = self._require_valid_translations(
            raw_text=output_text,
            expected_count=len(texts),
            suggestion_count=suggestion_count,
            api_path="chat.completions",
        )
        return TranslationBatchResult(
            translations=translations,
            suggestions=suggestions,
            usage=self._extract_usage(completion),
        )

    @staticmethod
    def _provider_key(client: Any) -> str:
        base_url = getattr(client, "base_url", None)
        if base_url is None:
            return "default"
        return str(base_url).rstrip("/")

    @staticmethod
    def _is_responses_unsupported(exc: Exception) -> bool:
        status_code = getattr(exc, "status_code", None)
        response = getattr(exc, "response", None)
        if status_code is None and response is not None:
            status_code = getattr(response, "status_code", None)
        if status_code in {404, 405, 501}:
            return True
        text = str(exc).lower()
        return "/responses" in text and ("404" in text or "not found" in text or "unsupported" in text)

    @staticmethod
    def _extract_chat_text(completion: Any) -> str:
        choice = completion.choices[0]
        message = getattr(choice, "message", None)
        content = getattr(message, "content", None)
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            text_chunks: list[str] = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text_chunks.append(str(item.get("text", "")))
                else:
                    text_value = getattr(item, "text", None)
                    if text_value:
                        text_chunks.append(str(text_value))
            return "".join(text_chunks).strip()
        return ""

    @staticmethod
    def _strip_code_fences(text: str) -> str:
        value = text.strip()
        if value.startswith("```"):
            lines = value.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            return "\n".join(lines).strip()
        return value

    @staticmethod
    def _truncate_for_log(text: str, max_len: int = 2000) -> str:
        value = text.replace("\r\n", "\n").strip()
        if len(value) <= max_len:
            return value
        return f"{value[:max_len]}... [truncated {len(value) - max_len} chars]"

    def _log_translation_contract_failure(
        self,
        *,
        reason: str,
        raw_text: str,
        expected_count: int,
        suggestion_count: int,
        api_path: str,
    ) -> None:
        logger.warning(
            "Translation JSON contract failed via %s: %s | expected_count=%d suggestion_count=%d raw_output=%s",
            api_path,
            reason,
            expected_count,
            suggestion_count,
            self._truncate_for_log(raw_text),
        )

    def _parse_translations_with_reason(
        self,
        raw_text: str,
        expected_count: int,
        suggestion_count: int,
    ) -> tuple[tuple[list[str], list[list[str]] | None] | None, str | None]:
        cleaned = self._strip_code_fences(raw_text)
        if not cleaned:
            return None, "model returned empty output"

        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            return None, f"invalid JSON ({exc.msg})"

        translations_raw = parsed.get("translations")
        if not isinstance(translations_raw, list):
            return None, "missing or invalid top-level `translations` array"

        ordered: list[str | None] = [None] * expected_count
        ordered_suggestions: list[list[str] | None] = [None] * expected_count
        for item in translations_raw:
            if isinstance(item, str):
                if suggestion_count > 0:
                    return None, "string translation entries are not allowed when multi_suggest is enabled"
                idx = len([value for value in ordered if value is not None])
                if idx < expected_count:
                    ordered[idx] = item.strip()
                continue
            if not isinstance(item, dict):
                return None, f"translation entry must be object or string, got {type(item).__name__}"
            index = item.get("index")
            translated_text = item.get("translated_text")
            if not isinstance(index, int) or not (0 <= index < expected_count):
                return None, f"invalid translation index {index!r} (expected 0..{expected_count - 1})"
            if not isinstance(translated_text, str):
                return None, f"item index {index} missing string `translated_text`"
            ordered[index] = translated_text.strip()
            if suggestion_count > 0:
                suggestions = item.get("suggestions")
                if not isinstance(suggestions, list) or len(suggestions) != suggestion_count:
                    return None, (
                        f"item index {index} must include exactly {suggestion_count} `suggestions` entries"
                    )
                cleaned_suggestions = [value.strip() for value in suggestions if isinstance(value, str)]
                if len(cleaned_suggestions) != suggestion_count:
                    return None, f"item index {index} has non-string suggestion values"
                ordered_suggestions[index] = cleaned_suggestions

        missing_indices = [idx for idx, value in enumerate(ordered) if value is None]
        if missing_indices:
            return None, f"missing translations for indices {missing_indices}"

        if suggestion_count <= 0:
            return ([value or "" for value in ordered], None), None

        missing_suggestion_indices = [idx for idx, value in enumerate(ordered_suggestions) if value is None]
        if missing_suggestion_indices:
            return None, f"missing suggestions for indices {missing_suggestion_indices}"

        return ([value or "" for value in ordered], [value or [] for value in ordered_suggestions]), None

    def _parse_translations(
        self,
        raw_text: str,
        expected_count: int,
        suggestion_count: int,
    ) -> tuple[list[str], list[list[str]] | None] | None:
        parsed, _ = self._parse_translations_with_reason(raw_text, expected_count, suggestion_count)
        return parsed

    def _require_valid_translations(
        self,
        *,
        raw_text: str,
        expected_count: int,
        suggestion_count: int,
        api_path: str,
    ) -> tuple[list[str], list[list[str]] | None]:
        parsed, reason = self._parse_translations_with_reason(raw_text, expected_count, suggestion_count)
        if parsed is None:
            self._log_translation_contract_failure(
                reason=reason or "unknown parse failure",
                raw_text=raw_text,
                expected_count=expected_count,
                suggestion_count=suggestion_count,
                api_path=api_path,
            )
            raise RuntimeError(f"Model did not return valid translation JSON contract: {reason}")
        return parsed

    @staticmethod
    def _extract_usage(response: Any) -> TranslationUsage | None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return None

        def _read(*keys: str) -> int | None:
            for key in keys:
                value = getattr(usage, key, None)
                if value is None and isinstance(usage, dict):
                    value = usage.get(key)
                if isinstance(value, int):
                    return value
            return None

        prompt_tokens = _read("prompt_tokens", "input_tokens")
        completion_tokens = _read("completion_tokens", "output_tokens")
        total_tokens = _read("total_tokens")
        if prompt_tokens is None and completion_tokens is not None:
            prompt_tokens = _read("input_tokens")
        if completion_tokens is None and prompt_tokens is not None:
            completion_tokens = _read("output_tokens")
        if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
            total_tokens = prompt_tokens + completion_tokens

        if prompt_tokens is None and completion_tokens is None and total_tokens is None:
            return None
        return TranslationUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )
