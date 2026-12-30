"""One active provider per digest, shared by selection, reviews and affiliations."""
from dataclasses import dataclass

from loguru import logger
from openai import APIStatusError, OpenAI


@dataclass
class PaperLLM:
    client: OpenAI
    kwargs: dict
    fallback: "PaperLLM | None" = None

    def complete(self, messages: list[dict]) -> str:
        try:
            response = self.client.chat.completions.create(messages=messages, **self.kwargs)
        except APIStatusError as exc:
            if exc.status_code not in (401, 402, 403) or self.fallback is None:
                raise
            logger.warning(
                "DeepSeek returned HTTP {}. Switching to SiliconFlow for this run ({}).",
                exc.status_code, self.fallback.kwargs["model"],
            )
            self.client, self.kwargs = self.fallback.client, self.fallback.kwargs
            self.fallback = None
            response = self.client.chat.completions.create(messages=messages, **self.kwargs)
        if not response.choices or response.choices[0].message is None:
            raise ValueError("Missing completion in model response")
        answer = response.choices[0].message.content
        if not answer or not answer.strip():
            raise ValueError("No text in model response")
        return answer.strip()
