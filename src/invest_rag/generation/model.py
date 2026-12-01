"""证据选摘ChatModel及本地回退，沿用已有提供方和引文校验。"""

import json
import os
import re
from typing import Any, cast

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import Field, SecretStr

from invest_rag.guardrails.faithfulness import validate_selections


class EvidenceChatModel(BaseChatModel):
    model_name: str
    api_key: SecretStr = Field(exclude=True, repr=False)
    base_url: str

    @property
    def _llm_type(self):
        return "invest-rag-evidence"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        from openai import OpenAI
        from openai.types.chat import ChatCompletionMessageParam

        options: dict[str, Any] = {}
        if os.getenv("RAG_LLM_TRUST_ENV", "true").lower() == "false":
            import httpx

            options["http_client"] = httpx.Client(trust_env=False)
        client = OpenAI(
            api_key=self.api_key.get_secret_value(), base_url=self.base_url,
            timeout=kwargs.get("timeout", 25), max_retries=0, **options
        )
        roles = {"system": "system", "human": "user", "ai": "assistant"}
        try:
            response = client.chat.completions.create(
                model=self.model_name,
                temperature=0,
                max_tokens=kwargs.get("max_tokens", 1800),
                messages=[cast(ChatCompletionMessageParam, {"role": roles[message.type], "content": message.content})
                          for message in messages],
                **{k: kwargs[k] for k in ["extra_body", "response_format"] if k in kwargs},
            )
            content = response.choices[0].message.content or ""
            usage = getattr(response, "usage", None)
            metadata = None if usage is None else {"input_tokens": usage.prompt_tokens,
                        "output_tokens": usage.completion_tokens, "total_tokens": usage.total_tokens}
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content,
                response_metadata={"usage": metadata, "model": getattr(response, "model", self.model_name)}))])
        finally:
            close = getattr(client, "close", None)
            if callable(close):
                close()
            if "http_client" in options:
                options["http_client"].close()


def select_evidence(messages, hits, local, key, model, base_url):
    chat = EvidenceChatModel(model_name=model, api_key=SecretStr(key), base_url=base_url)

    def parse(message):
        raw = message.content.strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
        selected = validate_selections(json.loads(raw), hits)
        return selected, "llm_extractive", ""

    def fallback(values):
        kind = type(values["error"]).__name__
        return local, "extractive", f"LLM 暂不可用或引用校验未通过（{kind}），已回退本地证据摘录。"

    chain = RunnableLambda(lambda values: values["messages"]) | chat | RunnableLambda(parse)
    return chain.with_fallbacks([RunnableLambda(fallback)], exception_key="error").invoke(
        {"messages": messages}
    )
