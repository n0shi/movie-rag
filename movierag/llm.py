"""LLM client: Groq API."""
import json
import re

from groq import Groq

from movierag import config


class LLM:
    def __init__(self):
        self.model = config.GROQ_MODEL
        # max_retries: on a 429 (rate limit) the client waits as the server says and tries again
        self.client = Groq(api_key=config.GROQ_API_KEY, timeout=120, max_retries=3)

    def chat(self, messages: list[dict]) -> str:
        resp = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=0,
            reasoning_effort=config.GROQ_REASONING_EFFORT,  # gpt-oss: how long it "thinks" first
        )
        return (resp.choices[0].message.content or "").strip()

    def chat_json(self, messages: list[dict]) -> dict:
        """The prompt asks for JSON; we take the first {...} block of the answer."""
        text = self.chat(messages)
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            raise ValueError(f"No JSON in LLM output: {text[:200]}")
        return json.loads(match.group(0))
