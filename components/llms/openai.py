"""OpenAI LLM adapter (Phase 1). Implements the LLM protocol."""

import openai

from components.interfaces import LLM


class OpenAILLM(LLM):
    """OpenAI chat model adapter."""

    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0, api_key: str | None = None, base_url: str | None = None):
        self.model = model
        self.temperature = temperature
        client_kwargs = {}
        if api_key:
            client_kwargs["api_key"] = api_key
        if base_url:
            client_kwargs["base_url"] = base_url
        self.client = openai.OpenAI(**client_kwargs)

    def complete(self, prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
        )
        return resp.choices[0].message.content or ""

    def describe_image(self, image_path: str) -> str:
        """Describe an image with a vision-capable chat model (Phase 2)."""
        import base64
        import mimetypes
        from pathlib import Path

        path = Path(image_path)
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe the text and visual content of this image in plain text."},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
                ],
            }],
        )
        return resp.choices[0].message.content or ""
