#!/usr/bin/env python3
"""Annotate a single image with the STRAP annotation prompt — minimal example.

Sends one Chat Completions request to a running server (see ../server/): the
annotation system prompt from ../prompts/prompt.txt, the image as a base64
data URI, and the JSON Schema from ../prompts/schema.json enforced server-side
via response_format. Prints the schema-conforming annotation JSON.

This is a single-request version of exactly what the batch drivers (../run.py,
../run_dataset.py) do per image.

Prerequisites:
    pip install openai

Usage:
    python annotate_single.py --image nash.png
    python annotate_single.py --image photo.jpg --server http://gpu-host:8000/v1
"""

import argparse
import base64
import json
import mimetypes
import os
from pathlib import Path

from openai import OpenAI

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def image_to_data_uri(path: Path) -> str:
    """Encode a local image file as a base64 data URI the API accepts inline."""
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode()
    return f"data:{mime};base64,{encoded}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://localhost:8000/v1",
                        help="Base URL of the Qwen server")
    parser.add_argument("--image", type=Path, required=True,
                        help="Path to the image to annotate")
    args = parser.parse_args()

    system_prompt = (_PROMPTS_DIR / "prompt.txt").read_text()
    schema = json.loads((_PROMPTS_DIR / "schema.json").read_text())

    # The key the server was started with (VLLM_API_KEY), or any non-empty string
    # when it has none.
    client = OpenAI(base_url=args.server, api_key=os.environ.get("VLLM_API_KEY") or "EMPTY")

    resp = client.chat.completions.create(
        model="qwen",
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image_url",
                     "image_url": {"url": image_to_data_uri(args.image), "detail": "high"}},
                ],
            },
        ],
        response_format={"type": "json_schema",
                         "json_schema": {"name": "output", "schema": schema}},
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        temperature=0.0,
    )
    annotation = json.loads(resp.choices[0].message.content)
    print(json.dumps(annotation, indent=2))


if __name__ == "__main__":
    main()
