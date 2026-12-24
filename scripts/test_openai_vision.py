"""Test one screenshot-to-action call using an original, synthetic game frame."""

import argparse
import base64
from io import BytesIO
import json
import os
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw


ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
DEFAULT_MODEL = "gpt-6.1-terra"
ACTIONS = ["ArrowLeft", "ArrowRight"]


def setting(name):
    value = os.environ.get(name)
    if value:
        return value
    if ENV_FILE.is_file():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            key, separator, value = line.strip().removeprefix("export ").partition("=")
            if separator and key.strip() == name:
                return value.partition(" #")[0].strip().strip("'\"")
    return None


def game_frame():
    image = Image.new("RGB", (384, 128), "#202838")
    draw = ImageDraw.Draw(image)
    draw.line((24, 104, 360, 104), fill="#748295", width=3)
    draw.rectangle((86, 58, 130, 102), fill="#3a9dff")
    draw.ellipse((264, 58, 308, 102), fill="#ffd843")
    with BytesIO() as buffer:
        image.save(buffer, format="JPEG", quality=95)
        return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def request_body(model):
    return {
        "model": model,
        "store": False,
        "reasoning": {"effort": "none"},
        "max_output_tokens": 64,
        "input": [{
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": (
                        "The blue square is the player. Move it horizontally toward "
                        "the yellow circle. Choose one arrow key based on the image."
                    ),
                },
                {"type": "input_image", "image_url": game_frame(), "detail": "auto"},
            ],
        }],
        "text": {"format": {
            "type": "json_schema",
            "name": "game_action",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"key": {"type": "string", "enum": ACTIONS}},
                "required": ["key"],
                "additionalProperties": False,
            },
        }},
    }


def parse_action(response):
    if response.get("status") != "completed":
        raise ValueError("The API did not complete the response.")
    outputs = [
        part["text"]
        for item in response.get("output", [])
        if item["type"] == "message"
        for part in item["content"]
        if part["type"] == "output_text"
    ]
    if len(outputs) != 1:
        raise ValueError("The API did not return a single action.")
    action = json.loads(outputs[0])
    if not isinstance(action, dict) or action.keys() != {"key"} or action["key"] not in ACTIONS:
        raise ValueError("The API returned an invalid action.")
    return action["key"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Responses API model ID")
    parser.add_argument("--dry-run", action="store_true", help="Build the request without an API call")
    args = parser.parse_args()
    model = args.model or setting("OPENAI_MODEL") or DEFAULT_MODEL
    payload = json.dumps(request_body(model)).encode("utf-8")
    if args.dry_run:
        print(f"Prepared one synthetic JPEG request for {model} ({len(payload)} bytes).")
        return

    key = setting("OPENAI_API_KEY")
    if not key:
        parser.exit(1, "Set OPENAI_API_KEY in the project's .env file or your shell.\n")
    request = Request(
        "https://api.openai.com/v1/responses",
        data=payload,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    started = perf_counter()
    try:
        with urlopen(request, timeout=30) as stream:
            response = json.load(stream)
        action = parse_action(response)
    except HTTPError as exc:
        parser.exit(1, f"OpenAI API returned HTTP {exc.code}.\n")
    except (URLError, TimeoutError) as exc:
        parser.exit(1, f"Unable to reach the OpenAI API ({type(exc).__name__}).\n")
    except (ValueError, KeyError, TypeError):
        parser.exit(1, "OpenAI API returned an incomplete or invalid action.\n")
    elapsed = perf_counter() - started
    usage = response.get("usage") or {}
    print(f"{model} returned {action} in {elapsed:.2f} s "
          f"({usage.get('input_tokens', '?')} input tokens, "
          f"{usage.get('output_tokens', '?')} output tokens).")
    if action != "ArrowRight":
        parser.exit(1, "Vision test failed. The target is on the right.\n")
    print("Vision test passed.")


if __name__ == "__main__":
    main()
