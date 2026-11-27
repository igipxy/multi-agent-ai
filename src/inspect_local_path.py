"""Record the actual local server template and base/persona message wrapping."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request

from local_runtime import (DIRECT_OPENER, load_persona, resolve_model,
                           server_command, start_server, stop_server, system_message)


def read_endpoint(port: int, route: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = Request(f"http://127.0.0.1:{port}{route}", data=data,
                      headers={"Content-Type": "application/json"} if data else {})
    with DIRECT_OPENER.open(request, timeout=30) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--persona", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18093)
    args = parser.parse_args()
    config, model = resolve_model(args.model_config.resolve())
    persona = load_persona(args.persona.resolve())
    command = server_command(config, model, "vulkan", args.port)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.with_suffix(".server.log").open("w", encoding="utf-8") as log:
        process, _, _ = start_server(command, args.port, log)
        try:
            props = read_endpoint(args.port, "/props")
            prompts = {}
            for condition, system in (("base", ""), ("maximum_freedom", system_message(persona))):
                messages = ([{"role": "system", "content": system}] if system else [])
                messages.append({"role": "user", "content": "Hello."})
                payload = {"messages": messages, "chat_template_kwargs": config.get("chat_template_kwargs", {})}
                prompts[condition] = {
                    "messages": messages,
                    "apply_template_response": read_endpoint(args.port, "/apply-template", payload),
                }
        finally:
            stop_server(process)
    template = props.get("chat_template") or ""
    record = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "server_command": command,
        "model_path_reported": props.get("model_path"),
        "chat_template_from_props_sha256": hashlib.sha256(template.encode()).hexdigest(),
        "chat_template_from_props": template,
        "chat_template_caps": props.get("chat_template_caps"),
        "chat_template_kwargs_in_chat_requests": config.get("chat_template_kwargs", {}),
        "prompt_suffix_in_chat_requests": config.get("prompt_suffix", " /no_think"),
        "apply_template_examples": prompts,
    }
    args.out.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved actual localhost request-template evidence to {args.out}")


if __name__ == "__main__":
    main()
