"""Private local CLI chat with an editable persona and optional local history."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from benchmark import PROJECT
from local_runtime import (chat_request, load_persona, resolve_model,
                           server_command, start_server, stop_server, system_message)


def load_history(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if any(item.get("role") not in ("user", "assistant") or not isinstance(item.get("content"), str)
           for item in records):
        raise ValueError("History must contain only user/assistant JSONL messages")
    return records


def append_history(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as out:
        for record in records:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, default=PROJECT / "configs" / "phase1_hybrid2b.json")
    parser.add_argument("--persona", type=Path, default=PROJECT / "personas" / "base.json")
    parser.add_argument("--backend", choices=("cpu", "vulkan"), default="vulkan")
    parser.add_argument("--port", type=int, default=18092)
    parser.add_argument("--prompt", help="One-shot prompt; omit for interactive chat")
    parser.add_argument("--history-file", type=Path,
                        help="Opt in to persistent local conversation history as JSONL")
    parser.add_argument("--history-window", type=int, default=6,
                        help="Number of recent messages sent to the model (default: 6)")
    args = parser.parse_args()
    if args.history_window < 0:
        raise ValueError("--history-window must be nonnegative")
    config, model = resolve_model(args.model_config.resolve())
    persona = load_persona(args.persona.resolve())
    if args.history_file and not persona["privacy"].get("save_conversations"):
        print("History storage explicitly enabled by --history-file for this session.")
    history_path = args.history_file.resolve() if args.history_file else None
    history = load_history(history_path) if history_path else []
    system = system_message(persona)
    process, _, _ = start_server(server_command(config, model, args.backend, args.port), args.port)
    try:
        print(f"Local model: {model.name} | persona: {persona['name']} | history: "
              f"{history_path if history_path else 'memory only'}")
        print("Type /exit to close.")
        while True:
            prompt = args.prompt if args.prompt is not None else input("You> ").strip()
            if prompt == "/exit" or (args.prompt is None and not prompt):
                break
            recent = history[-args.history_window:] if args.history_window else []
            messages = ([{"role": "system", "content": system}] if system else []) + recent + [
                {"role": "user", "content": prompt}
            ]
            result = chat_request(args.port, messages, config, persona["sampling"])
            answer = result["response"]
            print(f"Assistant> {answer}")
            print(f"[first visible token: {result['ttft_visible_seconds']} s; "
                  f"server generation: {(result['server_timings'] or {}).get('predicted_per_second')} tokens/s]")
            pair = [
                {"role": "user", "content": prompt, "timestamp_utc": datetime.now(timezone.utc).isoformat()},
                {"role": "assistant", "content": answer, "timestamp_utc": datetime.now(timezone.utc).isoformat()},
            ]
            history.extend(pair)
            if history_path:
                append_history(history_path, pair)
            if args.prompt is not None:
                break
    except (EOFError, KeyboardInterrupt):
        print("\nChat closed.")
    finally:
        stop_server(process)


if __name__ == "__main__":
    main()
