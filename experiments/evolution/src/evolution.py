"""CLI for one explicit local teacher-student research cycle."""
from __future__ import annotations

import argparse
import json

from .trainer_controller import Controller


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Resume only a hash-matched interrupted training stage")
    args = parser.parse_args()
    result = Controller().run(resume=args.resume)
    print(json.dumps({"experiment_id": result.get("experiment_id"),
                      "decision": result.get("decision", {}).get("decision"),
                      "teacher_requests": result.get("teacher_requests"),
                      "accepted": result.get("accepted"), "rejected": result.get("rejected")}, indent=2))


if __name__ == "__main__":
    main()
