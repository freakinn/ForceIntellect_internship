"""Command-line interface for the support ticket assistant."""

import argparse
import json
import sys
from pathlib import Path

from .assistant import Assistant, view_prediction
from .evaluation import evaluate
from .retrieval import KnowledgeBase, load_sources, write_index


def read_lines(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def predict(assistant, input_path, output_path):
    output = Path(output_path)
    if output.resolve() == Path(input_path).resolve():
        raise ValueError("Input and output files must be distinct.")
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with Path(input_path).open(encoding="utf-8-sig") as incoming, output.open(
            "w", encoding="utf-8") as outgoing:
        for line_number, line in enumerate(incoming, start=1):
            if not line.strip():
                continue
            try:
                ticket = json.loads(line)
                if not isinstance(ticket, dict):
                    raise ValueError("Expected a JSON object")
            except (ValueError, TypeError):
                # No valid ticket ID is available for a malformed JSON line.
                ticket = {"ticket_id": f"invalid-line-{line_number}"}
                print(f"Invalid ticket on line {line_number}", file=sys.stderr)
            prediction = assistant.predict(ticket)
            outgoing.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            count += 1
    print(f"Wrote {count} predictions to {output}")


def view(args):
    for prediction in read_lines(args.predictions):
        if prediction["ticket_id"] == args.ticket_id:
            result = view_prediction(prediction, args.role, args.user, args.assigned_to)
            print(json.dumps(result, indent=2, ensure_ascii=True))
            return
    raise ValueError(f"Ticket {args.ticket_id} was not found.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    index = commands.add_parser("index", help="Build the historical knowledge index")
    index.add_argument("--tickets", type=Path, required=True)

    prediction = commands.add_parser("predict", help="Analyse JSONL tickets")
    prediction.add_argument("--input", type=Path, required=True)
    prediction.add_argument("--output", type=Path, required=True)

    evaluation = commands.add_parser("evaluate", help="Evaluate against labelled tickets")
    evaluation.add_argument("--gold", type=Path, required=True)
    evaluation.add_argument("--out", type=Path, required=True)

    viewer = commands.add_parser("view", help="Display the fields visible to one viewer")
    viewer.add_argument("--predictions", type=Path, required=True)
    viewer.add_argument("--ticket-id", required=True)
    viewer.add_argument("--role", choices=["client", "support", "functional", "developer"],
                        required=True)
    viewer.add_argument("--user")
    viewer.add_argument("--assigned-to")

    args = parser.parse_args()
    try:
        if args.command == "index":
            print(f"Indexed {write_index(args.tickets)} knowledge passages.")
        elif args.command == "view":
            view(args)
        else:
            assistant = Assistant(KnowledgeBase(load_sources()))
            if args.command == "predict":
                predict(assistant, args.input, args.output)
            else:
                evaluate(assistant, args.gold, args.out)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
