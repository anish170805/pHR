"""Render the compiled pHR LangGraph as a PNG and open it."""

from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from langgraph_agent.graph import graph


def main() -> int:
    default_output = Path(__file__).resolve().with_name("langgraph_agent.png")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=default_output,
        help=f"PNG output path (default: {default_output}).",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Save the PNG without opening it.",
    )
    args = parser.parse_args()

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    graph.get_graph().draw_mermaid_png(output_file_path=str(output))
    print(f"Graph image saved to {output}")
    if not args.no_open:
        webbrowser.open(output.as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
