"""Command line: fetch, index, ask, serve, eval, calibrate, and the static demo."""

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import ROOT, Settings, get_settings


def cmd_fetch(settings: Settings, args) -> int:
    from .corpus import fetch

    fetch(settings.corpus_dir)
    return 0


def cmd_index(settings: Settings, args) -> int:
    from .corpus import fetch
    from .encoders import FastEmbedder
    from .index import build_index

    fetch(settings.corpus_dir)
    index = build_index(settings, FastEmbedder(settings))
    print(f"indexed {len(index.chunks)} chunks from {len(index.documents)} documents")
    return 0


def cmd_ask(settings: Settings, args) -> int:
    from .pipeline import Pipeline

    answer = Pipeline.from_settings(settings).ask(" ".join(args.question))
    print(answer.text)
    for c in answer.citations:
        where = f"p. {c.page_start}, line {c.line_start}"
        if (c.page_end, c.line_end) != (c.page_start, c.line_start):
            same_page = c.page_end == c.page_start
            where += f"–{c.line_end}" if same_page else f" to p. {c.page_end}, line {c.line_end}"
        print(f"  [{c.citation}; {where}] {c.url}")
    for notice in answer.notices:
        print(f"  ! {notice.text} {notice.source}")
    for warning in answer.warnings:
        print(f"  ! {warning}")
    return 0


def cmd_serve(settings: Settings, args) -> int:
    import uvicorn

    from .api import create_app

    uvicorn.run(create_app(settings), host=args.host, port=args.port, log_config=None)
    return 0


def cmd_eval(settings: Settings, args) -> int:
    from .evals.run import check_thresholds, run_evals
    from .evals.scoreboard import render, update_readme

    result = run_evals(settings, split=args.split, answers=not args.retrieval_only,
                       judge=not args.no_judge, workers=args.workers)  # fmt: skip
    print(render(result))
    if args.publish:
        path = settings.evals_dir / "results" / "latest.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(result, indent=2) + "\n")
        update_readme(ROOT / "README.md", result)
    if args.check:
        failures = check_thresholds(result, settings.evals_dir / "thresholds.json")
        for failure in failures:
            print(f"REGRESSION {failure}", file=sys.stderr)
        return bool(failures)
    return 0


def cmd_calibrate(settings: Settings, args) -> int:
    from .evals.calibrate import calibrate

    print(calibrate(settings))
    return 0


def cmd_export_demo(settings: Settings, args) -> int:
    from .demo import export
    from .pipeline import Pipeline

    settings = settings.model_copy(update={"generator": "extractive"})
    export(settings, args.site, Pipeline.from_settings(settings))
    return 0


def cmd_score_demo(settings: Settings, args) -> int:
    from .demo import score
    from .evals.run import below_floors

    result = score(settings, args.answers, args.site)
    print(f"{result['same_answer']} of {result['n']} answers match the server's word for word")
    for name, value in result["metrics"].items():
        print(f"{name}: {value['mean']:.3f}")
    failures = below_floors({"answers": result["metrics"]}, settings.evals_dir / "thresholds.json")
    for failure in failures:
        print(f"FAIL {failure}", file=sys.stderr)
    return bool(failures)


def main() -> None:
    parser = argparse.ArgumentParser(prog="hybrid-rag", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(required=True)

    sub.add_parser("fetch", help="download and verify the corpus").set_defaults(run=cmd_fetch)
    sub.add_parser("index", help="parse, chunk and embed the corpus").set_defaults(run=cmd_index)

    p = sub.add_parser("ask", help="answer one question")
    p.add_argument("question", nargs="+")
    p.set_defaults(run=cmd_ask)

    p = sub.add_parser("serve", help="run the API and web UI")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(run=cmd_serve)

    p = sub.add_parser("eval", help="run the eval suite")
    p.add_argument("--split", choices=["dev", "test"], default="test")
    p.add_argument("--retrieval-only", action="store_true")
    p.add_argument("--no-judge", action="store_true", help="skip the LLM-judged metrics")
    p.add_argument("--publish", action="store_true", help="update latest.json and the README")
    p.add_argument("--check", action="store_true", help="exit 1 below evals/thresholds.json")
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(run=cmd_eval)

    p = sub.add_parser("calibrate", help="show dev-split rerank scores for choosing thresholds")
    p.set_defaults(run=cmd_calibrate)

    p = sub.add_parser("export-demo", help="write the static in-browser demo")
    p.add_argument("site", type=Path)
    p.set_defaults(run=cmd_export_demo)

    p = sub.add_parser("score-demo", help="score the answers written by demo/check.mjs")
    p.add_argument("answers", type=Path)
    p.add_argument("site", type=Path)
    p.set_defaults(run=cmd_score_demo)

    args = parser.parse_args()
    serving = args.run is cmd_serve
    logging.basicConfig(
        level=logging.INFO if args.verbose or serving else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    sys.exit(args.run(get_settings(), args))


if __name__ == "__main__":
    main()
