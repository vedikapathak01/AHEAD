"""Command-line entry point.

    python run_ahead.py "Is obesity associated with hypertension among adults?"
    python run_ahead.py --rounds 2            # autonomous exploration
"""
import argparse
import sys
from pathlib import Path

try:
    import statsmodels  # noqa: F401
    import anthropic  # noqa: F401
except ImportError as e:
    sys.exit(f"Missing package ({e.name}). Activate the project environment first:\n"
             f"    source venv/bin/activate        (Windows: venv\\Scripts\\activate)\n"
             f"or install the requirements:  pip install -r requirements.txt")

from ahead import catalog, pdf_report, report
from ahead.data import load_dataset
from ahead.pipeline import Settings, run


def main():
    ap = argparse.ArgumentParser(description="AHEAD: AI-powered epidemiological hypothesis exploration on NHANES")
    ap.add_argument("question", nargs="?", default="", help="Research question (omit for autonomous exploration)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--per-round", type=int, default=3)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--threshold", type=float, default=0.30, help="attenuation threshold for WEAKENED")
    ap.add_argument("--unweighted", action="store_true", help="ignore NHANES survey weights")
    ap.add_argument("--out", default="reports", help="output directory")
    args = ap.parse_args()

    df = load_dataset(progress=print)
    settings = Settings(args.rounds, args.per_round, args.alpha, args.threshold, not args.unweighted)
    session = run(df, args.question, settings, progress=print)
    if not session.results:
        topics = ", ".join(v.label for v in catalog.CATALOG.values())
        sys.exit(f"\nNo hypotheses tested. {session.stop_reason}\n\nAHEAD can study: {topics}.")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = session.started.replace(" ", "_").replace(":", "")
    (out / f"ahead_report_{stamp}.md").write_text(report.to_markdown(session))
    (out / f"ahead_results_{stamp}.json").write_text(report.to_json(session))
    (out / f"ahead_report_{stamp}.pdf").write_bytes(pdf_report.to_pdf(session))
    print()
    for row in report.summary_rows(session):
        print(f"{row['ID']:4} {row['Verdict']:11} {row['Exposure']} → {row['Outcome']} [{row['Population']}]  "
              f"crude {row['Crude']}  adjusted {row['Adjusted']}")
    print(f"\nReports written to {out.resolve()}/ahead_report_{stamp}.pdf (and .md, .json)")


if __name__ == "__main__":
    main()
