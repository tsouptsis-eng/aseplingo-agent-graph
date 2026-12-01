"""Run the QA graph with one agent failing, in both modes, and compare the outcome.

    uv run aseplingo-graph                 # every scenario, both modes, writes docs/
    uv run aseplingo-graph tester-r2 -v    # one scenario, with the timeline of each mode
"""

from __future__ import annotations

import argparse
import uuid
from dataclasses import dataclass
from pathlib import Path

from langgraph.types import Command

from .agents import AREAS, BUGS, Failure, FailurePlan
from .graph import LAST_QA_ROUND, Ctx, build_graph, fixed_ids, latest

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Scenario:
    key: str
    title: str
    failures: dict[str, Failure]
    note: str


SCENARIOS = [
    Scenario("baseline", "No agent fails", {},
             "Round 1 reproduces the real run: 40 bugs reported, 28 confirmed, 12 refuted, 25 fully fixed."),
    Scenario("rate-limit", "A tester hits a rate limit twice",
             {"qa streak r1": Failure("transient", times=2)},
             "The RetryPolicy tries the same call again; both modes end exactly as in the baseline."),
    Scenario("tester-r1", "The Android tester of round 1 dies (streak area, 11 reports)",
             {"qa streak r1": Failure("crash")},
             "As built, its 11 reports never reach a verifier. Round 2 finds the streak bugs again and "
             "they are fixed after it, so no tester ever checks those fixes."),
    Scenario("tester-r2", "The Android tester of round 2 dies (streak area)",
             {"qa streak r2": Failure("crash")},
             "Round 2 is the last test round. As built, the streak area's round-1 fixes are never "
             "retested, and the report shows that area as `passed: null` with no reason."),
    Scenario("verifier", "The verifier of a real core bug dies (LT-01, level test)",
             {"verify LT-01 r1": Failure("crash")},
             "As built, a null verdict counts as 'not real': the bug skips the round-1 fix and the "
             "round-2 retest list, and is fixed only because a round-2 tester finds it again "
             "(its fix then goes untested)."),
    Scenario("fixer-core", "The core fixer of round 1 dies",
             {"fix core r1": Failure("crash")},
             "The screen-group fixers run anyway. As built, round 2 finds the 8 core bugs again and "
             "they are fixed after it, but no tester checks those 8 fixes."),
    Scenario("fixer-persistent", "Every core fixer dies (a broken toolchain)",
             {"fix core r1": Failure("persistent"), "fix core r2": Failure("persistent")},
             "A fresh agent does not help. Both reports list the core bugs as open; as built, only a "
             "bare `null` among the fixes hints at why; hardened, the report names the failed fixer."),
    Scenario("remove-cards", "The agent that removes the cards dies",
             {"remove cards": Failure("crash")},
             "As built, the build and both QA rounds run on the app that still has the cards. "
             "Hardened, the run stops and asks the owner (interrupt); the owner says stop, and the "
             "report says why the run stopped."),
    Scenario("build", "The first build dies",
             {"build 1": Failure("persistent")},
             "As built, testers start on whatever build was on the simulators before. "
             "Hardened, the run stops and asks the owner; the owner says stop."),
    Scenario("report", "The report agent dies",
             {"report": Failure("crash")},
             "As built, the run ends with no report at all. Hardened, a report is written from the state."),
]

MAX_ASKS = 5


def run(mode: str, sc: Scenario, owner: str = "stop") -> dict:
    app = build_graph(mode)  # type: ignore[arg-type]
    plan = FailurePlan(dict(sc.failures))
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 200}
    out = app.invoke({"round": 1}, cfg, context=Ctx(mode, plan))  # type: ignore[arg-type]
    asked = []
    while out.get("__interrupt__"):
        if len(asked) >= MAX_ASKS:
            raise RuntimeError(f"{sc.key}: still asking the owner after {MAX_ASKS} answers")
        asked.append(out["__interrupt__"][0].value)
        out = app.invoke(Command(resume=owner), cfg, context=Ctx(mode, plan))  # type: ignore[arg-type]
    if mode == "hardened" and asked and not out.get("halted") and owner == "stop":
        raise RuntimeError(f"{sc.key}: the owner said stop but the run did not halt (lost interrupt?)")
    out["asked_owner"] = asked
    out["calls"] = plan.calls
    return out


def unchecked_fixes(state: dict) -> set[str]:
    """Bugs fully fixed in some round with no successful tester of their area in a later round."""
    tested = {(q["round"], q["area"]) for q in state.get("qa", []) if q["result"]}
    out = set()
    for f in state.get("fixes", []):
        for i in (f["result"] or {}).get("fixed", []):
            if not any((r, BUGS[i]["area"]) in tested for r in range(f["round"] + 1, LAST_QA_ROUND + 1)):
                out.add(i)
    return out


def outcome(state: dict) -> dict:
    """Ground truth after a run, measured from outside the graph."""
    real = {i for i, b in BUGS.items() if b["real"]}
    left = real - fixed_ids(state)
    rep = state.get("report")
    halted = state.get("halted")
    qa_ran = {q["round"] for q in state.get("qa", [])}
    untested_last = sorted(a for a in AREAS if not (latest(state.get("qa", []), LAST_QA_ROUND, "area").get(a) or {}).get("result"))
    if rep is None:
        flagged: set[str] = set()
    else:
        flagged = set(rep["open"]) | set(rep.get("unverified", [])) | set(rep.get("fixer_failed", []))
        flagged |= {i for i in left if BUGS[i]["area"] in rep.get("untested", {}).get(LAST_QA_ROUND, [])}
    failed = [t for t in state.get("trace", []) if "FAILED" in t]
    stale = any(not b["ok"] for b in state.get("builds", []) if b["round"] <= LAST_QA_ROUND) and bool(qa_ran)
    # A run the owner stopped tested nothing, so its bug counts say nothing ("-").
    return {
        "halted": halted,
        "agents_failed": len(failed),
        "retries": sum(n - 1 for n in state["calls"].values() if n > 1),
        "tested_app_with_cards": state.get("cards") is None and bool(qa_ran),
        "tested_stale_build": stale,
        "bugs_fixed": "-" if halted else len(real) - len(left),
        "bugs_left": "-" if halted else len(left),
        "bugs_left_unreported": "-" if halted else len(left - flagged),
        "fixes_unchecked": "-" if halted else len(unchecked_fixes(state)),
        "areas_untested_r2": "-" if halted else (", ".join(untested_last) or "none"),
        "report": "none" if rep is None else ("fallback" if rep.get("fallback") else "yes"),
        "failures_in_report": len(rep.get("failed_agents", [])) if rep else 0,
    }


ROWS = [
    ("halted", "Run stopped for the owner"),
    ("agents_failed", "Agent failures (after retries)"),
    ("retries", "Transient retries"),
    ("tested_app_with_cards", "Tested the app that still has cards"),
    ("tested_stale_build", "Tested a build that failed to install"),
    ("bugs_fixed", "Real bugs fully fixed (of 28)"),
    ("bugs_left", "Real bugs left in the app"),
    ("bugs_left_unreported", "... of which the report does not list"),
    ("fixes_unchecked", "Fixes no later tester checked"),
    ("areas_untested_r2", "Areas with no round-2 test"),
    ("report", "Report for the owner"),
    ("failures_in_report", "Failures named in the report"),
]


def fmt(v) -> str:
    if v is None or v is False:
        return "no"
    if v is True:
        return "yes"
    if isinstance(v, str) and len(v) > 40:
        return "yes"
    return str(v) if v != "" else "none"


def table(sc: Scenario, a: dict, h: dict) -> str:
    lines = [f"| | as built | hardened |", "|---|---|---|"]
    for k, label in ROWS:
        lines.append(f"| {label} | {fmt(a[k])} | {fmt(h[k])} |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scenario", nargs="?", help="one of: " + ", ".join(s.key for s in SCENARIOS))
    p.add_argument("-v", "--verbose", action="store_true", help="print each mode's timeline")
    args = p.parse_args()
    chosen = [s for s in SCENARIOS if args.scenario in (None, s.key)]
    if not chosen:
        p.error(f"unknown scenario {args.scenario!r}")

    md = ["# What happens when one agent fails", "",
          "Generated by `uv run aseplingo-graph`. Each scenario makes one agent fail and runs the "
          "same LangGraph twice: **as built** (the real workflow's behaviour: a failed agent becomes "
          "`null` and the run goes on) and **hardened** (failure ledger, one fresh agent per dead "
          "tester, verifier or fixer, owner decision at the gates, a report that is always written).", "",
          "Fixes made in round 2 are never checked by a tester in either mode, because round 2 is "
          "the last test round.", ""]
    for sc in chosen:
        sa, sh = run("as_built", sc), run("hardened", sc)
        a, h = outcome(sa), outcome(sh)
        print(f"\n== {sc.key}: {sc.title}\n{sc.note}\n")
        print(table(sc, a, h))
        if args.verbose:
            for name, s in (("as built", sa), ("hardened", sh)):
                print(f"\n-- timeline, {name}")
                for t in s.get("trace", []):
                    print("  ", t)
                if s.get("report") is not None:
                    print("   report:", s["report"])
        md += [f"## {sc.title}", "", f"`{sc.key}`: {sc.note}", "", table(sc, a, h), ""]
        if sc.key == "tester-r2":
            md += ["Timeline, as built:", "", "```"] + sa["trace"] + ["```", "", "Timeline, hardened:", "", "```"] + sh["trace"] + ["```", ""]
    if args.scenario is None:
        (ROOT / "docs").mkdir(exist_ok=True)
        (ROOT / "docs" / "scenarios.md").write_text("\n".join(md))
        for mode in ("as_built", "hardened"):
            (ROOT / "docs" / f"graph-{mode}.mmd").write_text(build_graph(mode).get_graph().draw_mermaid())  # type: ignore[arg-type]
        print("\nwrote docs/scenarios.md, docs/graph-as_built.mmd, docs/graph-hardened.mmd")


if __name__ == "__main__":
    main()
