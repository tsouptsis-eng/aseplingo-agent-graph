"""Stand-in agents for the ASEPlingo QA workflow.

The real workflow (run wf_ceddc35b-684, 30/11/2026) used Claude subagents that drove
iPhone and Android simulators. Here each agent is a deterministic function that returns
what the real agent returned in round 1 (data/round1.json), so the graph can be run in
a second, with any agent made to fail on purpose.

Labels are the real agent labels from the workflow script ("qa streak r1",
"verify LT-01 r1", "fix core r1", ...), so a failure plan names agents the way the
run's journal does.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

DATA = json.loads((Path(__file__).resolve().parents[2] / "data" / "round1.json").read_text())
BUGS: dict[str, dict] = {b["id"]: b for b in DATA["bugs"]}
AREAS: dict[str, str] = DATA["devices"]  # area -> device, as in the script's AREAS table
GROUPS = ["core", "shell", "tree", "practice", "info", "test", "lesson"]


class TransientAgentError(Exception):
    """A failure worth retrying with the same agent: rate limit, overloaded API, dropped
    connection. The real workflow runtime retries these itself before giving up."""


class AgentCrash(Exception):
    """A terminal failure of one agent: it died, ran out of context, or returned output
    that did not fit its schema. Retrying the same call does not help; a fresh agent may."""


FailureKind = Literal["crash", "transient", "persistent"]


@dataclass
class Failure:
    """How one agent fails.

    crash       the first agent with this label dies; a second, fresh agent works.
    transient   calls with this label raise TransientAgentError `times` times in all
                (counted across retries and fresh agents), then work.
    persistent  every agent with this label dies (a broken simulator, a bad prompt).
    """

    kind: FailureKind
    times: int = 2


@dataclass
class FailurePlan:
    failures: dict[str, Failure] = field(default_factory=dict)
    calls: Counter = field(default_factory=Counter)
    # Every exception raised is kept alive for the whole run. LangGraph 1.2.24's runner
    # remembers handled errors by id(); once a handled error is freed, CPython may give its
    # id to the GraphInterrupt that ask_owner raises next. The runner then treats the interrupt
    # as handled and runs on past it: the owner is asked, but the answer reaches a finished
    # run (found by the review: 79 of 300 runs ended with neither a stop nor a report).
    raised: list = field(default_factory=list)

    def check(self, label: str, attempt: int) -> None:
        """Raise if the agent `label` (dispatch `attempt`, 1 = first agent) should fail now."""
        self.calls[(label, attempt)] += 1
        f = self.failures.get(label)
        if f is None:
            return
        err: Exception | None = None
        n = sum(c for (lab, _), c in self.calls.items() if lab == label)
        if f.kind == "transient" and n <= f.times:
            err = TransientAgentError(f"{label}: 529 overloaded (call {n})")
        elif f.kind == "crash" and attempt == 1:
            err = AgentCrash(f"{label}: agent died before returning its result")
        elif f.kind == "persistent":
            err = AgentCrash(f"{label}: agent died (attempt {attempt})")
        if err is not None:
            self.raised.append(err)
            raise err


# ---------------------------------------------------------------- the agents


def remove_cards(plan: FailurePlan, attempt: int = 1) -> dict:
    plan.check("remove cards", attempt)
    return {"changed": 41, "leftovers": ["fmt.flash stays in the bank files, unused"], "tests": "tsc, lint, jest, gates: pass"}


def build(plan: FailurePlan, label: str, attempt: int = 1) -> dict:
    plan.check(label, attempt)
    return {"built": list(dict.fromkeys(AREAS.values())), "tests": "smoke flow passes on each device"}


def qa_tester(plan: FailurePlan, area: str, rnd: int, present: set[str], previous: list[str], attempt: int = 1) -> dict:
    """A hands-on tester for one area. In the real script two areas share each device and run
    one after the other; the graph runs all six in one step (see README, Simplified).

    Round 1 returns what the real tester reported. Round 2 retests the bugs it was
    handed first (`previous`), then explores the area again: any real bug of the area
    still in the app is reported, whether or not it was handed over (the real script
    gives such a bug a new id; here it keeps its round-1 id so it can be traced).
    """
    plan.check(f"qa {area} r{rnd}", attempt)
    if rnd == 1:
        found = [b for b in BUGS.values() if b["area"] == area]
    else:
        found = [BUGS[i] for i in sorted(present) if BUGS[i]["area"] == area]
    return {
        "bugs": [{"id": b["id"], "area": area, "group": b["reported_group"], "severity": b["severity"],
                  "retest": b["id"] in previous} for b in found],
        "passed": DATA["passed_checks"][area],
    }


def verifier(plan: FailurePlan, bug_id: str, rnd: int, attempt: int = 1) -> dict:
    """An independent skeptic that tries to refute one reported bug."""
    plan.check(f"verify {bug_id} r{rnd}", attempt)
    b = BUGS[bug_id]
    return {"real": b["real"], "group": b["group"], "reason": "reproduced" if b["real"] else "not a defect"}


def fixer(plan: FailurePlan, group: str, rnd: int, bug_ids: list[str], attempt: int = 1) -> dict:
    """Fixes the confirmed bugs of one file-ownership group (core first, then screens)."""
    plan.check(f"fix {group} r{rnd}", attempt)
    # A partly fixed bug (an edge case left open, in the fixer's own words) stays in the app.
    fixed = [i for i in bug_ids if BUGS[i]["fix"] == "fixed"]
    return {"fixed": fixed, "notFixed": [i for i in bug_ids if i not in fixed]}


def reporter(plan: FailurePlan, attempt: int = 1) -> None:
    plan.check("report", attempt)
