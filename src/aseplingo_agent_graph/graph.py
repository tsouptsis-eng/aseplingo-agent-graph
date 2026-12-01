"""The ASEPlingo QA workflow as a LangGraph StateGraph, in two modes.

as_built   what the real workflow script does. A failed agent becomes `null`. A dead
           tester adds no bugs (round 2's reaches the report as `passed: null`; round 1's
           leaves no trace there); a dead verifier's bug counts as not real; a dead core
           fixer leaves a bare `null` among the fixes; a dead screen-group fixer is filtered
           out. Nothing stops the run or explains a null.
hardened   the same graph with failure handling: every failure goes into a ledger, a
           dead tester, verifier or fixer is handed to a fresh agent once, a failed gate
           step (removing the cards, build 1 or 2) stops and asks the owner, and a report
           is always written (also after the owner stops the run), naming every failure.

Both modes retry transient errors (rate limits) with the same RetryPolicy. The real
workflow runtime does this too.

Shape (one graph, the QA round is a loop that runs twice):

    remove_cards -> build -> qa_tester x6 (Send) -> qa_join -> verifier xN (Send) -> verify_join
       -> fix_core -> fix_group xG (Send) -> fix_join -> next_round -> build ... -> report
"""

from __future__ import annotations

import operator
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import NodeError
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, RetryPolicy, Send, interrupt

from . import agents
from .agents import AREAS, BUGS, FailurePlan, TransientAgentError

Mode = Literal["as_built", "hardened"]
LAST_QA_ROUND = 2
BUILD_LABEL = {1: "build 1", 2: "build 2", 3: "final build"}

# Transient errors only: an AgentCrash is never retried with the same call.
RETRY = RetryPolicy(max_attempts=3, initial_interval=0.01, backoff_factor=2.0, jitter=False,
                    retry_on=TransientAgentError)
GATE_TRIES = 2  # the owner may retry a gate step once; after that the only choice is stop


@dataclass
class Ctx:
    mode: Mode
    plan: FailurePlan = field(default_factory=FailurePlan)


class State(TypedDict, total=False):
    round: int
    cards: dict | None
    cards_attempts: int
    builds: Annotated[list, operator.add]     # {round, label, attempt, ok}
    qa: Annotated[list, operator.add]         # {round, area, attempt, result | None}
    verdicts: Annotated[list, operator.add]   # {round, id, attempt, verdict | None}
    fixes: Annotated[list, operator.add]      # {round, group, attempt, bugs, result | None}
    failures: Annotated[list, operator.add]   # the ledger (hardened only): what failed, where
    trace: Annotated[list, operator.add]      # an observer's log of what really happened
    halted: str | None
    report: dict | None


# ---------------------------------------------------------------- state helpers


def latest(entries: list, rnd: int, key: str) -> dict[str, dict]:
    """The last entry per `key` in round `rnd` (a second-chance agent replaces the first)."""
    out: dict[str, dict] = {}
    for e in entries:
        if e["round"] == rnd:
            out[e[key]] = e
    return out


def fixed_ids(state: State) -> set[str]:
    return {i for f in state.get("fixes", []) if f["result"] for i in f["result"]["fixed"]}


def present(state: State) -> set[str]:
    """Real bugs still in the app: ground truth, which no agent in the graph can see."""
    return {i for i, b in BUGS.items() if b["real"]} - fixed_ids(state)


def reported(state: State, rnd: int) -> list[dict]:
    """Bugs the testers of round `rnd` reported. Like the script, a tester whose result is
    null simply contributes nothing (`q.result && q.result.bugs ? ... : []`)."""
    return [b for q in latest(state.get("qa", []), rnd, "area").values() if q["result"] for b in q["result"]["bugs"]]


def confirmed(state: State, rnd: int) -> list[dict]:
    """Bugs a verifier called real. A null verdict is not real (`b.verdict && b.verdict.real`)."""
    v = latest(state.get("verdicts", []), rnd, "id")
    return [b for b in reported(state, rnd) if v.get(b["id"], {}).get("verdict") and v[b["id"]]["verdict"]["real"]]


def group_of(state: State, rnd: int, bug: dict) -> str:
    v = latest(state.get("verdicts", []), rnd, "id").get(bug["id"], {}).get("verdict") or {}
    return v.get("group") or bug.get("group") or "core"


# ---------------------------------------------------------------- graph


def build_graph(mode: Mode):
    hardened = mode == "hardened"

    def on_failure(node: str, label: str, attempt: int, rnd: int, extra: dict, err: BaseException) -> dict:
        """What a failed agent leaves behind once retries are spent.

        as built: `null` and nothing else; the observer trace sees it, the workflow does not.
        hardened: the same `null`, plus a ledger entry that the joins and the report read.
        """
        what = "null, no log" if not hardened else "null + ledger entry"
        update: dict[str, Any] = {"trace": [f"r{rnd} {label}: FAILED ({type(err).__name__}) -> {what}"], **extra}
        if hardened:
            update["failures"] = [{"node": node, "agent": label, "round": rnd, "attempt": attempt, "error": str(err)}]
        return update

    # ----- remove the cards (the owner's decision «Καθόλου κάρτες»)

    def remove_cards(state: State, runtime: Runtime[Ctx]):
        attempt = state.get("cards_attempts", 0) + 1
        res = agents.remove_cards(runtime.context.plan, attempt)
        return {"cards": res, "cards_attempts": attempt, "trace": ["r0 remove cards: ok"]}

    def remove_cards_failed(state: State, error: NodeError):
        attempt = state.get("cards_attempts", 0) + 1
        return Command(update=on_failure("remove_cards", "remove cards", attempt, 0,
                                         {"cards": None, "cards_attempts": attempt}, error.error),
                       goto="ask_owner" if hardened else "build")

    # ----- build and install on the three devices (build 1, build 2, final build)

    def build(state: State, runtime: Runtime[Ctx]):
        rnd = state.get("round", 1)
        attempt = 1 + sum(1 for b in state.get("builds", []) if b["round"] == rnd)
        agents.build(runtime.context.plan, BUILD_LABEL[rnd], attempt)
        return {"round": rnd, "builds": [{"round": rnd, "label": BUILD_LABEL[rnd], "attempt": attempt, "ok": True}],
                "trace": [f"r{rnd} {BUILD_LABEL[rnd]}: ok"]}

    def build_failed(state: State, error: NodeError):
        rnd = state.get("round", 1)
        attempt = 1 + sum(1 for b in state.get("builds", []) if b["round"] == rnd)
        upd = on_failure("build", BUILD_LABEL[rnd], attempt, rnd,
                         {"round": rnd, "builds": [{"round": rnd, "label": BUILD_LABEL[rnd], "attempt": attempt, "ok": False}]},
                         error.error)
        # The final build gates nothing (no tester follows it): it goes to the report, in the ledger.
        return Command(update=upd, goto="ask_owner" if hardened and rnd <= LAST_QA_ROUND else "after_build")

    def after_build(state: State):
        """as built: the script awaits the build and goes on whatever it returned."""
        return {}

    def route_after_build(state: State):
        rnd = state["round"]
        if rnd > LAST_QA_ROUND:
            return "report"
        previous = [b["id"] for b in confirmed(state, rnd - 1)] if rnd > 1 else []
        return [Send("qa_tester", {"round": rnd, "area": a, "attempt": 1, "previous": previous,
                                   "present": sorted(present(state))}) for a in AREAS]

    # ----- the owner decides (hardened only): human in the loop through interrupt()

    def ask_owner(state: State):
        cards_failed = state.get("cards", "missing") is None
        rnd = state.get("round", 1)
        step = "remove_cards" if cards_failed else "build"
        label = "remove cards" if cards_failed else BUILD_LABEL[rnd]
        tries = state.get("cards_attempts", 0) if cards_failed else sum(1 for b in state.get("builds", []) if b["round"] == rnd)
        options = ["retry", "stop"] if tries < GATE_TRIES else ["stop"]
        decision = interrupt({"failed": label, "tries": tries,
                              "why_it_matters": "every tester after this step would test the wrong app",
                              "options": options})
        if decision == "retry" and "retry" in options:
            return Command(goto=step, update={"trace": [f"owner: retry {label}"]})
        # Stopping still ends in a report: the owner reads why the run stopped and what never ran.
        return Command(goto="report", update={"halted": f"{label} failed; owner chose to stop",
                                              "trace": [f"owner: stop after {label} failed"]})

    # ----- QA: one hands-on tester per area (the real script runs the two areas that share a
    #       device one after the other; here all six run in one step)

    def qa_tester(task: dict, runtime: Runtime[Ctx]):
        rnd, area, attempt = task["round"], task["area"], task["attempt"]
        res = agents.qa_tester(runtime.context.plan, area, rnd, set(task["present"]), task["previous"], attempt)
        who = "" if attempt == 1 else " (fresh agent)"
        return {"qa": [{"round": rnd, "area": area, "attempt": attempt, "result": res}],
                "trace": [f"r{rnd} qa {area} r{rnd}{who}: {len(res['bugs'])} bugs"]}

    def qa_failed(task: dict, error: NodeError):
        rnd, area, attempt = task["round"], task["area"], task["attempt"]
        return Command(update=on_failure("qa_tester", f"qa {area} r{rnd}", attempt, rnd,
                                         {"qa": [{"round": rnd, "area": area, "attempt": attempt, "result": None}]},
                                         error.error),
                       goto="qa_join")

    def qa_join(state: State):
        return {}

    def route_after_qa(state: State):
        rnd = state["round"]
        runs = latest(state.get("qa", []), rnd, "area")
        if hardened:
            redo = [a for a, q in runs.items() if q["result"] is None and q["attempt"] < 2]
            if redo:
                previous = [b["id"] for b in confirmed(state, rnd - 1)] if rnd > 1 else []
                return [Send("qa_tester", {"round": rnd, "area": a, "attempt": 2, "previous": previous,
                                           "present": sorted(present(state))}) for a in redo]
        bugs = reported(state, rnd)
        if not bugs:
            return "fix_core"
        return [Send("verifier", {"round": rnd, "id": b["id"], "attempt": 1}) for b in bugs]

    # ----- verify: an independent skeptic per reported bug

    def verifier(task: dict, runtime: Runtime[Ctx]):
        rnd, bug_id, attempt = task["round"], task["id"], task["attempt"]
        v = agents.verifier(runtime.context.plan, bug_id, rnd, attempt)
        return {"verdicts": [{"round": rnd, "id": bug_id, "attempt": attempt, "verdict": v}]}

    def verifier_failed(task: dict, error: NodeError):
        rnd, bug_id, attempt = task["round"], task["id"], task["attempt"]
        return Command(update=on_failure("verifier", f"verify {bug_id} r{rnd}", attempt, rnd,
                                         {"verdicts": [{"round": rnd, "id": bug_id, "attempt": attempt, "verdict": None}]},
                                         error.error),
                       goto="verify_join")

    def verify_join(state: State):
        rnd = state["round"]
        real = confirmed(state, rnd)
        return {"trace": [f"r{rnd} verify: {len(real)} confirmed of {len(reported(state, rnd))}"]}

    def route_after_verify(state: State):
        rnd = state["round"]
        if hardened:
            redo = [i for i, v in latest(state.get("verdicts", []), rnd, "id").items()
                    if v["verdict"] is None and v["attempt"] < 2]
            if redo:
                return [Send("verifier", {"round": rnd, "id": i, "attempt": 2}) for i in redo]
        return "fix_core"

    # ----- fix: core first (engine, state, storage), then the screen groups in parallel

    def fix_core(state: State, runtime: Runtime[Ctx]):
        rnd = state["round"]
        bugs = [b["id"] for b in confirmed(state, rnd) if group_of(state, rnd, b) == "core"]
        if not bugs:
            return {}
        attempt = 1 + sum(1 for f in state.get("fixes", []) if f["round"] == rnd and f["group"] == "core")
        res = agents.fixer(runtime.context.plan, "core", rnd, bugs, attempt)
        return {"fixes": [{"round": rnd, "group": "core", "attempt": attempt, "bugs": bugs, "result": res}],
                "trace": [f"r{rnd} fix core r{rnd}: fixed {len(res['fixed'])}/{len(bugs)}"]}

    def fix_core_failed(state: State, error: NodeError):
        rnd = state["round"]
        bugs = [b["id"] for b in confirmed(state, rnd) if group_of(state, rnd, b) == "core"]
        attempt = 1 + sum(1 for f in state.get("fixes", []) if f["round"] == rnd and f["group"] == "core")
        return Command(update=on_failure("fix_core", f"fix core r{rnd}", attempt, rnd,
                                         {"fixes": [{"round": rnd, "group": "core", "attempt": attempt, "bugs": bugs, "result": None}]},
                                         error.error),
                       goto="fix_core" if hardened and attempt < 2 else "after_core")

    def after_core(state: State):
        return {}

    def route_to_groups(state: State):
        rnd = state["round"]
        by_group: dict[str, list[str]] = {}
        for b in confirmed(state, rnd):
            g = group_of(state, rnd, b)
            if g != "core":
                by_group.setdefault(g, []).append(b["id"])
        if not by_group:
            return "fix_join"
        return [Send("fix_group", {"round": rnd, "group": g, "bugs": ids, "attempt": 1}) for g, ids in by_group.items()]

    def fix_group(task: dict, runtime: Runtime[Ctx]):
        rnd, g, attempt = task["round"], task["group"], task["attempt"]
        res = agents.fixer(runtime.context.plan, g, rnd, task["bugs"], attempt)
        return {"fixes": [{"round": rnd, "group": g, "attempt": attempt, "bugs": task["bugs"], "result": res}],
                "trace": [f"r{rnd} fix {g} r{rnd}: fixed {len(res['fixed'])}/{len(task['bugs'])}"]}

    def fix_group_failed(task: dict, error: NodeError):
        rnd, g, attempt = task["round"], task["group"], task["attempt"]
        return Command(update=on_failure("fix_group", f"fix {g} r{rnd}", attempt, rnd,
                                         {"fixes": [{"round": rnd, "group": g, "attempt": attempt, "bugs": task["bugs"], "result": None}]},
                                         error.error),
                       goto="fix_join")

    def fix_join(state: State):
        return {}

    def route_after_fix(state: State):
        rnd = state["round"]
        if hardened:
            redo = [f for f in latest(state.get("fixes", []), rnd, "group").values()
                    if f["result"] is None and f["attempt"] < 2 and f["group"] != "core"]
            if redo:
                return [Send("fix_group", {"round": rnd, "group": f["group"], "bugs": f["bugs"], "attempt": 2}) for f in redo]
        return "next_round"

    def next_round(state: State):
        return {"round": state["round"] + 1}

    # ----- report for the owner

    def report(state: State, runtime: Runtime[Ctx]):
        attempt = 1
        agents.reporter(runtime.context.plan, attempt)
        return {"report": write_report(state, hardened, fallback=False), "trace": ["report: written"]}

    def report_failed(state: State, error: NodeError):
        upd = on_failure("report", "report", 1, LAST_QA_ROUND + 1, {}, error.error)
        if hardened:
            # The report is the owner's only view of the run: write it from the state without an agent.
            upd["report"] = write_report({**state, "failures": state.get("failures", []) + upd["failures"]}, True, fallback=True)
            upd["trace"].append("report: written from the state by the fallback")
        else:
            upd["report"] = None
        return Command(update=upd, goto=END)

    g = StateGraph(State, context_schema=Ctx)
    g.add_node("remove_cards", remove_cards, retry_policy=RETRY, error_handler=remove_cards_failed,
               destinations=("build", "ask_owner") if hardened else ("build",))
    g.add_node("build", build, retry_policy=RETRY, error_handler=build_failed,
               destinations=("after_build", "ask_owner") if hardened else ("after_build",))
    g.add_node("after_build", after_build)
    g.add_node("qa_tester", qa_tester, retry_policy=RETRY, error_handler=qa_failed)
    g.add_node("qa_join", qa_join)
    g.add_node("verifier", verifier, retry_policy=RETRY, error_handler=verifier_failed)
    g.add_node("verify_join", verify_join)
    g.add_node("fix_core", fix_core, retry_policy=RETRY, error_handler=fix_core_failed)
    g.add_node("after_core", after_core)
    g.add_node("fix_group", fix_group, retry_policy=RETRY, error_handler=fix_group_failed)
    g.add_node("fix_join", fix_join)
    g.add_node("next_round", next_round)
    g.add_node("report", report, retry_policy=RETRY, error_handler=report_failed)
    if hardened:
        g.add_node("ask_owner", ask_owner, destinations=("remove_cards", "build", "report"))

    # The re-dispatch edges exist only when hardened, so the drawn as-built graph has none.
    again = (lambda node: [node]) if hardened else (lambda node: [])
    g.add_edge(START, "remove_cards")
    g.add_edge("remove_cards", "build")
    g.add_edge("build", "after_build")
    g.add_conditional_edges("after_build", route_after_build, ["qa_tester", "report"])
    g.add_edge("qa_tester", "qa_join")
    g.add_conditional_edges("qa_join", route_after_qa, again("qa_tester") + ["verifier", "fix_core"])
    g.add_edge("verifier", "verify_join")
    g.add_conditional_edges("verify_join", route_after_verify, again("verifier") + ["fix_core"])
    g.add_edge("fix_core", "after_core")
    g.add_conditional_edges("after_core", route_to_groups, ["fix_group", "fix_join"])
    g.add_edge("fix_group", "fix_join")
    g.add_conditional_edges("fix_join", route_after_fix, again("fix_group") + ["next_round"])
    g.add_edge("next_round", "build")
    g.add_edge("report", END)
    return g.compile(checkpointer=InMemorySaver(), name=f"aseplingo-qa-{mode}")


# ---------------------------------------------------------------- the owner's report


def write_report(state: State, hardened: bool, fallback: bool) -> dict:
    """What the owner reads.

    As built, it holds what the script passes to its report agent: every round's bugs with
    `real` (null when the verifier died), every fixer's result (a dead core fixer as a bare
    null; dead group fixers are filtered out), round 2's `passed` per area (null when the
    tester died) and the final build (null when it died). `open` is what those inputs show
    as confirmed and not fully fixed: confirmed and in no `fixed` list, or named in a
    `notFixed` list. A null explains nothing, so a reader sees a gap but not its cause.

    Hardened adds the run's halt reason, every failed agent, every area left untested and
    every bug left unverified."""
    last = LAST_QA_ROUND
    fixes = latest_fixes(state)
    if not hardened:
        # the script's `.filter(Boolean)` on the group fixers: only a dead core fixer stays as null
        fixes = [f for f in fixes if f["result"] is not None or f["group"] == "core"]
    fixed = {i for f in fixes if f["result"] for i in f["result"]["fixed"]}
    not_fixed = {i for f in fixes if f["result"] for i in f["result"]["notFixed"]}
    rounds = {}
    for rnd in range(1, last + 1):
        v = latest(state.get("verdicts", []), rnd, "id")
        rounds[rnd] = [{"id": b["id"], "real": (v.get(b["id"], {}).get("verdict") or {}).get("real")} for b in reported(state, rnd)]
    real_any = {b["id"] for bugs in rounds.values() for b in bugs if b["real"]}
    finals = [b for b in state.get("builds", []) if b["round"] == last + 1]
    out: dict[str, Any] = {
        "open": sorted((real_any - fixed) | not_fixed),
        "bugs": rounds,
        "fixes": [f["result"] for f in fixes],
        "passed": {a: (q["result"]["passed"] if q["result"] else None) for a, q in latest(state.get("qa", []), last, "area").items()},
        "final_build": ("ok" if finals[-1]["ok"] else None) if finals else None,
    }
    if hardened:
        out["halted"] = state.get("halted")
        untested = {rnd: sorted(a for a in AREAS if not (latest(state.get("qa", []), rnd, "area").get(a) or {}).get("result"))
                    for rnd in range(1, last + 1)}
        unverified = sorted({i for rnd in range(1, last + 1) for i, v in latest(state.get("verdicts", []), rnd, "id").items()
                             if v["verdict"] is None})
        unfixed = sorted({i for f in latest_fixes(state) if f["result"] is None for i in f["bugs"]})
        out.update({"untested": untested, "unverified": unverified, "fixer_failed": unfixed,
                    "failed_agents": [f["agent"] + f" (attempt {f['attempt']})" for f in state.get("failures", [])],
                    "fallback": fallback})
    return out


def latest_fixes(state: State) -> list[dict]:
    out: dict[tuple, dict] = {}
    for f in state.get("fixes", []):
        out[(f["round"], f["group"])] = f
    return list(out.values())
