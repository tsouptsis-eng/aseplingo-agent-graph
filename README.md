# ASEPlingo QA agents as a LangGraph: what happens when one agent fails

ASEPlingo is a mobile study app for the Greek ASEP exam. To test it, a multi-agent workflow
was written with these steps:

1. one agent removed a feature (the flash cards) across the codebase;
2. one agent built the app and installed it on two iPhone simulators and an Android emulator;
3. **six hands-on tester agents**, one per area of the app, drove the devices like a real
   learner (wrong answers on purpose, quitting mid-lesson, moving the clock forward) and
   reported bugs;
4. **one independent verifier per bug** tried to refute it;
5. **fixer agents** fixed the confirmed bugs: core logic first, then one agent per screen
   group in parallel, each owning its own files;
6. a second test round, a final build, and a plain-language report for the app's owner.

It ran on 30/11/2026 (run `wf_ceddc35b-684`) and was stopped during the second test round, so
steps 1 to 5 ran once. Round 1: 40 bugs reported, 28 confirmed, 12 refuted, 25 fully fixed
(3 more fixed except for an edge case the fixer itself left open).

This repository rebuilds that workflow as a LangGraph `StateGraph` and asks one question:
**what happens when one of those agents fails?** It runs the graph in two modes and makes
one agent fail at a time.

- **as built** keeps the real script's behaviour. A dead agent becomes `null`: a dead tester
  adds no bugs, a dead verifier's bug counts as not real, and the run goes on. Nothing stops
  the run or records why something is null.
- **hardened** adds four mechanisms:
  - a failure ledger;
  - one fresh agent for each dead tester, verifier or fixer;
  - a human-in-the-loop stop at the gate steps (removing the cards, builds 1 and 2);
  - a report that is always written, also after the owner stops the run, and names every
    failure.

![hardened graph](docs/graph-hardened.png)

The as-built graph is in [docs/graph-as_built.png](docs/graph-as_built.png). The Mermaid
source of both diagrams is in [docs/diagrams.md](docs/diagrams.md).

## Results

`uv run aseplingo-graph` runs ten scenarios in both modes and writes
[docs/scenarios.md](docs/scenarios.md). The ones that show the difference:

| What fails | As built | Hardened |
|---|---|---|
| A tester hits a rate limit | tried again, same result | tried again, same result |
| A tester dies in round 1 | its 11 reports never reach a verifier; round 2 finds the bugs again and they are fixed after it, so 8 fixes are never checked by a tester | a fresh tester reruns the area; every round-1 fix is checked in round 2 |
| A tester dies in round 2 (the last) | the 8 round-1 fixes in that area are never checked; the report shows the area as `passed: null`, with no reason | a fresh tester reruns the area |
| A verifier dies | the bug counts as "not real" and skips the round-1 fix; it is fixed only because round 2 finds it again, and that fix goes unchecked | a second verifier rules on it |
| The core fixer dies | round 2 finds the 8 core bugs again and they are fixed after it, but no tester checks those 8 fixes | a fresh fixer fixes them in round 1, and round 2 checks them |
| Every core fixer dies (one failure, repeated) | both reports list 11 bugs as open; only a bare `null` among the fixes hints at why | the report names the failed fixer |
| The card-removal agent dies | both test rounds run on an app that still has the cards | the run stops and asks the owner; the report says why it stopped |
| The first build dies | testers test whatever build was on the devices before | the run stops and asks the owner |
| The report agent dies | no report at all | a report is written from the state |

In this model, no single dead agent changes how many bugs are fixed in the end: the second
round finds again what the first one lost. Only a failure that repeats (every core fixer)
changes that count. What changes is **whether anyone checks the
fixes** and **whether the owner can tell what happened**. A failure in the last round, at a
gate, or in the report goes unnoticed as built. The hardened mode is built for those cases.

Fixes made in round 2 are never checked by a tester in either mode, because round 2 is the
last test round.

### Found during the review: a lost interrupt

An independent review of this repository ran the hardened card-removal scenario 300 times in
one process. In 79 runs, the owner was asked, but the run had already gone on past the
question, so the answer reached nothing and the run ended with neither a stop nor a report.

The cause is in LangGraph 1.2.24. The runner remembers errors it has handled by their
`id()`. Once a handled error is freed, Python can give the same id to the `GraphInterrupt`
that `ask_owner` raises next, and the runner then treats the interrupt as already handled
and runs on.

The fix here keeps every raised error alive for the whole run (`FailurePlan.raised`). After
the fix, 300 out of 300 runs stopped and wrote the report. `scenarios.run` also fails loudly
if a run the owner stopped did not halt.

## How it maps to LangGraph

| Workflow idea | LangGraph feature |
|---|---|
| six testers, one verifier per bug, one fixer per group | `Send` fan-out from a conditional edge |
| retry a rate-limited call | `RetryPolicy(retry_on=TransientAgentError, max_attempts=3)` on every agent node |
| an agent died after its retries | `add_node(..., error_handler=...)`: the handler gets `NodeError` and returns a `Command` |
| hand a dead task to a fresh agent | a join router re-`Send`s a dead tester, verifier or group fixer once with `attempt=2`; `fix_core`'s error handler routes back to `fix_core` once |
| failure ledger | a state key with an `operator.add` reducer, written only by error handlers |
| stop at a gate and ask the owner | `interrupt()` in `ask_owner`, resumed with `Command(resume="retry" or "stop")`, on an `InMemorySaver` checkpointer; retry is offered once per gate, and stop goes to the report |
| two test rounds | a loop: `fix_join -> next_round -> build` |
| the failure plan for a scenario | `context_schema=Ctx`, read through `Runtime[Ctx]` |

The code is in three files:

- [graph.py](src/aseplingo_agent_graph/graph.py): the graph, both modes;
- [agents.py](src/aseplingo_agent_graph/agents.py): the stand-in agents and failure injection;
- [scenarios.py](src/aseplingo_agent_graph/scenarios.py): the scenarios and the comparison.

## What is real and what is simulated

**Real.** The workflow shape and its failure semantics:

- `agent()` returns `null` after the runtime's own retries;
- a null tester result adds no bugs;
- a null verdict counts as not real;
- the screen-group fixers run even if the core fixer returned null.

These come from the real workflow script. The round-1 data in
[data/round1.json](data/round1.json) comes from the run's journal: each bug's area, device,
owning group, verdict and fix outcome. Three bugs had their main defect fixed, but a fixer's
own notes say a confirmed part of the same defect still happens, in a case the bug report or
its verifier covered. They are marked `partly_fixed` and count as still in the app. The rule,
the three ids, and the three borderline bugs kept as fixed are in the file's `fix_note`.

**Simulated.**

- The agents. Each one is a function that returns the real round-1 result, so a scenario
  runs in under a second and makes no model calls.
- Round 2. The real run was stopped during it. In the model, a round-2 tester reports every
  real bug of its area that is still in the app, and a round-2 fixer gets the same outcome as
  in round 1, so the partly fixed bugs stay partly fixed. A bug found again keeps its round-1
  id. The real script does the same for bugs on the retest list, but would give a new id to a
  bug that was never handed over (one lost through a dead round-1 tester or verifier).
- When a build fails or the cards are not removed, the as-built testers still return the
  real findings. Read the bug counts in those columns as findings about the wrong app.

**Simplified.** In the real run, two areas that share a device run one after the other. Here
all six testers run in the same step. A tester that returns `null` does not stop the next
tester on its device in either version, so the failure behaviour is the same.

## Run it

```bash
uv sync
```

```bash
uv run aseplingo-graph
```

```bash
uv run aseplingo-graph tester-r2 -v
```

The last command prints each mode's timeline for one scenario. The scenarios are
`baseline`, `rate-limit`, `tester-r1`, `tester-r2`, `verifier`, `fixer-core`,
`fixer-persistent`, `remove-cards`, `build` and `report`.

The project needs Python 3.12 and LangGraph 1.2.
