# Diagrams

## Hardened: what happens when one agent fails

```mermaid
flowchart TD
  S([start]) --> RC[remove cards<br/>owner decision]
  RC -->|ok| B[build and install<br/>on 3 devices]
  RC -. dies .-> AO{{ask the owner<br/>interrupt: retry or stop}}
  B -. build 1 or 2 dies .-> AO
  AO -->|retry| RC
  AO -->|retry| B
  AO -->|"stop (only choice after 2 tries)"| R
  B -->|rounds 1-2| QA[[6 hands-on testers<br/>Send, one per area]]
  QA --> QJ{qa join}
  QJ -. a tester died:<br/>fresh agent once .-> QA
  QJ --> V[[1 verifier per reported bug<br/>Send]]
  V --> VJ{verify join}
  VJ -. a verifier died:<br/>fresh agent once .-> V
  VJ --> FC[fix core<br/>engine, state, storage]
  FC -. dies:<br/>fresh agent once .-> FC
  FC --> FG[[fix per screen group<br/>Send, in parallel]]
  FG --> FJ{fix join}
  FJ -. a fixer died:<br/>fresh agent once .-> FG
  FJ --> NR[next round] --> B
  B -->|"round 3: final build (ok or died)"| R[report for the owner]
  L[(failure ledger<br/>one entry per failure,<br/>written by every error handler)] -.-> R
  R --> E([end])
  R -. dies .-> FB[fallback report<br/>written from the state]
  FB --> E

  classDef fail stroke:#c0392b,stroke-dasharray:4 3;
  classDef gate fill:#fff4d6,stroke:#b7791f;
  class AO gate;
  class L,FB fail;
```

Every agent node also has a `RetryPolicy`: a rate limit or an overloaded API is tried up to
3 times (2 retries) with backoff before it counts as a failure. The dashed edges run only after
that. Every failure, at any node, writes one ledger entry, and the report lists them all.

## As built: the real workflow script

```mermaid
flowchart TD
  S([start]) --> RC[remove cards]
  RC -->|ok or null| B[build and install]
  B -->|ok or null| QA[[6 testers]]
  QA -->|"null result: area contributes no bugs"| V[[1 verifier per bug]]
  V -->|"null verdict: counted as not real"| FC[fix core]
  FC -->|"null: groups still run"| FG[[fix per group]]
  FG -->|"null: filtered out"| NR[next round] --> B
  B -->|final build| R[report]
  R -->|"null: no report"| E([end])
```

`agent()` returns `null` when a subagent dies after the runtime's own retries. A dead tester
stays in the results as `result: null` and adds no bugs: a dead round-2 tester reaches the
report as `passed: null`, a dead round-1 tester leaves no trace in it. A dead verifier stays as
`verdict: null`, and its bug counts as not real. A dead core fixer leaves a bare `null` among
the fixes. Only dead screen-group fixers are filtered out (`.filter(Boolean)`). No step stops
the run or records why something is null.
