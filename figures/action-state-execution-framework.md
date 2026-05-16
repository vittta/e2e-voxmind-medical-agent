# Action-State Execution Framework

Simple paper-facing architecture diagram.

```mermaid
flowchart LR
    user["User speech"]
    model["Model chooses action"]
    verifier["Safety check"]
    memory["Confirmation memory"]
    executor["Tool execution"]
    metrics["Final execution check"]

    user --> model
    model --> verifier
    verifier --> memory
    memory --> executor
    executor --> metrics

    verifier -. blocks unsafe or inconsistent actions .-> model
    memory -. stores, commits, or clears waiting action .-> executor
    metrics -. checks action, tool, details, and state .-> model
```

