**[◀ Index](README.md)** · **[◀ Chapter 1](ch1-anatomy-of-an-agent.md)** · **Chapter 2 of 4** · **[Chapter 3 — Pregel and BSP ▶](ch3-pregel-and-bsp.md)**

# Chapter 2 · One Agent, Five Architectures: Bare Python → LangChain → Strands → LangGraph → CrewAI

**Continues from [Chapter 1](ch1-anatomy-of-an-agent.md), standalone-readable on its own.** Same running example — **TripSage**, a multi-agent travel-planning assistant — built five different ways, so the differences between frameworks show up as code and diagrams instead of adjectives.

---

## 0. How to use this doc

1. **Superstep** — one clean definition, grounded in the example (2 min)
2. **The scenario** — TripSage's full shape: subagents, tools, KB, KG, memory, skills (3 min)
3. **Durable vs. replayable** — recap, self-contained, tied to a real hazard in this scenario (3 min)
4. **What the orchestrator actually does** — a checklist true across all five builds (2 min)
5. **Five implementations** — same scenario, five architectures, five diagrams (15 min)
6. **Side-by-side comparison table + the one-line bet each framework is making** (3 min)

---

## 1. What is a superstep?

A **superstep** is one full "tick" of a graph-shaped scheduler: every node whose inputs just became ready runs — in parallel if there's more than one — then all their results are committed together, *before* the scheduler figures out what's ready next.

```mermaid
flowchart LR
    subgraph SS1["Superstep 1"]
        O1["Orchestrator runs\ndecides: fan out to Flight + Hotel"]
    end
    subgraph SS2["Superstep 2 (parallel)"]
        F["Flight Agent runs"]
        H["Hotel Agent runs"]
    end
    subgraph SS3["Superstep 3"]
        O2["Orchestrator runs again\nsees both results, routes to Budget Agent"]
    end
    SS1 --> SS2 --> SS3
```

One user turn ("plan my Tokyo trip") isn't one superstep — it's a *sequence* of them. Each superstep is a natural checkpoint boundary: the system can crash between superstep 2 and 3, reload the last committed state, and continue without re-running Flight or Hotel. That property — cheap, frequent, well-defined pause points — is the entire reason a "graph" scheduler exists; it has nothing to do with giving the agent the *ability* to loop (established separately: any harness that re-invokes a model after a tool call already has that).

---

## 2. The scenario: TripSage

> **User:** "Plan a 5-day trip to Tokyo for our team offsite next month, budget $2,500/person, book flights and hotel, and make sure it's compliant with our travel policy."

**Subagents (specialists):**
| Agent | Job | Tools it owns |
|---|---|---|
| Orchestrator | Decomposes the request, routes work, assembles the final answer | — |
| Flight Agent | Finds and books flights | `search_flights`, `book_flight` |
| Hotel Agent | Finds and books hotels | `search_hotels`, `book_hotel` |
| Itinerary Agent | Builds a day-by-day plan | `query_kg` (destinations ↔ attractions ↔ season) |
| Policy Agent | Checks the plan against company policy | `retrieve_policy` (RAG over policy/visa docs) |
| Budget Agent | Tracks running cost vs. the $2,500/person cap | `sum_costs`, reads/writes shared budget state |

**Shared resources every subagent draws from:**
- **Tools** — the flight/hotel search+booking APIs, currency conversion, calendar export
- **Knowledge base (KB)** — company travel policy PDF, visa requirement docs, retrieved via embedding search (RAG)
- **Knowledge graph (KG)** — Tokyo → neighborhoods → attractions → seasonal tags → traveler-preference edges, queried structurally (not free-text) by the Itinerary Agent
- **Memory** — short-term (this conversation), long-term (traveler prefs: aisle seat, dietary restriction; company policy tier; past-trip history)
- **Skills** — instruction files, e.g. `policy-check.md` ("always call the Policy Agent before finalizing any booking"), `expense-export.md` ("after booking, call Budget Agent + booking records to generate a compliant expense report")

![TripSage system topology: User request flows into an Orchestrator, which fans out to five specialist subagents (Flight, Hotel, Itinerary, Policy, Budget), all drawing on shared Tools, Knowledge Base, Knowledge Graph, Memory, and Skills.](figures/tripsage-topology.svg)

---

## 3. Durable vs. replayable — the concrete hazard in this scenario

TripSage gives durability a real stake: **if the process crashes right after `book_flight` succeeds but before the Orchestrator records that success, does the retry double-book (and double-charge) the flight?**

- **Durable** = surviving that crash without redoing the risky step. The system guarantees "this call happened exactly once and its result is locked in," even across a restart.
- **Replayable** (Temporal's mechanism) = recovery works by re-running your orchestration code from the top, but every call already recorded in an append-only **event log** is skipped — the code just reads back the old result instantly instead of re-executing. Only code *past* where the log ends actually runs for real. This is why the orchestration code has to be deterministic: same inputs must produce the same sequence of calls every time, or the replay could hand `book_flight`'s cached result to the wrong step.
- **Snapshot checkpointing** (LangGraph's and CrewAI Flow's mechanism) = recovery works differently: after each step, the *entire current state* gets written to a database as a literal snapshot. Crash recovery = reload the last snapshot, continue from there. Nothing gets re-executed, not even a fast skip-replay — the framework just trusts that the snapshot fully captures "where we are."

![Durability contrast: on the left, LangGraph/CrewAI Flow write a state snapshot to a DB after each step and resume by reloading the last snapshot; on the right, Temporal appends each step's result to an event-history log and resumes by replaying code from the top, skipping anything already logged. Both approaches guarantee book_flight never fires twice after a crash.](figures/durability-contrast.svg)

**In both models, `book_flight` never fires twice** — that's the whole point of "durable." They just get there differently: one by not re-executing code at all (trust the snapshot), the other by re-executing code but skipping anything already logged (trust the log).

---

## 4. What does "the orchestrator" actually do?

Same checklist, regardless of which of the five builds below you pick — only *who enforces it* changes:

| Responsibility | Bare Python | LangChain | Strands | LangGraph | CrewAI |
|---|---|---|---|---|---|
| Decompose request → subtasks | you write it | you write it | the model decides (model-driven) | you write it (or a supervisor node's model call) | the manager agent decides (Hierarchical process) |
| Route to the right subagent | your if/dispatch table | `RunnableBranch` / custom code | model picks the right "agent-as-tool" | conditional edge / `Command(goto=...)` | manager delegates task to crew member |
| Merge parallel writes | you write it | n/a (no native parallelism) | shared agent state | channel reducers | Flow state (sequential by default) |
| Enforce allowed transitions | convention only | convention only | convention only (model-driven trust) | **structural** — edge must exist | convention (task order) |
| Persist checkpoints | you write it | you write it | session manager (coarser-grained) | automatic, per superstep | `@persist` per Flow step |
| Pause for human approval | you write it | you write it | you write it | `interrupt_before=[...]` | Flow step boundary |
| Idempotent side effects (no double-booking) | you write it | you write it | you write it (tool-level idempotency key) | checkpoint + interrupt make it natural | checkpoint + Flow step make it natural |

---

## 5. Five implementations of TripSage

### 5.1 Bare Python — no framework

```python
state = load_state(trip_id) or {"messages": [user_msg], "budget_used": 0, "bookings": {}}

while True:
    response = llm.invoke(state["messages"])          # orchestrator "brain"
    state["messages"].append(response)
    save_state(trip_id, state)                         # you write persistence, by hand

    if response.intent == "done":
        break

    if response.intent == "search_flights":
        result = flight_agent(state)                   # just a function call
    elif response.intent == "check_policy":
        result = policy_agent(state)                   # just a function call
    elif response.intent == "book_flight":
        if state["bookings"].get("flight_confirmed"):   # you write idempotency, by hand
            result = "already booked, skipping"
        else:
            result = book_flight(state)
            state["bookings"]["flight_confirmed"] = True
    # ... one elif per subagent, forever

    state["messages"].append(result)
    save_state(trip_id, state)
```

```mermaid
flowchart TD
    U(["User request"]) --> L["Orchestrator while-loop\n(one big if/elif dispatch table)"]
    L --> F["flight_agent()"]
    L --> H["hotel_agent()"]
    L --> P["policy_agent()"]
    L --> B["budget_agent()"]
    F --> L
    H --> L
    P --> L
    B --> L
```

**What it is:** everything from Sections 3–4 hand-written. **Where it breaks:** works fine at this size; every new subagent is another `elif`, every idempotency check is another manual flag, and nobody can look at the code and see the *allowed* routing without reading every branch. No framework needed to prove it works — but it doesn't scale past a few people maintaining it.

### 5.2 LangChain — Runnables only, no LangGraph

```python
flight_chain = flight_prompt | llm.bind_tools([search_flights, book_flight]) | parser
policy_chain = policy_prompt | llm.bind_tools([retrieve_policy]) | parser
router = RunnableBranch(
    (lambda x: x["intent"] == "flight", flight_chain),
    (lambda x: x["intent"] == "policy", policy_chain),
    default_chain,
)
```

```mermaid
flowchart LR
    In["input"] --> Router["RunnableBranch"]
    Router -->|"intent=flight"| FlightChain["prompt | llm.bind_tools | parser"]
    Router -->|"intent=policy"| PolicyChain["prompt | llm.bind_tools | parser"]
    FlightChain --> Out["output"]
    PolicyChain --> Out
```

**What it is:** each subagent's *single call* is a clean `Runnable`; routing between them for one turn is a `RunnableBranch`. **Where it breaks:** a `Runnable` sequence has no cycle — it can't express "Flight Agent runs, Budget Agent flags overage, go *back* to Flight Agent." That's the same wall from earlier: LangChain alone can express one call or one branch, not an open-ended back-and-forth between five subagents. Production LangChain agents hit this and either hand-roll a `while` loop around their chains (the old `AgentExecutor` pattern) or reach for LangGraph — which is exactly why LangGraph exists as a separate library.

### 5.3 Strands — model-driven, minimal declared structure

```python
flight_agent = Agent(model=bedrock_model, system_prompt="You book flights...", tools=[search_flights, book_flight])
hotel_agent  = Agent(model=bedrock_model, system_prompt="You book hotels...", tools=[search_hotels, book_hotel])
policy_agent = Agent(model=bedrock_model, system_prompt="You check policy...", tools=[retrieve_policy])
budget_agent = Agent(model=bedrock_model, system_prompt="You track budget...", tools=[sum_costs])

orchestrator = Agent(
    model=bedrock_model,
    system_prompt="Plan trips. Delegate to specialists as needed, in any order, as many times as needed.",
    tools=[flight_agent, hotel_agent, policy_agent, budget_agent],   # agents-as-tools
)
orchestrator("Plan a 5-day Tokyo trip for our team offsite, budget $2500/person.")
```

```mermaid
flowchart TD
    Orc["Orchestrator agent\n(model decides what to call, and when)"] -->|"as a tool call"| F["Flight Agent"]
    Orc -->|"as a tool call"| H["Hotel Agent"]
    Orc -->|"as a tool call"| P["Policy Agent"]
    Orc -->|"as a tool call"| B["Budget Agent"]
    B -.->|"overage flagged\n→ orchestrator just calls Flight again"| Orc
```

**What it is:** "Agents-as-Tools" — each specialist is literally wrapped and handed to the Orchestrator's tool list. Going back to the Flight Agent after a budget overage isn't a graph edge — it's the Orchestrator model just choosing to call that tool again, same mechanism as any other tool call. If you want *guaranteed* structure instead of trusting the model, Strands also ships **Graph** (deterministic, LangGraph-like edges) and **Swarm** (subagents hand off to each other directly, no central orchestrator) patterns — opt-in, not the default. **Where it's different:** the philosophy is inverted from LangGraph's — Strands defaults to "trust the model's loop," and you add explicit structure only where you specifically don't want to trust it. **Durability:** session managers (File/S3, or Bedrock AgentCore in production) persist conversation history and long-term Agent State, but at a coarser grain than LangGraph's per-superstep snapshot — the double-booking guard has to be engineered at the `book_flight` tool itself (an idempotency key), not handed to you by a per-step checkpoint.

### 5.4 LangGraph — explicit graph, structural guarantees

```python
def route(state):
    if state["budget_over"]:
        return "orchestrator"          # Budget Agent can ONLY route back to orchestrator
    return "book"

graph = StateGraph(TripState)
graph.add_node("orchestrator", orchestrator_node)
graph.add_node("flight", flight_subgraph)     # a whole compiled subgraph, own internal loop
graph.add_node("hotel", hotel_subgraph)
graph.add_node("policy", policy_node)
graph.add_node("budget", budget_node)
graph.add_conditional_edges("budget", route, ["orchestrator", "book"])
compiled = graph.compile(checkpointer=postgres_saver, interrupt_before=["book_flight"])
```

```mermaid
flowchart TD
    O["Orchestrator node"] -->|"conditional edge"| Fl["Flight subgraph\n(own internal model↔tools loop)"]
    O -->|"conditional edge"| Ho["Hotel subgraph"]
    O -->|"conditional edge"| Po["Policy node"]
    Fl --> Bu["Budget node"]
    Ho --> Bu
    Bu -->|"over budget → ONLY this edge exists"| O
    Bu -->|"within budget"| Book["book_flight / book_hotel\n(interrupt_before: pause for human)"]
```

**What it is:** every legal handoff is a declared edge — Budget can route back to Orchestrator, structurally cannot route straight into `book_flight` itself, because no such edge was ever added. **Durability:** checkpoint after every superstep to Postgres; `interrupt_before=["book_flight"]` means the graph literally will not attempt the booking without a human unblocking it, and on crash-resume it reloads the last snapshot and sees whether `book_flight` already ran — no re-attempt, no double charge. Subgraphs (Flight, Hotel) checkpoint under their own namespace nested inside the parent's, so a crash mid-way through the Flight subgraph's own internal loop resumes *inside* that subgraph, not from the top of the whole trip.

### 5.5 CrewAI — role-based crew, wrapped in a deterministic Flow

```python
flight_agent = Agent(role="Flight Specialist", goal="Find and book the best flight", tools=[search_flights, book_flight])
hotel_agent  = Agent(role="Hotel Specialist", goal="Find and book the best hotel", tools=[search_hotels, book_hotel])
policy_agent = Agent(role="Policy Officer", goal="Ensure the trip complies with company policy", tools=[retrieve_policy])
budget_agent = Agent(role="Budget Analyst", goal="Keep the trip under $2500/person", tools=[sum_costs])

trip_crew = Crew(agents=[flight_agent, hotel_agent, policy_agent, budget_agent], process=Process.hierarchical)

class TripFlow(Flow):
    @start()
    def check_policy(self): ...
    @listen(check_policy)
    @persist()                      # snapshot to SQLite/Postgres after this step
    def run_planning_crew(self): return trip_crew.kickoff(...)
    @listen(run_planning_crew)
    def await_human_approval(self): ...
    @listen(await_human_approval)
    @persist()
    def book(self): ...
```

```mermaid
flowchart TD
    subgraph Flow["TripFlow — deterministic steps, @persist checkpointed"]
        C1["check_policy"] --> C2["run_planning_crew"]
        C2 --> C3["await_human_approval"]
        C3 --> C4["book"]
    end
    subgraph Crew["Trip Planning Crew — inside run_planning_crew"]
        Mgr["Manager agent (hierarchical process)"] --> Fl2["Flight Specialist"]
        Mgr --> Ho2["Hotel Specialist"]
        Mgr --> Po2["Policy Officer"]
        Mgr --> Bu2["Budget Analyst"]
    end
    C2 -.contains.-> Crew
```

**What it is:** almost exactly the chain/graph split from earlier, restated in CrewAI's own vocabulary — the **Crew** (role-playing agents, `Process.hierarchical` for a manager to delegate) is the free-form collaboration; the **Flow** wrapped around it is the deterministic, checkpointed, human-approvable backbone. **Durability:** `@persist` snapshots Flow state to SQLite (swap for Postgres in production) after each decorated step — mechanically the same "snapshot after a step" model as LangGraph's checkpointer, not Temporal's replay log. **Where it's rougher:** the free-form Crew step itself has no internal checkpointing — if the manager agent crashes mid-delegation *inside* `run_planning_crew`, that whole step re-runs from its start on resume (no subgraph-style nested checkpoint the way LangGraph has); only the Flow-level boundaries are durable.

---

## 6. Side by side

| | Bare Python | LangChain | Strands | LangGraph | CrewAI |
|---|---|---|---|---|---|
| **Control-flow philosophy** | whatever you wrote | sequence/branch, no cycles | model-driven by default | developer declares the graph | role/team metaphor, manager delegates |
| **Multi-agent primitive** | function calls | none native (bolt on `AgentExecutor`) | agents-as-tools / swarm / graph | nodes + conditional edges + subgraphs | crew (roles) + flow (steps) |
| **Native cycles?** | yes (it's just code) | no | yes (model decides to re-call) | yes (Pregel/BSP) | crew: yes (agent loop); flow: no (deterministic steps) |
| **Durability grain** | whatever you build | whatever you build | session-level (coarser) | per-superstep, incl. nested subgraphs | per-Flow-step (`@persist`) |
| **Structural safety (can X call Y?)** | convention only | convention only | convention (model-trusted) | enforced by graph edges | convention (task order) |
| **Best fit** | prototypes, tiny scope | the "one call" building block inside anything else | teams that want minimal orchestration code, AWS-native deploy | teams that want explicit, auditable, interruptible control flow | teams that think in roles/teams and want fast setup |

**The one-line bet each one is making:** Bare Python bets you'll hand-roll it correctly forever. LangChain bets the hard part is making one call clean, not the loop. Strands bets the model is trustworthy enough that most orchestration code is waste. LangGraph bets that explicit, inspectable, checkpointable structure is worth the extra declaration. CrewAI bets that a human-team metaphor gets people to a working multi-agent system fastest — and, tellingly, still reaches for graph-shaped machinery (Flows) the moment production requirements show up.

---

## Sources

- [Building LangGraph: Designing an Agent Runtime from first principles](https://www.langchain.com/blog/building-langgraph)
- [LangGraph — Subgraphs](https://docs.langchain.com/oss/python/langgraph/use-subgraphs) · [Checkpointing architecture](https://deepwiki.com/langchain-ai/langgraph/4.1-checkpointing)
- [Strands Agents — Multi-agent patterns](https://strandsagents.com/docs/user-guide/concepts/multi-agent/multi-agent-patterns/) · [Agents as Tools](https://strandsagents.com/docs/user-guide/concepts/multi-agent/agents-as-tools/) · [Strands and the model-driven approach](https://aws.amazon.com/blogs/opensource/strands-agents-and-the-model-driven-approach/)
- [CrewAI — Production architecture](https://docs.crewai.com/en/concepts/production-architecture) (Flows, `@persist`, `Process.hierarchical`)
- [Temporal — Of course you can build dynamic AI agents with Temporal](https://temporal.io/blog/of-course-you-can-build-dynamic-ai-agents-with-temporal)
- [Architectural Design Decisions in AI Agent Harnesses (arXiv 2604.18071)](https://arxiv.org/html/2604.18071)

---

**[◀ Index](README.md)** · **[◀ Chapter 1](ch1-anatomy-of-an-agent.md)** · **Chapter 2 of 4** · **[Chapter 3 — Pregel and BSP ▶](ch3-pregel-and-bsp.md)**
