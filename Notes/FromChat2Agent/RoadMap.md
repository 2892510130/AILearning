# From Chat to Frontier AI Agents (2026-11-27)

Chat = stateless single-turn. Agent = goal-driven loop: **think → act → observe → repeat**. Four added capabilities: **planning, tool use, memory, self-correction**.

---

## Frontier Areas

1. **Long-Term Memory** — persistent memory across sessions; encode-consolidate-retrieve cycles, graph+vector fusion, forgetting-vs-recall trade-offs.
2. **Multi-Agent Orchestration** — dynamic role negotiation, runtime-spawned sub-Agents, adaptive topologies.
3. **Agentic RAG** — Agent actively decomposes tasks, issues exploratory queries, iteratively refines evidence.
4. **Harness Engineering** — separate Prompt/Context/Harness; hard constraints, completion gates, error recovery, cost control. Capability = model + Harness.
5. **Safety & Bounded Autonomy** — tiered permissions, cross-Agent accountability, indirect prompt-injection defense.
6. **Recursive Self-Improvement** — autonomous post-training from feedback; self-evolution down to weights.
7. **Cloud-Edge Deployment** — split intelligence/persona/memory into independently placeable modules.

---

## Learning Path

### 1. LLM Foundations (1–2 wks)
- Tokens & context budget = hardest constraints.
- Prompt = control protocol, not chat phrasing; version it.
- Hand-write one raw API call in Python.
- ✅ Explain: Chat is stateless; Agent is stateful multi-step.

### 2. Hand-Craft the Agent Loop (2–3 wks)
- **No frameworks yet.**
- Function Calling + Pydantic schemas for tool args.
- Hand-write minimal ReAct: `Thought → Action → Observation`.
- ✅ Build a 3-step tool-using Agent; handle invalid tool names.

### 3. RAG & Knowledge Injection (1–2 wks)
- Classic pipeline: parse → chunk → embed → retrieve → inject → generate.
- Know failure modes: poor recall, chunk splits, context drowning.
- Let Agent decide *when/what* to retrieve (Agentic RAG entry).
- ✅ Diagnose a wrong answer: retrieval miss vs. ignored context.

### 4. Planning Patterns (1–2 wks)
- Three paradigms: ReAct, Plan-and-Execute, Reflection.
- Practice task decomposition into verifiable sub-steps.
- ✅ Design architecture for a multi-step task and justify it.

### 5. Memory (1–2 wks)
- Short-term: sliding window, summary compression, pinning.
- Long-term: vector store; write policy, recall timing, conflict resolution.
- ✅ Agent recalls turn-1 constraint after 3+ turns.

### 6. Engineering (2–3 wks)
- Go deep on **LangGraph** (explicit state graph). Framework = servant; architecture = master.
- Build Eval: step soundness, tool necessity, cost. Trace loops/hallucinations.
- Harness thinking: constraints, gates, recovery, budgets.
- ✅ Full fault post-mortem: where, why, what Harness constraint was missing.

### 7. Pick a Frontier Depth (ongoing)
- **Architecture**: multi-Agent orchestration, context isolation.
- **Knowledge**: Agentic RAG, multimodal, long-doc reasoning.
- **Safety**: bounded autonomy, injection defense, accountability.
- **Evolution**: memory optimization, autonomous improvement, RSI.

---

**TL;DR**: Dismantle stateless Chat → hand-craft the loop → add planning/memory/RAG → engineer for reliability → go deep on one frontier. Validate by *building or diagnosing*, not by reading.