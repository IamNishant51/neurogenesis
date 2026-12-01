# Antigravity CLI Workflow

Official rule discovery documentation:
- Rules: https://antigravity.google/docs/rules/
- Prompting and instructions: https://antigravity.google/docs/learn/prompting
- CLI best practices: https://antigravity.google/docs/cli/best-practices

Antigravity CLI supports workspace `AGENTS.md`, `GEMINI.md` and `.agents/rules/*.md`. The repository root `AGENTS.md` is the canonical source of truth. `GEMINI.md` points to it. Do not create contradictory instructions in global settings.

## Recommended session start

1. Start Antigravity CLI from the repository root so workspace rules are discovered.
2. Confirm it has loaded `AGENTS.md`/`GEMINI.md`.
3. Ask it to read `TASKS.md` and identify the first unblocked task.
4. Require a plan and list of files before implementation.
5. Keep permission mode review-oriented; do not grant blanket host/network access to generated code.
6. Work on one task per session when possible.

## Recommended initial prompt

```text
You are working in the NeuroGenesis research repository. Read AGENTS.md and every mandatory document it lists. Do not write code yet. Inspect the repository, identify the first unblocked task in TASKS.md, summarize the scientific objective and non-goals, list assumptions and unresolved questions, and propose a minimal implementation plan with acceptance tests. Do not invent datasets, results, citations, APIs or claims. Wait for the task-specific instruction before implementing.
```

For implementation, include the exact task ID and acceptance criteria. Require tests and evidence. Antigravity's own sandbox settings must be configured by the operator; these Markdown instructions are not a replacement for OS/container isolation.
