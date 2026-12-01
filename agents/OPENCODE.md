# OpenCode Workflow

Official instructions documentation: https://opencode.ai/docs/instructions

OpenCode loads project `AGENTS.md` instructions. This repository uses root `AGENTS.md` as the canonical rule file. Do not create a second competing source of truth.

## Recommended session start

1. Launch OpenCode with the repository root as its workspace.
2. Confirm project instructions are loaded.
3. Read the mandatory documents listed in `AGENTS.md`.
4. Run `/init` only if the repository's AGENTS.md is missing or materially incomplete; do not overwrite this researched specification with a generic generated file.
5. Select a task from `TASKS.md` and implement only that task.
6. Use subagents for independent literature review or code review only when their outputs are independently verified. Do not parallelize conflicting file edits or experiment runs that share state.

## Recommended initial prompt

```text
Read AGENTS.md and the required project documents. Do not code yet. Inspect the worktree and report the first unblocked task in TASKS.md, the exact acceptance criteria, current environment constraints, and a minimal plan. Distinguish verified facts from assumptions. No fabricated sources, dataset IDs, results, or commands. Do not modify evaluation code, data permissions, or safety boundaries.
```

## Configuration note

OpenCode supports configuring extra instruction files in `opencode.jsonc`, but the repository root AGENTS.md is sufficient for the initial project. Add extra instructions only when a real need emerges and document the reason.
