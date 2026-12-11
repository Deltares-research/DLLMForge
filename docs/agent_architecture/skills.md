# Using the skills

Two [Agent Skills](https://agentskills.io) live in this repository under `.agents/skills/`:

| Skill | Use it to |
|---|---|
| `agent-architecture-design` | Walk through stages A–G and write a decision record. Two depths: *scoping* (go / no-go, for leads) and *full design* (for developers). |
| `agent-architecture-review` | Review an existing repository, design or decision record and get ranked findings. Needs the design skill installed next to it. |

## Install

Copy **both** skill folders into a location your agent reads.

| Agent | Project (one repository) | Personal (all projects) |
|---|---|---|
| GitHub Copilot (VS Code, CLI, app) | `.agents/skills/` or `.github/skills/` | `~/.copilot/skills/` or `~/.agents/skills/` |
| Claude Code | `.claude/skills/` | `~/.claude/skills/` |
| Other Agent Skills-compatible agents (e.g. Mistral Vibe, Codex) | see the agent's documentation | see the agent's documentation |

Supported locations change; check your agent's documentation if a skill doesn't appear.

Example (personal install for Copilot, PowerShell):

```powershell
git clone --depth 1 https://github.com/Deltares-research/DLLMForge $env:TEMP\dllmforge
Copy-Item -Recurse $env:TEMP\dllmforge\.agents\skills\agent-architecture-* $HOME\.copilot\skills\
```

## Example prompts

- "Should we build an AI assistant for our desktop application? I'm the product manager." (scoping)
- "Help me design the architecture for an agent that sets up model runs from a user's description."
- "Continue the architecture decision in docs/architecture/agent-architecture-decision.md; our
  prototype failed the evaluation on invalid outputs."
- "Review the agent architecture of this repository before we pilot it with users."

## Improve the skills

The skills and the reference pages are the same files: change them in `.agents/skills/` via a pull
request. Each skill has `evals/evals.json` with test prompts and assertions. Run them with and without
the skill before and after a change (for example with the
[skill-creator](https://github.com/anthropics/skills/tree/main/skills/skill-creator) process). New case
cards are welcome. Anonymise them, tag the evidence, and include "what the method would question".
