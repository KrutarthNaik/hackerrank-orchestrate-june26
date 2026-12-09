# Project Development Instructions

Authoritative specifications:
- [`../AGENTS.md`](../AGENTS.md) — onboarding, append-only conversation logging (`%USERPROFILE%\hackerrank_orchestrate\log.txt` / `$HOME/hackerrank_orchestrate/log.txt`), and submission contract (`code/main.py`, `code/evaluation/main.py`).
- [`../problem_statement.md`](../problem_statement.md) — task description, allowed values, I/O schemas, and operational analysis requirements.

## Project Objective
Build a lightweight, accurate, reproducible, and cost-efficient multimodal damage claim verification pipeline for `car`, `laptop`, and `package` claims (`dataset/claims.csv` -> `output.csv`, evaluated on `dataset/sample_claims.csv` via `code/evaluation/`).

## Development Rules
1. Implement only the current requested task.
2. Keep implementation files inside `code/` except necessary root-level Git configuration and required `output.csv`.
3. Reuse existing modules instead of rewriting working code.
4. Never repeatedly scan the entire repository or image dataset.
5. Read only files relevant to the current task.
6. Avoid unnecessary dependencies, abstractions, and architecture.
7. Do not build a frontend, web server, authentication, dashboard, or external database.
8. Do not use multiple coding agents unless essential.
9. Avoid lengthy planning, explanations, and repeated reviews.
10. Use small targeted patches and concise test execution.
11. Never hardcode sample or test predictions.
12. Never modify the original datasets.
13. Never expose or commit API keys, `.env` files, private logs, or credentials.
14. Do not run paid AI inference unless required by the current task and permitted by the configured request budget.
15. Treat `AGENTS.md` and `problem_statement.md` as the authoritative project requirements.

## GitHub Workflow (After Every Implementation)
- Run targeted tests.
- Inspect `git status` and `git diff --stat`.
- Stage all task-related source, test, and documentation files.
- Preserve unrelated user changes.
- Commit with a meaningful conventional commit message.
- Push to the verified GitHub remote (`https://github.com/KrutarthNaik/hackerrank-orchestrate-june26.git`) and current branch (`main`) — never push to upstream `interviewstreet/hackerrank-orchestrate-june26`.
- Verify that the remote contains the new commit.
- Never force push or reset existing work.
- If push fails, report the exact blocker without claiming success.
