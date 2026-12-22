## Skill discovery

- For nontrivial tasks, search `docs/SKILLS_INDEX.md` for the task domain and deliverable, then read the complete instructions only for the best-fitting skills.
- If the index is absent or skills were installed/updated since its timestamp, refresh it with `python scripts/build_skills_index.py`.
- When ECC and another skill have the same name or purpose, use the ECC skill first. Treat repeated names as separate installations; never overwrite one to resolve a duplicate.
- The active Obsidian context vault is `../GeoCrop_Boveda/`, starting at `00 - Inicio GeoCropAI.md`. Keep decisions and dated findings there after significant project work.

--- project-doc ---

## graphify

This project has an AST code graph at `graphify-out/graph.json` with cross-file relationships. The current graph was built without community clustering; documentation context lives in `../GeoCrop_Boveda/`.

When the user types `/graphify`, use the installed graphify skill or instructions before doing anything else.

Rules:
- When graphify-out/graph.json exists, run `graphify query "<question>"` before your first grep, search or source-file read for a codebase question, and put this rule in every subagent prompt that explores code. Read raw files only for lines the graph or an earlier read already located. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- Dirty graphify-out/ files are expected after hooks or incremental updates; dirty graph files are not a reason to skip graphify. Only skip graphify if the task is about stale or incorrect graph output, or the user explicitly says not to use it.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
- A committed graphify-out/graph.json is rewritten whole on every build, so a large diff to it in a pull request is expected. Do not flag it as churn or suggest skipping the graph rebuild or its hooks.
