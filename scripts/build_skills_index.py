"""Build a searchable inventory of the skills installed in this Codex home.

Run from any directory: python scripts/build_skills_index.py
The output is documentation only; this script does not install or change skills.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from datetime import datetime
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
CODEX_HOME = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
OUTPUT = REPO_ROOT / "docs" / "SKILLS_INDEX.md"
CLAUDE_SKILLS_MANIFEST = Path(__file__).with_name("claude_skills_added.txt")
CLAUDE_SKILLS_ADDED = {
    line.strip()
    for line in CLAUDE_SKILLS_MANIFEST.read_text(encoding="utf-8").splitlines()
    if line.strip() and not line.startswith("#")
}

PROJECT_SKILLS = {
    "graphify": "Grafo consultable del código y su arquitectura",
    "archify": "Diagramas de arquitectura",
    "codebase-onboarding": "Mapa inicial de módulos y flujos; elegir copia ECC",
    "docker-patterns": "Entorno Docker y Compose; copia ECC",
    "data-quality-auditor": "Calidad de bibliotecas espectrales",
    "senior-data-scientist": "Diseño y validación de modelos",
    "python-testing": "Pruebas Python; copia ECC",
    "test-driven-development": "Pruebas para lógica nueva",
    "documentation-and-adrs": "Decisiones y documentación",
    "lemo-opuscar": "Producción audiovisual, si se necesita",
}

ADDY_SKILLS = {
    "accessibility-engineering", "api-and-interface-design",
    "browser-testing-with-devtools", "ci-cd-and-automation",
    "code-review-and-quality", "code-simplification",
    "constraint-driven-development", "context-engineering",
    "debugging-and-error-recovery", "deprecation-and-migration",
    "documentation-and-adrs", "doubt-driven-development",
    "frontend-ui-engineering", "git-workflow-and-versioning",
    "idea-refine", "incremental-implementation", "interview-me",
    "observability-and-instrumentation", "performance-optimization",
    "planning-and-task-breakdown", "security-and-hardening",
    "shipping-and-launch", "source-driven-development",
    "spec-driven-development", "test-driven-development",
    "using-agent-skills",
}
ARCHIFY_SKILLS = {
    "archify", "archify-pr", "archify-review", "archify-tuning",
    "simplify-codebase", "test-value",
}


def metadata(path: Path) -> tuple[str, str]:
    try:
        content = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return path.parent.name, ""
    if not content.startswith("---"):
        return path.parent.name, ""
    frontmatter = content.split("---", 2)[1]
    fields = {}
    for line in frontmatter.splitlines():
        match = re.match(r"^(name|description):\s*(.*)$", line)
        if match:
            fields[match.group(1)] = match.group(2).strip().strip("\"'")
    return fields.get("name") or path.parent.name, fields.get("description", "")


def origin(path: Path) -> str:
    relative = path.relative_to(CODEX_HOME).parts
    if relative[0] == "plugins":
        return f"plugin/{relative[2]}" if len(relative) > 2 else "plugin"
    name = path.parent.name
    if name in ADDY_SKILLS:
        return "addyosmani/agent-skills"
    if name in ARCHIFY_SKILLS:
        return "tt-a1i/archify"
    if name == "lemo-opuscar":
        return "lemomo-ai/lemo-opuscar"
    if name == "graphify":
        return "Graphify-Labs/graphify"
    if name in CLAUDE_SKILLS_ADDED:
        return "alirezarezvani/claude-skills"
    if ".system" in relative:
        return "Codex system"
    return "Codex local"


def escape(value: str) -> str:
    return value.replace("|", r"\|").replace("\n", " ")


def main() -> None:
    paths = sorted((CODEX_HOME / "skills").rglob("SKILL.md"))
    plugin_root = CODEX_HOME / "plugins" / "cache"
    if plugin_root.exists():
        for path in plugin_root.rglob("SKILL.md"):
            parts = path.relative_to(CODEX_HOME).parts
            # Only the plugin's active skills/ directory. Repos also ship
            # translations, examples and compatibility copies of these skills.
            if len(parts) == 8 and parts[5] == "skills":
                paths.append(path)
    paths = sorted(set(paths))
    rows = []
    for path in paths:
        name, description = metadata(path)
        rows.append((name, origin(path), description, path))
    rows.sort(key=lambda row: (
        row[0].casefold(), 0 if row[1] == "plugin/ecc" else 1,
        row[1], str(row[3]).casefold(),
    ))
    counts = Counter(row[1] for row in rows)

    lines = [
        "# Índice de skills de GeoCropAI",
        "",
        f"Generado: {datetime.now().astimezone().isoformat(timespec='seconds')}. "
        f"Entradas detectadas: **{len(rows)}**. Las instalaciones repetidas se conservan.",
        "",
        "Este inventario refleja los archivos presentes en este equipo; la disponibilidad "
        "de plugins puede variar entre sesiones. Para usar una skill, leer su `SKILL.md` completo.",
        "",
        "**Prioridad:** si ECC y otra fuente cubren el mismo propósito, usar primero la "
        "skill ECC. Las coincidencias exactas de nombre aparecen con ECC primero. "
        "No se borra ni reemplaza ninguna copia.",
        "",
        "Fuentes solicitadas: [ECC](https://github.com/affaan-m/ecc), "
        "[Graphify](https://github.com/Graphify-Labs/graphify), "
        "[Archify](https://github.com/tt-a1i/archify), "
        "[Agent Skills](https://github.com/addyosmani/agent-skills), "
        "[Lemo-Opuscar](https://github.com/lemomo-ai/lemo-opuscar), "
        "[Taste Skill](https://github.com/leonxlnx/taste-skill) y "
        "[Claude Skills](https://github.com/alirezarezvani/claude-skills).",
        "",
        "## Búsqueda rápida",
        "",
        "```powershell",
        "rg -n -i 'grafo|docker|espectral|pruebas' docs/SKILLS_INDEX.md",
        "python scripts/build_skills_index.py  # refrescar tras instalar o actualizar skills",
        "```",
        "",
        "## Recomendadas para este proyecto",
        "",
        "| Skill | Uso |",
        "| --- | --- |",
    ]
    installed = {row[0] for row in rows}
    for name, purpose in PROJECT_SKILLS.items():
        if name in installed:
            lines.append(f"| `{name}` | {purpose} |")
    lines.extend(["", "## Fuentes principales", "", "| Fuente | Entradas |", "| --- | ---: |"])
    for name, count in sorted(counts.items()):
        lines.append(f"| {escape(name)} | {count} |")
    lines.extend([
        "", "## Catálogo completo", "",
        "| Skill | Origen | Descripción breve | Archivo |",
        "| --- | --- | --- | --- |",
    ])
    for name, source, description, path in rows:
        brief = description[:160] + ("…" if len(description) > 160 else "")
        lines.append(
            f"| `{escape(name)}` | {escape(source)} | {escape(brief)} | `{path.as_posix()}` |"
        )
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{OUTPUT}: {len(rows)} skills")


if __name__ == "__main__":
    main()
