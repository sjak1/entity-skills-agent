"""Markdown Skill Loader & Registry.

Each skill is defined in a Markdown file with YAML frontmatter:
- Frontmatter (machine-readable): name, version, description, allowed_tools, examples
- Body (prompt + human-readable spec): Instructions, Edge Cases, Acceptance Criteria

The `## Acceptance Criteria` bullets are parsed programmatically so DeepEval (GEval)
evaluates live LLM answers directly against each skill's written criteria.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from app.schemas import SkillSummary

FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.DOTALL)
ACCEPTANCE_SECTION_RE = re.compile(
    r"^##\s+Acceptance Criteria\s*\n(.*?)(?=^##\s+|\Z)",
    re.MULTILINE | re.DOTALL,
)


@dataclass(frozen=True)
class SkillDefinition:
    """In-memory representation of a parsed Markdown skill file."""

    name: str
    version: str
    description: str
    allowed_tools: tuple[str, ...]
    examples: tuple[str, ...]
    body: str
    acceptance_criteria: tuple[str, ...]
    source_file: str

    def to_summary(self) -> SkillSummary:
        return SkillSummary(
            name=self.name,
            description=self.description,
            version=self.version,
            allowed_tools=list(self.allowed_tools),
            examples=list(self.examples),
            acceptance_criteria=list(self.acceptance_criteria),
            source_file=self.source_file,
        )


def parse_skill_markdown(content: str, source_file: str = "<memory>") -> SkillDefinition:
    """Parse a Markdown file with YAML frontmatter into a SkillDefinition."""
    match = FRONTMATTER_RE.match(content.strip())
    if not match:
        raise ValueError(f"Skill file '{source_file}' is missing valid YAML frontmatter.")

    raw_meta, body = match.group(1), match.group(2).strip()
    meta = yaml.safe_load(raw_meta) or {}
    if not isinstance(meta, dict):
        raise ValueError(f"Skill frontmatter in '{source_file}' must be a YAML mapping.")

    name = str(meta.get("name", "")).strip()
    description = str(meta.get("description", "")).strip()
    version = str(meta.get("version", "1.0")).strip()
    allowed_tools = tuple(
        str(t).strip() for t in (meta.get("allowed_tools") or []) if str(t).strip()
    )
    examples = tuple(str(e).strip() for e in (meta.get("examples") or []) if str(e).strip())

    if not name or not description:
        raise ValueError(f"Skill '{source_file}' must define non-empty 'name' and 'description'.")
    if not allowed_tools:
        raise ValueError(
            f"Skill '{name}' in '{source_file}' must declare at least one allowed tool."
        )

    criteria: list[str] = []
    section_match = ACCEPTANCE_SECTION_RE.search(body)
    if section_match:
        for line in section_match.group(1).splitlines():
            stripped = line.strip()
            if stripped.startswith(("- ", "* ")):
                criteria.append(stripped[2:].strip())

    return SkillDefinition(
        name=name,
        version=version,
        description=description,
        allowed_tools=allowed_tools,
        examples=examples,
        body=body,
        acceptance_criteria=tuple(criteria),
        source_file=source_file,
    )


class SkillRegistry:
    """Loads and serves all Markdown skills from a directory."""

    def __init__(self, skills_dir: Path) -> None:
        self.skills_dir = skills_dir
        self._skills: dict[str, SkillDefinition] = {}

    def load_all(self) -> dict[str, SkillDefinition]:
        if not self.skills_dir.exists():
            raise FileNotFoundError(f"Skills directory not found: {self.skills_dir}")

        loaded: dict[str, SkillDefinition] = {}
        for md_file in sorted(self.skills_dir.glob("*.md")):
            skill = parse_skill_markdown(
                md_file.read_text(encoding="utf-8"),
                source_file=md_file.name,
            )
            if skill.name in loaded:
                raise ValueError(f"Duplicate skill name '{skill.name}' found in {md_file.name}.")
            loaded[skill.name] = skill

        if not loaded:
            raise ValueError(f"No Markdown skill files found in {self.skills_dir}.")

        self._skills = loaded
        return dict(self._skills)

    def get(self, name: str) -> SkillDefinition | None:
        return self._skills.get(name)

    def list_skills(self) -> list[SkillDefinition]:
        return list(self._skills.values())

    def skill_names(self) -> list[str]:
        return list(self._skills.keys())

    def render_router_catalog(self) -> str:
        """Compact frontmatter-only catalog for Stage-1 progressive-disclosure routing."""
        blocks: list[str] = []
        for skill in self._skills.values():
            examples_text = "\n".join(f"    - {ex}" for ex in skill.examples)
            blocks.append(
                f"- skill_name: {skill.name}\n"
                f"  description: {skill.description}\n"
                f"  examples:\n{examples_text}"
            )
        return "\n".join(blocks)
