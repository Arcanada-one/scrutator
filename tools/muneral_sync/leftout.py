"""Tasks that are not copied into the search: by project, and by a word in the title.

The list is a file on the host, not part of this public repository: it names projects of closed spaces.
A missing, empty or malformed list ends the run before anything is read or sent."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

LIST_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class TaskHead:
    task_id: str
    project_id: str | None
    title: str


@dataclass(frozen=True)
class LeftOut:
    projects: frozenset[str]
    title_words: re.Pattern[str] | None

    def matches(self, head: TaskHead) -> bool:
        if head.project_id is not None and head.project_id in self.projects:
            return True
        return self.title_words is not None and self.title_words.search(head.title) is not None


def read_left_out(path: Path) -> LeftOut:
    value = json.loads(path.read_text())
    if not isinstance(value, dict) or value.get("schema_version") != LIST_SCHEMA_VERSION:
        raise ValueError("left-out list has unsupported schema")
    projects, words = value.get("projects"), value.get("title_words")
    if not isinstance(projects, list) or not projects or not isinstance(words, list):
        raise ValueError("left-out list needs projects and title_words")
    if any(not isinstance(word, str) or len(word.strip()) < 3 for word in words):
        raise ValueError("a title word of the left-out list is too short")
    # A space in a word also matches a hyphen, an underscore or nothing: "Two Words", "two-words", "TwoWords".
    parts = [r"[\s_-]*".join(re.escape(part) for part in word.split()) for word in words]
    pattern = re.compile(r"(?<![^\W_])(?:" + "|".join(parts) + r")(?![^\W_])", re.IGNORECASE) if parts else None
    return LeftOut(projects=frozenset(str(UUID(project)) for project in projects), title_words=pattern)
