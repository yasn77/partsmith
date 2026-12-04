"""Metadata parser and deterministic keyword/tag retriever for cadkit recipes."""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, Field

_DEFAULT_CATALOG_DIR = Path(__file__).resolve().parent / "catalog"


def _tokenize(text: str) -> set[str]:
    """Normalize text into lowercase alphanumeric tokens with basic plural singularization."""
    raw = re.findall(r"[a-z0-9]+", text.lower())
    tokens = set(raw)
    for tok in raw:
        if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us")):
            tokens.add(tok[:-1])
    return tokens


def _parse_recipe_file(path: Path) -> Recipe:
    """Load a catalog .py recipe and parse its top header metadata comments."""
    code = path.read_text(encoding="utf-8")
    title = ""
    tags: list[str] = []
    description = ""

    for line in code.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if not stripped.startswith("#"):
            break
        body = stripped[1:].strip()
        lower = body.lower()
        if lower.startswith("title:"):
            title = body.split(":", 1)[1].strip()
        elif lower.startswith("tags:"):
            raw_tags = body.split(":", 1)[1]
            tags = [t.strip().lower() for t in raw_tags.split(",") if t.strip()]
        elif lower.startswith("description:"):
            description = body.split(":", 1)[1].strip()

    if not title:
        title = path.stem.replace("_", " ").title()

    return Recipe(
        name=path.stem,
        title=title,
        tags=tags,
        description=description,
        path=str(path),
        code=code,
    )


class Recipe(BaseModel):
    """A validated parametric cadkit recipe from the local catalog."""

    name: str
    title: str
    tags: list[str] = Field(default_factory=list)
    description: str = ""
    path: str
    code: str


class RecipeRetriever:
    """Deterministic metadata-based retriever over local cadkit recipe files."""

    def __init__(self, catalog_dir: Path | None = None) -> None:
        self.catalog_dir = (catalog_dir or _DEFAULT_CATALOG_DIR).resolve()
        self._recipes = self._load_catalog()

    def _load_catalog(self) -> list[Recipe]:
        if not self.catalog_dir.is_dir():
            return []
        files = sorted(
            (p for p in self.catalog_dir.glob("*.py") if not p.name.startswith("_")),
            key=lambda p: p.stem,
        )
        return [_parse_recipe_file(p) for p in files]

    def list_recipes(self) -> list[Recipe]:
        """Return all loaded catalog recipes sorted by recipe stem name."""
        return list(self._recipes)

    def all_tags(self) -> list[str]:
        """Return sorted unique tags across all loaded recipes."""
        return sorted({tag for recipe in self._recipes for tag in recipe.tags})

    def retrieve(
        self,
        query: str,
        tags: list[str] | None = None,
        top_k: int = 2,
    ) -> list[Recipe]:
        """Rank recipes by exact tag matches (+3.0) and token overlap (+1.0), tie-broken by name."""
        if top_k <= 0 or not self._recipes:
            return []

        requested_tags = {t.strip().lower() for t in (tags or []) if t.strip()}
        query_tokens = _tokenize(query)

        scored: list[tuple[float, Recipe]] = []
        for recipe in self._recipes:
            recipe_tags = {t.lower() for t in recipe.tags}
            tag_score = 3.0 * len(requested_tags & recipe_tags)

            searchable = " ".join(
                [recipe.name, recipe.title, " ".join(recipe.tags), recipe.description]
            )
            recipe_tokens = _tokenize(searchable)
            token_score = 1.0 * len(query_tokens & recipe_tokens)

            scored.append((tag_score + token_score, recipe))

        scored.sort(key=lambda item: (-item[0], item[1].name))
        return [recipe for _, recipe in scored[:top_k]]
