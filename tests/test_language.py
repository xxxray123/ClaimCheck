"""Keep repository-authored text and API documentation in English."""

import re
from pathlib import Path

from app.main import app


def test_project_sources_use_english():
    root = Path(__file__).resolve().parents[1]
    authored = [
        p
        for p in root.iterdir()
        if p.suffix in {".md", ".toml", ".yml", ".yaml", ".example"}
        or p.name in {"Dockerfile", ".dockerignore", ".gitignore"}
    ]
    for folder in ("app", "scripts", "eval", "tests"):
        authored.extend(
            p
            for p in (root / folder).rglob("*")
            if p.is_file()
            and p.suffix in {".md", ".py", ".sql", ".json", ".txt"}
            and "results" not in p.parts
        )
    chinese = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002fa1f]")
    assert not [
        str(p.relative_to(root))
        for p in authored
        if chinese.search(p.read_text(encoding="utf-8"))
    ]
    assert not chinese.search(str(app.openapi()))
