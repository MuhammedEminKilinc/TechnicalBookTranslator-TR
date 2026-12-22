"""Jinja2 çeviri prompt şablonları.

Kullanıcı kuralı: şablonlarda yalnızca olumlu, net kurallar; yasaklı/olumsuz İngilizce örnek
kelime verilmez (8B modeller örneği tersine kopyalıyor). `tests/unit/test_translation.py`
şablonları olumsuz kalıplara karşı denetler.
"""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

PROMPT_DIR = Path(__file__).parent
TEMPLATE_NAMES = ("system.j2", "translate.j2", "repair.j2", "judge.j2")

_env = Environment(loader=FileSystemLoader(PROMPT_DIR), undefined=StrictUndefined,
                   keep_trailing_newline=False, autoescape=False)


def render(name: str, **kw: object) -> str:
    return _env.get_template(name).render(**kw).strip()


__all__ = ["PROMPT_DIR", "TEMPLATE_NAMES", "render"]
