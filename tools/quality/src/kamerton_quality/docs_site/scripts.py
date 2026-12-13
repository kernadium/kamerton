"""Which classic scripts each page loads, and the bundled files themselves.

Every page loads, in order: its data scripts, the figure library when a figure needs it, its own
bundle (figures and labs, registered by name) and the shared shell bundle, which mounts them. A
figure names the data it needs as a literal ctx.data('name') call; the build adds that data.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from .bundle import bundle, checksum_name, data_script

_FIGURE = re.compile(
    r'class="figure-stage"[^>]*data-figure="([a-z0-9-]+)"|data-figure="([a-z0-9-]+)"[^>]*class="figure-stage"'
)
_FIGURE_DATA = re.compile(r"ctx\.data\('([A-Za-z0-9._-]+)'\)")
_LAB_FAMILY = re.compile(r'data-lab="[a-z0-9-]+" data-family="([a-z]+)"')
_LAB_DATA = {
    "inventory": ("declarations.json", "search"),
    "trace": ("reference-examples.json",),
    "random": ("reference-examples.json",),
}
_NN_DATA = "figures/nn-data.js"
_SHELL = "site.mjs"
_LABS = "labs/index.mjs"


@dataclass
class ScriptPlan:
    """The built script files, and each page's script list."""

    sources: dict[str, str]
    data: Mapping[str, object]
    d3_script: str
    anime_script: str = ""
    files: dict[str, bytes] = field(default_factory=dict)
    shell_script: str = ""

    def _publish(self, folder: str, stem: str, text: str) -> str:
        payload = text.encode()
        name = f"assets/{folder}{checksum_name(stem, payload, '.js')}"
        self.files[name] = payload
        return name

    def data_file(self, name: str) -> str:
        if name not in self.data:
            raise ValueError("a page needs data the build does not provide: " + name)
        return self._publish(
            "data/", re.sub(r"[^a-z0-9-]", "-", name), data_script(name, self.data[name])
        )

    def shell(self) -> str:
        if not self.shell_script:
            tail = f"__import({json.dumps(_SHELL)});"
            self.shell_script = self._publish("", "site", bundle(self.sources, (_SHELL,), tail))
        return self.shell_script

    def page_scripts(self, body: str) -> list[str]:
        figures = sorted({first or second for first, second in _FIGURE.findall(body)})
        families = sorted(set(_LAB_FAMILY.findall(body)))
        entries = [f"figures/{name}.js" for name in figures] + ([_LABS] if families else [])
        data_names = ["glossary", "code-catalog"]
        data_names += [name for family in families for name in _LAB_DATA.get(family, ())]
        scripts: list[str] = []
        if entries:
            tail = "".join(
                f"window.KAMERTON.figures[{json.dumps(name)}] = "
                f"__mount({json.dumps(f'figures/{name}.js')});\n"
                for name in figures
            ) + (
                f"window.KAMERTON.labs = __import({json.dumps(_LABS)}).mountLabs;\n"
                if families
                else ""
            )
            mount = (
                "function __mount(key) { const m = __import(key); return m.default || m.mount; }\n"
            )
            text = bundle(self.sources, entries, mount + tail)
            if f'__define("{_NN_DATA}"' in text:
                data_names.append("nn")
            data_names += _FIGURE_DATA.findall(text)
            if "d3." in text:
                scripts.append(self.d3_script)
            if self.anime_script and ("globalThis.anime" in text or "window.anime" in text):
                scripts.append(self.anime_script)
            scripts.append(self._publish("", "page", text))
        data_files = [self.data_file(name) for name in dict.fromkeys(data_names)]
        return [*data_files, *scripts, self.shell()]


def module_sources(source: Path) -> dict[str, str]:
    """Every ES module below assets/, by its path from there."""
    assets = source / "assets"
    return {
        path.relative_to(assets).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted((*assets.rglob("*.mjs"), *assets.rglob("*.js")))
        if path.name != "init.js"
    }
