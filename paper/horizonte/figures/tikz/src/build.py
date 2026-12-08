"""Gera en/<nome>.tex e pt/<nome>.tex a partir de src/<nome>.tex.in (geometria única, textos por idioma).
Uso: python3 build.py  (rodar de qualquer pasta)."""

import pathlib
import re

from strings import S

root = pathlib.Path(__file__).resolve().parent
out = root.parent
for name, langs in S.items():
    tpl = (root / f"{name}.tex.in").read_text()
    for lang, d in langs.items():
        miss = set(re.findall(r"@@(\w+)@@", tpl)) - set(d)
        assert not miss, (name, lang, miss)
        txt = re.sub(r"@@(\w+)@@", lambda m: d[m.group(1)], tpl)
        (out / lang / f"{name}.tex").write_text(
            f"% GERADO por src/build.py a partir de src/{name}.tex.in ({lang}). Edite o modelo e as strings, não este arquivo.\n"
            + txt
        )
