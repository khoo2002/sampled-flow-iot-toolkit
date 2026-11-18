"""Typography shared by the table generators: math minus for negative numbers and math-mode symbols in row labels."""
import re

BS = chr(92)
_NEG = re.compile(r"(?<![\w.$\-])-(?=\d)")


def typeset(text: str) -> str:
    """Return ``text`` with ASCII hyphen-minus before a digit replaced by a math minus; comment lines are left alone."""
    out = []
    for line in text.split("\n"):
        if not line.startswith("%"):
            line = _NEG.sub("$-$", line)
            line = line.replace("T" + BS + "_0.9", "$T_{0.9}$")
            line = re.sub(r"(^|& )T\* ", lambda m: m.group(1) + "$T^{*}$ ", line)
        out.append(line)
    return "\n".join(out)
