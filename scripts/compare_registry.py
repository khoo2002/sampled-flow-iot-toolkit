#!/usr/bin/env python3
r"""Old versus new registry values (D-IoT before and after the duplicate removal), side by side.

Usage: python scripts/compare_registry.py <git revision of the old numbers.tex> [prefix ...]
Reads the old paper/generated/numbers.tex from git, the new one from the working tree; prints a markdown table of every key
that starts with one of the prefixes (default: diot.) and exists in both, with old, new and the change.
"""
import re
import subprocess
import sys

PAT = re.compile(r"\\detokenize\{([^}]*)\}\\endcsname\{([^}]*)\}")


def parse(text: str) -> dict[str, str]:
    return {k: v for k, v in PAT.findall(text)}


def main() -> int:
    rev = sys.argv[1]
    prefixes = tuple(sys.argv[2:]) or ("diot.",)
    old = parse(subprocess.run(["git", "show", f"{rev}:paper/generated/numbers.tex"], capture_output=True, text=True, check=True).stdout)
    new = parse(open("paper/generated/numbers.tex", encoding="utf-8").read())
    print("| key | old | new | change |\n|---|---:|---:|---:|")
    for k in sorted(new):
        if not k.startswith(prefixes) or k not in old:
            continue
        try:
            d = f"{float(new[k]) - float(old[k]):+.3f}"
        except ValueError:
            d = ""
        print(f"| {k} | {old[k]} | {new[k]} | {d} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
