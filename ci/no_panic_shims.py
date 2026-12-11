#!/usr/bin/env python3
"""Link the no-panic shims in release, run them, and find each in the binary.

Run with `python3 ci/no_panic_shims.py` from `.github/workflows/ci.yml`'s
`no-panic` job, once per LTO shape: the job sets `CARGO_PROFILE_RELEASE_LTO`
for the fat one. `--selftest` proves the symbol reading bites, with no build.

# What the link proves, and what this adds

`no-panic-shims/` wraps each `*_with` scan in a `#[no_panic]` shim. A shim that
keeps a panic edge after optimization refers to a symbol nothing defines, so
the release build fails to LINK and the error names the shim. A clean link is
therefore evidence about every shim the linker was handed, and about nothing
else. A shim the linker never saw -- never called, its call folded to a
constant, its body deleted as dead -- passes with an empty proof, and a green
build does not say so.

So this asks the artifact rather than the source:

1. It builds the binary and takes its path from cargo's own report.
2. It asks the binary which shims it declares (`--list`). The macro that
   defines the shims writes that list, so no shim is defined and not listed.
3. It runs the binary, which calls every shim at several tiers and fails if
   any tier answers differently from the scalar tier.
4. It reads the binary's symbol table with `nm`, and requires for each listed
   shim a defined function whose mangled path is exactly
   `no_panic_shims::<shim>`. A name alone is not enough: an undefined entry, a
   data entry or another crate's item can spell it.

The must-fail half, the `lie` feature, runs from the workflow through
`ci/must_fail.sh`, which requires the link to fail naming `shim_lie`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys

PACKAGE = "no-panic-shims"
CRATE = "no_panic_shims"

# `_ZN` <crate> <shim> `17h` <hash> `E`: the legacy mangling of a function at the
# crate root, each name preceded by its length.
LEGACY_PREFIX = f"_ZN{len(CRATE)}{CRATE}"
LEGACY_HASH = re.compile(r"17h[0-9a-f]{16}E")

# `_RNvC` [disambiguator] <crate> <shim>: the v0 mangling of the same.
V0_PREFIX = re.compile(rf"_RNvC(?:s[0-9A-Za-z]*_)?{len(CRATE)}{CRATE}")

LENGTH = re.compile(r"[1-9][0-9]*")

# `nm` type letters of a symbol defined in a text section: a function's code.
FUNCTION_TYPES = {"T", "t"}


def die(message: str) -> None:
    print(f"\n**no-panic shim check failed:** {message}\n")
    sys.exit(1)


def identifier(text: str, at: int) -> tuple[str, int] | None:
    """The length-prefixed identifier at `at`, and the index after it."""
    match = LENGTH.match(text, at)
    if match is None:
        return None
    end = match.end() + int(match.group())
    if end > len(text):
        return None
    return text[match.end() : end], end


def shim_of(symbol: str) -> str | None:
    """`<name>` when `symbol` is the function `no_panic_shims::<name>`."""
    # Mach-O puts one more `_` in front of every symbol.
    if symbol.startswith(("__ZN", "__RN")):
        symbol = symbol[1:]
    # LLVM may append a suffix after a dot, such as the `.llvm.<n>` ThinLTO
    # gives a local function it promotes. Neither mangling uses a dot.
    symbol = symbol.split(".", 1)[0]
    if symbol.startswith(LEGACY_PREFIX):
        parsed = identifier(symbol, len(LEGACY_PREFIX))
        if parsed is not None and LEGACY_HASH.fullmatch(symbol, parsed[1]):
            return parsed[0]
        return None
    prefix = V0_PREFIX.match(symbol)
    if prefix is not None:
        parsed = identifier(symbol, prefix.end())
        if parsed is not None and parsed[1] == len(symbol):
            return parsed[0]
    return None


def defined_shims(nm_output: str) -> tuple[set[str], int]:
    """The shims `nm --defined-only --format=posix` lists as functions, and how
    many defined symbols it listed in all."""
    shims: set[str] = set()
    symbols = 0
    for line in nm_output.splitlines():
        fields = line.split()
        if len(fields) < 2:
            continue
        symbols += 1
        name, kind = fields[0], fields[1]
        if kind in FUNCTION_TYPES:
            shim = shim_of(name)
            if shim is not None:
                shims.add(shim)
    return shims, symbols


def missing_shims(declared: list[str], nm_output: str) -> tuple[list[str], int]:
    """The declared shims that are not defined functions, and the symbol count."""
    defined, symbols = defined_shims(nm_output)
    return [shim for shim in declared if shim not in defined], symbols


def build() -> str:
    """Builds the shims in release and returns the path cargo reports."""
    command = [
        "cargo",
        "build",
        "--release",
        "-p",
        PACKAGE,
        "--message-format=json-render-diagnostics",
    ]
    # Diagnostics go to stderr, rendered, and so to the job log; the JSON on
    # stdout names the artifact.
    proc = subprocess.run(command, stdout=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        die(
            f"`{' '.join(command)}` failed. A shim that kept a panic edge is "
            "named in the link error above, as `ERROR[no-panic]: detected panic "
            "in function` and the shim's name."
        )
    executables = []
    for line in proc.stdout.splitlines():
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if (
            message.get("reason") == "compiler-artifact"
            and message.get("target", {}).get("name") == PACKAGE
            and message.get("executable")
        ):
            executables.append(message["executable"])
    if len(executables) != 1:
        die(
            f"cargo reported {len(executables)} executables for `{PACKAGE}`, not "
            "1, so there is no one binary whose symbols to read."
        )
    return executables[0]


def run(command: list[str]) -> str:
    proc = subprocess.run(command, capture_output=True, text=True)
    if proc.returncode != 0:
        die(f"`{' '.join(command)}` exited {proc.returncode}:\n\n{proc.stdout}{proc.stderr}")
    return proc.stdout


def check() -> int:
    lto = os.environ.get("CARGO_PROFILE_RELEASE_LTO") or "the release profile's own"
    exe = build()

    declared = run([exe, "--list"]).split()
    if not declared:
        die(f"`{exe} --list` printed no shim, so there is nothing to look for.")
    repeated = sorted({shim for shim in declared if declared.count(shim) > 1})
    if repeated:
        die(f"`{exe} --list` names {', '.join(repeated)} more than once.")

    print(run([exe]), end="")

    nm = shutil.which("nm")
    if nm is None:
        die("no `nm` on PATH, so the symbol table cannot be read.")
    missing, symbols = missing_shims(
        declared, run([nm, "--defined-only", "--format=posix", exe])
    )
    if symbols == 0:
        die(f"`nm` read no defined symbol in `{exe}`: is the binary stripped?")
    if missing:
        die(
            f"{len(missing)} of {len(declared)} shims are not defined functions in "
            f"`{exe}`, so the link proved nothing about them: "
            + ", ".join(f"`{shim}`" for shim in missing)
            + ". A shim the linker never saw passes with an empty proof: check "
            "that it is called, through `black_box`, and still `#[inline(never)]`."
        )
    print(
        f"{len(declared)} shims declared, and all {len(declared)} are defined "
        f"functions in `{exe}` ({symbols} defined symbols read; LTO: {lto})"
    )
    return 0


def legacy(name: str) -> str:
    return f"{LEGACY_PREFIX}{len(name)}{name}17h0123456789abcdefE"


def v0(name: str) -> str:
    return f"_RNvCs1a2B3c_{len(CRATE)}{CRATE}{len(name)}{name}"


def selftest() -> int:
    """Hold `shim_of` and `missing_shims` to symbols written by hand."""
    cases: list[tuple[str, str, str | None]] = [
        ("legacy", legacy("shim_skip_until_u8"), "shim_skip_until_u8"),
        ("v0", v0("shim_skip_until_u8"), "shim_skip_until_u8"),
        ("v0 without a disambiguator",
         f"_RNvC{len(CRATE)}{CRATE}9shim_lie2", "shim_lie2"),
        ("legacy, as Mach-O spells it", "_" + legacy("shim_find_last_slice"),
         "shim_find_last_slice"),
        ("legacy, promoted by ThinLTO", legacy("shim_skip_alpha") + ".llvm.1234567",
         "shim_skip_alpha"),
        ("v0, with a suffix", v0("shim_skip_ascii") + ".cold", "shim_skip_ascii"),
        ("a closure inside a shim",
         f"{LEGACY_PREFIX}6shim_a28_$u7b$$u7b$closure$u7d$$u7d$17h0123456789abcdefE",
         None),
        ("a shim's own `__NoPanic` guard",
         f"{LEGACY_PREFIX}6shim_a9__NoPanic17h0123456789abcdefE", None),
        ("another crate's item of the same name",
         "_ZN7memspan18shim_skip_until_u817h0123456789abcdefE", None),
        ("a crate whose name only starts the same",
         "_ZN15no_panic_shims218shim_skip_until_u817h0123456789abcdefE", None),
        ("a length running past the end", f"{LEGACY_PREFIX}99shim_a", None),
        ("legacy without its hash", f"{LEGACY_PREFIX}6shim_a", None),
        ("v0 with bytes after the name", v0("shim_a") + "B3_", None),
        ("not a Rust symbol", "memcpy", None),
    ]
    failures = []
    for label, symbol, want in cases:
        got = shim_of(symbol)
        if got != want:
            failures.append(f"{label}: `{symbol}` read as {got!r}, wanted {want!r}")
        else:
            print(f"  reads   {label}")

    declared = ["shim_a", "shim_b", "shim_c"]
    nm_cases: list[tuple[str, str, list[str]]] = [
        ("every shim a defined function",
         f"{legacy('shim_a')} T 1000 10\n{v0('shim_b')} t 1010 10\n"
         f"{legacy('shim_c')}.llvm.9 t 1020 10\n", []),
        ("a shim the binary only refers to",
         f"{legacy('shim_a')} T 1000 10\n{legacy('shim_b')} U\n"
         f"{legacy('shim_c')} T 1020 10\n", ["shim_b"]),
        ("a shim's name on a data symbol",
         f"{legacy('shim_a')} T 1000 10\n{legacy('shim_b')} D 2000 8\n"
         f"{legacy('shim_c')} t 1020 10\n", ["shim_b"]),
        ("a shim deleted as dead", f"{legacy('shim_a')} T 1000 10\n",
         ["shim_b", "shim_c"]),
        ("an empty table", "", ["shim_a", "shim_b", "shim_c"]),
    ]
    for label, output, want in nm_cases:
        got, _ = missing_shims(declared, output)
        if got != want:
            failures.append(f"{label}: missing {got}, wanted {want}")
        else:
            print(f"  finds   {label}")

    if failures:
        print(f"\n{len(failures)} selftest case(s) wrong:\n")
        for failure in failures:
            print(f"* {failure}")
        return 1
    print(f"\nall {len(cases) + len(nm_cases)} selftest cases behave as claimed")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    return selftest() if args.selftest else check()


if __name__ == "__main__":
    sys.exit(main())
