#!/usr/bin/env python3
"""Check the machine code of the mask step and of `ascii_str` in the shims' binary.

    python3 ci/mask_code.py BINARY      after a release build of `no-panic-shims`
    python3 ci/mask_code.py --selftest  proves that every rule bites, with no build

The tests see a wrong answer. Each rule here is about code that answers right
and is slow, so no test fails on it:

- a scan that should stay in its caller's region has become a call, which for
  `ascii_str` is the kernel for up to 64 bytes;
- positions are gathered in a vector register, to store several at once;
- AVX-512's compression writes to memory, many times slower on Zen 4;
- bits or zeros are counted in software;
- the Ice Lake prefix XOR lacks its carry-less multiply;
- on NEON, the nibble tables' bit test has merged with the lanes' weights, which
  makes three instructions of two.

On x86_64 the code is in `enter_avx512` and `enter_avx2`, with the shim's type in
the name. On aarch64 those regions are inlined, and the shim itself holds it. Run
from `.github/workflows/ci.yml`'s `no-panic` job, once per LTO shape.
"""

from __future__ import annotations

import platform
import re
import subprocess
import sys
from typing import NamedTuple

HEADER = re.compile(r"^[0-9a-f]+ <(.*)>:$")


class Rule(NamedTuple):
    # Every one of these is in the function's name.
    name: tuple[str, ...]
    # An instruction, as a pattern, and how often it is there at least.
    least: dict[str, int]
    # An instruction that must not be there, and what it means.
    never: dict[str, str]
    # An instruction, and how often it may be there.
    most: dict[str, int] = {}


CALL_X86 = {r"call": "a call out of the region"}
# One call is right: `store_64`, for more than 16 positions. Its address may be in a register.
CALL_FOR_FEW = {r"call (?!.*avx512::store_64|\*%r\w+$)": "a call out of the region for 16 positions or fewer"}
CALL_ARM = {r"blr? (?!.*enter_scalar)": "a call out of the region"}
SOFTWARE = {r"bs[fr] ": "zeros counted in software"}
SHORT_TEXT = {r"(?:call|bl) .*four_vectors": "a call for 64 bytes or fewer"}

RULES = {
    "x86_64": [
        Rule(
            ("enter_avx512", "DispatchPositions"),
            {r"vpcompressb ": 1, r"popcnt ": 1},
            {r"vpcompressb .*\(": "a compression that writes to memory"} | SOFTWARE | CALL_FOR_FEW,
            {r"call ": 1},
        ),
        Rule(
            ("enter_avx2", "DispatchPositions"),
            {r"tzcnt ": 6, r"popcnt ": 1, r"movw? +%(?:[abcd]x|[sd]i|bp|r\d+w),.*\(": 6},
            {r"vpinsr|vpunpck|vpackus": "positions gathered in a vector register"} | SOFTWARE | CALL_X86,
        ),
        # Two classes for 64 bytes and one for 32.
        Rule(("enter_avx512", "DispatchClassMasks"), {r"vptestn?mb ": 2}, CALL_X86),
        Rule(("enter_avx2", "DispatchClassMasks"), {r"vpmovmskb ": 5}, CALL_X86),
        Rule(("enter_avx512", "DispatchPrefixXor"), {r"v?pclmul\w* ": 1}, CALL_X86),
        Rule(("enter_avx512", "DispatchAsciiStr"), {}, SHORT_TEXT),
        Rule(("enter_avx2", "DispatchAsciiStr"), {}, SHORT_TEXT),
    ],
    "aarch64": [
        Rule(
            ("shim_dispatch_positions",),
            {r"rbit ": 1, r"clz ": 6, r"strh ": 6},
            {r"(?:ins|mov) +v\d+\.[hsd]\[": "positions gathered in a vector register"} | CALL_ARM,
        ),
        Rule(("shim_dispatch_class_masks",), {r"cmtst ": 10, r"addp +v": 11}, CALL_ARM),
        Rule(("shim_dispatch_ascii_str",), {}, SHORT_TEXT),
    ],
}

# Print both versions so their loads and instruction counts can be compared on
# the compiler that built the binary. Their relative speed is measured elsewhere.
COMPARISONS = {
    "x86_64": [("enter_avx512", "DispatchThreeMasks"), ("enter_avx512", "DispatchSeparateMasks"),
               ("enter_avx2", "DispatchThreeMasks"), ("enter_avx2", "DispatchSeparateMasks")],
    "aarch64": [("shim_dispatch_three_masks",), ("shim_dispatch_separate_masks",)],
}


def functions(listing: str) -> dict[str, list[str]]:
    """Every function of an `objdump -d`, as its instructions without addresses."""
    found: dict[str, list[str]] = {}
    body: list[str] = []
    for line in listing.splitlines():
        header = HEADER.match(line)
        if header:
            body = found.setdefault(header.group(1), [])
            continue
        _, colon, text = line.partition(":\t")
        if colon:
            body.append(" ".join(text.split()))
    return found


def check(listing: str, rules: list[Rule]) -> list[str]:
    """What is wrong in the listing. Prints the code that the rules are about."""
    code = functions(listing)
    wrong = []
    for rule in rules:
        names = [name for name in code if all(part in name for part in rule.name)]
        if not names:
            wrong.append(f"no function's name has {' and '.join(rule.name)}")
        for name in names:
            body = code[name]
            print(f"::group::{name}: {len(body)} instructions")
            print("\n".join(body))
            print("::endgroup::")
            for pattern, least in rule.least.items():
                count = sum(bool(re.match(pattern, line)) for line in body)
                if count < least:
                    wrong.append(f"{name}: `{pattern}` is there {count} times, not {least}")
            for pattern, most in rule.most.items():
                count = sum(bool(re.match(pattern, line)) for line in body)
                if count > most:
                    wrong.append(f"{name}: `{pattern}` is there {count} times, not at most {most}")
            for pattern, meaning in rule.never.items():
                wrong += [f"{name}: {meaning}: {line}" for line in body if re.match(pattern, line)]
    return wrong


def selftest() -> int:
    def listing(name: str, body: list[str]) -> str:
        lines = [f"  {at:x}:\t{line}" for at, line in enumerate(body, 0x1000)]
        return "\n".join([f"0000000000001000 <memspan::scope::{name}>:", *lines, ""])

    rules = RULES["x86_64"][:2]
    compressed = ["vpcompressb %zmm0,%zmm1{%k1}{z}", "popcnt %rax,%rcx"]
    written = ["tzcnt %rax,%rcx", "mov    %cx,0x2(%rdi)"] * 6 + ["popcnt %rax,%rcx"]

    def verdict(avx512: list[str], avx2: list[str], name: str = "DispatchPositions") -> str:
        text = listing(f"enter_avx512::<{name}>", avx512) + listing(f"enter_avx2::<{name}>", avx2)
        return "\n".join(check(text, rules))

    cases = {
        "good code": (verdict(compressed, written), ""),
        "the call for many positions": (
            verdict([*compressed, "call 2000 <memspan::mask::avx512::store_64>"], written),
            "",
        ),
        "the same through a register": (verdict([*compressed, "call *%r15"], written), ""),
        "another one beside it": (
            verdict([*compressed, "call *%r15", "call *%r14"], written),
            "is there 2 times, not at most 1",
        ),
        "a missing function": (verdict(compressed, written, "Other"), "no function's name has"),
        "a compression to memory": (
            verdict([*compressed, "vpcompressb %zmm0,(%rdi){%k1}"], written),
            "a compression that writes to memory",
        ),
        "gathered positions": (
            verdict(compressed, [*written, "vpinsrw $0x1,%ecx,%xmm0,%xmm0"]),
            "gathered in a vector register",
        ),
        "a merged store": (verdict(compressed, written[2:]), "is there 5 times, not 6"),
        "a software count": (verdict(compressed, [*written, "bsf %rax,%rcx"]), "counted in software"),
        "a call": (verdict([*compressed, "call 2000 <f>"], written), "a call out of the region"),
    }
    prefix_rule = next(rule for rule in RULES["x86_64"] if "DispatchPrefixXor" in rule.name)
    prefix_name = "enter_avx512::<DispatchPrefixXor>"
    prefix_good = listing(prefix_name, ["vpclmullqlqdq %xmm0,%xmm1,%xmm0"])
    prefix_bad = listing(prefix_name, ["xor %rax,%rcx"])
    cases["the prefix multiply"] = ("\n".join(check(prefix_good, [prefix_rule])), "")
    cases["a missing prefix multiply"] = ("\n".join(check(prefix_bad, [prefix_rule])), "is there 0 times, not 1")
    failed = [what for what, (got, want) in cases.items() if (want not in got) or (not want and got)]
    for what in failed:
        print(f"::error::selftest: {what} got: {cases[what][0] or 'nothing'}")
    print(f"selftest: {len(cases) - len(failed)} of {len(cases)} verdicts as expected")
    return 1 if failed else 0


def main() -> int:
    if sys.argv[1:] == ["--selftest"]:
        return selftest()
    [binary] = sys.argv[1:]
    listing = subprocess.run(
        ["objdump", "-d", "--no-show-raw-insn", "--demangle", binary],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout
    wrong = check(listing, RULES[platform.machine()])
    code = functions(listing)
    for parts in COMPARISONS[platform.machine()]:
        for name, body in code.items():
            if all(part in name for part in parts):
                print(f"::group::{name}: {len(body)} instructions")
                print("\n".join(body))
                print("::endgroup::")
    for what in wrong:
        print(f"::error::{what}")
    if not wrong:
        print("the code is as it should be")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
