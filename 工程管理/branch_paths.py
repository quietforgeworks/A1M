"""Structural branch checks. Dynamic callbacks, hardware states and races need replay tests."""

import ast
from collections import Counter
from branch_audit import files, src


def expr(n):
    return ast.dump(n, include_attributes=False)


def audit(paths):
    failures = []
    counts = Counter()
    for p in paths:
        t = ast.parse(p.read_text())

        def flag(n, kind):
            failures.append(
                (
                    str(p.relative_to(src)),
                    n.lineno,
                    kind,
                    ast.unparse(n).splitlines()[0][:100],
                )
            )

        for n in ast.walk(t):
            if isinstance(n, ast.If):
                counts["if"] += 1
                if isinstance(n.test, ast.Constant):
                    flag(n, "constant")
                if n.orelse and list(map(expr, n.body)) == list(map(expr, n.orelse)):
                    flag(n, "same result")
                seen = set()
                b = n
                while True:
                    if expr(b.test) in seen:
                        flag(b, "repeated elif")
                    seen.add(expr(b.test))
                    if len(b.orelse) != 1 or not isinstance(b.orelse[0], ast.If):
                        break
                    b = b.orelse[0]
            if isinstance(n, ast.IfExp) and expr(n.body) == expr(n.orelse):
                flag(n, "same ternary")
            if isinstance(n, ast.BoolOp):
                counts["bool"] += 1
                checks = [expr(a) for a in n.values]
                if len(checks) > len(set(checks)):
                    flag(n, "duplicate predicate")
            if isinstance(n, ast.Try):
                counts["try"] += 1
                catches = set()
                for h in n.handlers:
                    if h.type is None:
                        continue
                    for kind in (
                        h.type.elts if isinstance(h.type, ast.Tuple) else [h.type]
                    ):
                        value = ast.unparse(kind)
                        if value in catches or "BaseException" in catches:
                            flag(h, "shadowed handler")
                        catches.add(value)
            for field in ("body", "orelse", "finalbody"):
                seq = getattr(n, field, None)
                if isinstance(seq, list):
                    for item in seq[:-1]:
                        if isinstance(
                            item, (ast.Return, ast.Raise, ast.Continue, ast.Break)
                        ):
                            flag(item, "unreachable next statement")
    print(counts)
    for item in sorted(set(failures)):
        print(*item)
    return failures


if __name__ == "__main__":
    if audit(files):
        raise SystemExit(1)
