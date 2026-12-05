"""Static sanity check: undefined names, unused parameters, dead code in functions.

Written because debugging by traceback wastes runs. This only reports what can be
decided syntactically, so a clean report is necessary but not sufficient.
"""

from __future__ import annotations

import ast
import builtins
import sys
from pathlib import Path

BUILTINS = set(dir(builtins)) | {"__name__", "__doc__", "__file__", "self"}


class Checker(ast.NodeVisitor):
    def __init__(self, path):
        self.path = path
        self.problems = []

    # ---- collection ------------------------------------------------------
    def check(self, tree):
        self.module_names = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    self.module_names.add((alias.asname or alias.name).split(".")[0])
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.module_names.add(node.name)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    self._bind(target)
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                self._bind(node.target)
            elif isinstance(node, (ast.For, ast.comprehension)):
                self._bind(node.target)
            elif isinstance(node, ast.With):
                for item in node.items:
                    if item.optional_vars is not None:
                        self._bind(item.optional_vars)
            elif isinstance(node, ast.NamedExpr):
                self._bind(node.target)
            elif isinstance(node, ast.Try):
                for handler in node.handlers:
                    if handler.name:
                        self.module_names.add(handler.name)
        self.visit(tree)
        return self.problems

    def _bind(self, target):
        if isinstance(target, ast.Name):
            self.module_names.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts:
                self._bind(element)
        elif isinstance(target, ast.Starred):
            self._bind(target.value)

    # ---- per function ----------------------------------------------------
    def visit_FunctionDef(self, node):
        self._function(node)

    def visit_AsyncFunctionDef(self, node):
        self._function(node)

    def _function(self, node, outer=()):
        args = [a.arg for a in node.args.args + node.args.kwonlyargs]
        args += [a.arg for a in (node.args.posonlyargs or [])]
        if node.args.vararg:
            args.append(node.args.vararg.arg)
        if node.args.kwarg:
            args.append(node.args.kwarg.arg)

        bound, loaded = set(args) | set(outer), set()
        # A docstring is a bare string expression, not a name; it must be skipped or
        # its first line is reported as an undefined name.
        docstring = None
        if (node.body and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)):
            docstring = node.body[0]
        for child in ast.walk(node):
            if child is docstring:
                continue
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child is not node:
                bound.add(child.name)
                # A nested function's parameters are bound inside it, so a name that
                # matches one must not be reported against the enclosing function.
                nested = child.args
                for argument in (nested.posonlyargs + nested.args + nested.kwonlyargs):
                    bound.add(argument.arg)
                if nested.vararg:
                    bound.add(nested.vararg.arg)
                if nested.kwarg:
                    bound.add(nested.kwarg.arg)
            elif isinstance(child, ast.ClassDef):
                bound.add(child.name)
            elif isinstance(child, (ast.Import, ast.ImportFrom)):
                for alias in child.names:
                    bound.add((alias.asname or alias.name).split(".")[0])
            elif isinstance(child, ast.Assign):
                for target in child.targets:
                    for name in ast.walk(target):
                        if isinstance(name, ast.Name):
                            bound.add(name.id)
            elif isinstance(child, (ast.AnnAssign, ast.AugAssign, ast.For)):
                for name in ast.walk(child.target):
                    if isinstance(name, ast.Name):
                        bound.add(name.id)
            elif isinstance(child, ast.comprehension):
                for name in ast.walk(child.target):
                    if isinstance(name, ast.Name):
                        bound.add(name.id)
            elif isinstance(child, ast.withitem) and child.optional_vars is not None:
                for name in ast.walk(child.optional_vars):
                    if isinstance(name, ast.Name):
                        bound.add(name.id)
            elif isinstance(child, ast.NamedExpr):
                bound.add(child.target.id)
            elif isinstance(child, ast.ExceptHandler) and child.name:
                bound.add(child.name)
            elif isinstance(child, ast.Lambda):
                # A lambda's parameters bind inside it; the walk still descends into
                # its body, so they must count as bound here.
                inner = child.args
                for argument in (inner.posonlyargs + inner.args + inner.kwonlyargs):
                    bound.add(argument.arg)
                if inner.vararg:
                    bound.add(inner.vararg.arg)
                if inner.kwarg:
                    bound.add(inner.kwarg.arg)
            elif isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
                loaded.add(child.id)
            elif isinstance(child, ast.arg):
                pass

        for name in sorted(loaded - bound - self.module_names - BUILTINS):
            line = node.lineno
            self.problems.append(f"{self.path}:{line} undefined name {name!r} in {node.name}")

        # An argument that is never read is almost always a leftover signature. The
        # exception is an argument kept for interface compatibility, which the
        # docstring names explicitly; those are not leftovers.
        explained = ast.get_docstring(node) or ""
        for name in args:
            if name in {"self", "cls"} or name.startswith("_") or f"``{name}``" in explained:
                continue
            if name not in loaded:
                self.problems.append(
                    f"{self.path}:{node.lineno} unused parameter {name!r} in {node.name}")

        # Statements after an unconditional return/raise/continue/break never run.
        for index, statement in enumerate(node.body[:-1]):
            if isinstance(statement, (ast.Return, ast.Raise, ast.Continue, ast.Break)):
                self.problems.append(
                    f"{self.path}:{statement.lineno} unreachable code after {type(statement).__name__} "
                    f"in {node.name}")
                break

        # Recurse so nested functions are checked too, passing this scope's names
        # down: a closure reading an enclosing local must not look undefined.
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._function(child, outer=bound)


def main(paths):
    failed = False
    for path in paths:
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
        problems = Checker(path).check(tree)
        for problem in problems:
            print(problem)
        failed = failed or bool(problems)
    print("clean" if not failed else f"{'problems found'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
