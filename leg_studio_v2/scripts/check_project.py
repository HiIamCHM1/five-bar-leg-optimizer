"""Compile, symtable, import, and unused-import checks for every V2 Python file."""

from __future__ import annotations

import ast
import builtins
import importlib
import symtable
import sys
from pathlib import Path


def _module_name(root: Path, source: Path) -> str:
    relative = source.relative_to(root).with_suffix("")
    parts = list(relative.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join([root.name, *parts])


def _check_names(source: Path, table: symtable.SymbolTable) -> list[str]:
    errors: list[str] = []
    module_symbols = {symbol.get_name() for symbol in table.get_symbols()}
    builtin_names = set(dir(builtins))

    def walk(current: symtable.SymbolTable) -> None:
        for symbol in current.get_symbols():
            if (
                symbol.is_referenced()
                and symbol.is_global()
                and symbol.get_name() not in module_symbols
                and symbol.get_name() not in builtin_names
                and not (symbol.get_name().startswith("__") and symbol.get_name().endswith("__"))
            ):
                errors.append(f"{source}: undefined global {symbol.get_name()} in {current.get_name()}")
        for child in current.get_children():
            walk(child)

    walk(table)
    return errors


def _check_imports(source: Path, tree: ast.AST, text: str) -> list[str]:
    imported: dict[str, int] = {}
    exported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported[alias.asname or alias.name.split(".")[0]] = node.lineno
        elif isinstance(node, ast.ImportFrom):
            if node.module == "__future__" or any(alias.name == "*" for alias in node.names):
                continue
            for alias in node.names:
                imported[alias.asname or alias.name] = node.lineno
        elif isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets):
            if isinstance(node.value, (ast.List, ast.Tuple)):
                exported.update(element.value for element in node.value.elts if isinstance(element, ast.Constant) and isinstance(element.value, str))
    used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
    if source.name == "__init__.py":
        return []
    return [
        f"{source}:{line}: unused import {name}"
        for name, line in sorted(imported.items())
        if name not in used and name not in exported and not (name == "annotations" and "from __future__ import annotations" in text)
    ]


def check_project(package_root: Path, *, import_modules: bool = False) -> list[str]:
    errors: list[str] = []
    sources = sorted(package_root.rglob("*.py"))
    for source in sources:
        text = source.read_text(encoding="utf-8")
        try:
            tree = ast.parse(text, filename=str(source))
            compile(tree, str(source), "exec")
            table = symtable.symtable(text, str(source), "exec")
        except (SyntaxError, ValueError) as error:
            errors.append(f"{source}: {error}")
            continue
        errors.extend(_check_names(source, table))
        errors.extend(_check_imports(source, tree, text))
        if import_modules and "tests" not in source.parts and "scripts" not in source.parts:
            name = _module_name(package_root, source)
            try:
                importlib.import_module(name)
            except Exception as error:
                errors.append(f"{source}: broken import: {type(error).__name__}: {error}")
    return errors


def main() -> int:
    package_root = Path(__file__).resolve().parents[1]
    repository = package_root.parent
    if str(repository) not in sys.path:
        sys.path.insert(0, str(repository))
    sources = sorted(package_root.rglob("*.py"))
    errors = check_project(package_root, import_modules=True)
    for error in errors:
        print(error)
    print(f"Checked {len(sources)} Python files with compile, symtable, and import lint.")
    if errors:
        print(f"FAILED: {len(errors)} issue(s)")
        return 1
    print("PASS: no undefined globals, unused imports, or broken imports")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
