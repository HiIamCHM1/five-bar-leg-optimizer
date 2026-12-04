"""Regenerate the complete AST callable index in API_REFERENCE.md."""
from __future__ import annotations

import ast
from dataclasses import dataclass
from datetime import date
from pathlib import Path


@dataclass(frozen=True, slots=True)
class CallableDefinition:
    module: Path
    qualified_name: str
    reference_name: str
    node: ast.FunctionDef | ast.AsyncFunctionDef
    class_name: str | None


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    arguments = node.args
    positional = [*arguments.posonlyargs, *arguments.args]
    defaults = [None] * (len(positional) - len(arguments.defaults)) + list(arguments.defaults)
    parts = []
    for index, (argument, default) in enumerate(zip(positional, defaults)):
        text = argument.arg
        if argument.annotation is not None:
            text += f": {ast.unparse(argument.annotation)}"
        if default is not None:
            text += f"={ast.unparse(default)}"
        parts.append(text)
        if arguments.posonlyargs and index + 1 == len(arguments.posonlyargs):
            parts.append("/")
    if arguments.vararg is not None:
        text = f"*{arguments.vararg.arg}"
        if arguments.vararg.annotation is not None:
            text += f": {ast.unparse(arguments.vararg.annotation)}"
        parts.append(text)
    elif arguments.kwonlyargs:
        parts.append("*")
    for argument, default in zip(arguments.kwonlyargs, arguments.kw_defaults):
        text = argument.arg
        if argument.annotation is not None:
            text += f": {ast.unparse(argument.annotation)}"
        if default is not None:
            text += f"={ast.unparse(default)}"
        parts.append(text)
    if arguments.kwarg is not None:
        text = f"**{arguments.kwarg.arg}"
        if arguments.kwarg.annotation is not None:
            text += f": {ast.unparse(arguments.kwarg.annotation)}"
        parts.append(text)
    prefix = "async " if isinstance(node, ast.AsyncFunctionDef) else ""
    if any(isinstance(decorator, ast.Name) and decorator.id == "property" for decorator in node.decorator_list):
        prefix = "@property "
    signature = f"{prefix}{node.name}({', '.join(parts)})"
    if node.returns is not None:
        signature += f" -> {ast.unparse(node.returns)}"
    return signature


def _purpose(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    docstring = ast.get_docstring(node)
    if docstring:
        return docstring.strip().splitlines()[0]
    if node.name.startswith("_"):
        return "Internal implementation; no docstring provided."
    return "No docstring; see the team guide and linked source."


def _definitions(package_root: Path) -> tuple[dict[Path, list[CallableDefinition]], dict[str, list[CallableDefinition]]]:
    modules = {}
    by_name = {}
    for source in sorted(package_root.rglob("*.py")):
        if "tests" in source.parts:
            continue
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        relative = source.relative_to(package_root).with_suffix("")
        module_parts = [part for part in relative.parts if part != "__init__"]
        definitions = []

        def visit(body, scope=(), class_name=None):
            for node in body:
                if isinstance(node, ast.ClassDef):
                    visit(node.body, (*scope, node.name), node.name)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qualified = f"{class_name}.{node.name}" if class_name else ".".join((*scope, node.name))
                    reference = ".".join((*module_parts, qualified))
                    definition = CallableDefinition(source, qualified, reference, node, class_name)
                    definitions.append(definition)
                    by_name.setdefault(node.name, []).append(definition)
                    visit(node.body, (*scope, node.name, "<locals>"), None)

        visit(tree.body)
        modules[source] = definitions
    return modules, by_name


def _references(definition: CallableDefinition, by_name) -> list[str]:
    references = set()

    def add(name: str, *, method: bool = False) -> None:
        candidates = by_name.get(name, [])
        if method and definition.class_name:
            expected = f"{definition.class_name}.{name}"
            candidates = [candidate for candidate in candidates if candidate.qualified_name == expected]
        if len(candidates) == 1:
            references.add(candidates[0].reference_name)
        elif len(candidates) > 1:
            local = [candidate for candidate in candidates if candidate.module == definition.module]
            if len(local) == 1:
                references.add(local[0].reference_name)

    for node in ast.walk(definition.node):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            add(node.func.id)
        elif (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "self"
        ):
            add(node.func.attr, method=True)
    return sorted(references)


def generate_reference(package_root: Path) -> str:
    modules, by_name = _definitions(package_root)
    count = sum(len(definitions) for definitions in modules.values())
    lines = [
        "# Five-Bar Leg Studio V2 complete API reference",
        "",
        "_Exhaustive AST-generated callable index for the `v2-only` branch; companion to the [source code guide](SOURCE_CODE_GUIDE.md)._",
        "",
        "---",
        "",
        "## 📋 How to read this reference",
        "",
        f"This inventory covers **{count} functions and methods** in **{len(modules)} production Python modules**. Tests are excluded. Nested closures and dunder methods are included. Dataclass-generated constructors and report fields are explained in the team guide.",
        "",
        "- Signatures and return annotations are copied from the AST; missing annotations remain missing rather than being guessed.",
        "- Purpose is the first docstring line. Undocumented internal callables are labeled explicitly.",
        "- Internal references are a static, name-based call-site aid. Qt signals, inheritance, dynamic dispatch, and external callers may not appear.",
        "- Private/nested callables are maintenance details, not stable external API.",
        f"- Generated from the final source on {date.today().isoformat()}; regenerate with `.venv/bin/python -m leg_studio_v2.scripts.generate_api_reference`.",
        "",
    ]
    for source, definitions in modules.items():
        relative = source.relative_to(package_root)
        lines.extend((f"## 📚 `leg_studio_v2/{relative.as_posix()}`", ""))
        if not definitions:
            lines.extend(("No functions or methods are defined; see the team guide for module constants/re-exports.", ""))
            continue
        lines.extend((
            "| Callable | Exact signature / declared output | Purpose | Internal name-based references |",
            "| --- | --- | --- | --- |",
        ))
        for definition in definitions:
            signature = _signature(definition.node).replace("|", "\\|")
            purpose = _purpose(definition.node).replace("|", "\\|")
            references = _references(definition, by_name)
            reference_text = "<br>".join(references) if references else "None detected; Qt/external entry point or unused internally"
            lines.append(
                f"| [`{definition.qualified_name}`](leg_studio_v2/{relative.as_posix()}#L{definition.node.lineno}) "
                f"| `{signature}` | {purpose} | {reference_text} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    package_root = Path(__file__).resolve().parents[1]
    destination = package_root.parent / "API_REFERENCE.md"
    destination.write_text(generate_reference(package_root), encoding="utf-8")
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
