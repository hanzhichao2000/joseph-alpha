import ast
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "src" / "joseph_alpha"


def test_source_has_no_forbidden_runtime_imports():
    modules = list(SOURCE.rglob("*.py"))
    assert modules, "No source modules found"
    from joseph_alpha import Allocation, Target, TargetContext, WeightStrategy

    assert all(
        item.__module__ == "joseph_alpha.strategy"
        for item in (Allocation, Target, TargetContext, WeightStrategy)
    )
    violations = []
    for path in modules:
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            elif isinstance(node, ast.Call) and node.args:
                is_import = isinstance(node.func, ast.Name) and node.func.id == "__import__"
                is_import |= (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "import_module"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "importlib"
                )
                if (
                    is_import
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    names = [node.args[0].value]
            for name in names:
                root = name.split(".", 1)[0]
                if root == "torch" or (root.startswith("joseph_") and root != "joseph_alpha"):
                    violations.append(f"{path}:{node.lineno}: {name}")
    assert not violations, "Forbidden imports:\n" + "\n".join(violations)
