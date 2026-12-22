"""외부 패키지 없이 문법, import, README 명령, 구간 선택을 확인한다."""
import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OURS = [*ROOT.glob("aisp2026/*.py"), *ROOT.glob("syncnet/*.py"), *ROOT.glob("tests/*.py"), ROOT / "train.py"]
LOCAL = {"aisp2026", "syncnet", "scene", "utils", "arguments", "gaussian_renderer"}


def top_level_names(path):
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
    return names


class StaticTest(unittest.TestCase):
    def test_local_imports(self):
        for path in OURS:
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), str(path))):
                if not (isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in LOCAL):
                    continue
                base = ROOT.joinpath(*node.module.split("."))
                target = next((p for p in (base.with_suffix(".py"), base / "__init__.py") if p.is_file()), None)
                self.assertIsNotNone(target, f"{path.name}: {node.module}")
                for a in node.names:
                    if not (base / f"{a.name}.py").is_file():
                        self.assertIn(a.name, top_level_names(target), f"{path.name}: {node.module}.{a.name}")

    def test_no_personal_paths(self):
        for path in OURS:
            self.assertIsNone(re.search(r"/home/\w+/|/Users/\w+/|/media/", path.read_text(encoding="utf-8").replace(r"/home/\w+/|/Users/\w+/|/media/", "")), path)

    def test_readme_commands(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8").replace("\\\n", " ")
        commands = re.findall(r"^python (?:-m )?(\S+)(.*)$", text, re.M)
        self.assertGreaterEqual(len(commands), 4)
        shared = (ROOT / "arguments/__init__.py").read_text(encoding="utf-8")
        for script, args in commands:
            path = ROOT / (script if script.endswith(".py") else script.replace(".", "/") + ".py")
            source = path.read_text(encoding="utf-8")
            if script == "train.py":
                source += (ROOT / "aisp2026/arguments.py").read_text(encoding="utf-8")
            for arg in re.findall(r"--(\w+)", args):
                self.assertTrue(re.search(rf"[\"']--{arg}[\"']", source) or re.search(rf"self\._?{arg}\b", shared), f"{script}: --{arg}")

    def test_defaults_match_paper(self):
        source = (ROOT / "aisp2026/arguments.py").read_text(encoding="utf-8")
        for name, value in {"lora_rank": "4", "lora_alpha": "1.0", "lambda_sync": "0.5", "lambda_temp": "0.5"}.items():
            self.assertRegex(source, rf'"--{name}", type=\w+, default={re.escape(value)}\)')


if __name__ == "__main__":
    unittest.main()
