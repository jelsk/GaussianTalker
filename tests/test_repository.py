"""GPU와 외부 패키지 없이 저장소의 문법, import, 경로, README 명령을 확인한다."""
import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [p for p in ROOT.rglob("*.py") if not {"submodules", ".git", "tests"} & set(p.relative_to(ROOT).parts)]
LOCAL = {p.name for p in ROOT.iterdir() if p.is_dir()} | {p.stem for p in ROOT.glob("*.py")}
RESEARCH = {"preprocess", "stage1", "stage2", "experiments", "diagnostics", "archive"}
# 원본 GaussianTalker에 있던 문제로, 이 연구에서 사용하지 않는 파일이다.
KNOWN_MISSING = {("render_land.py", "render_util")}


def module_file(name):
    base = ROOT.joinpath(*name.split("."))
    return next((p for p in (base.with_suffix(".py"), base / "__init__.py") if p.is_file()), None)


def defined_names(path):
    """모듈 최상위에서 정의하거나 import한 이름. `import *`가 있으면 None."""
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            if any(a.name == "*" for a in node.names):
                return None
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
    return names


class RepositoryTest(unittest.TestCase):
    def test_syntax_and_local_imports(self):
        missing = []
        for path in FILES:
            rel = path.relative_to(ROOT)
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), str(path))):
                if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    modules = [node.module]
                elif isinstance(node, ast.Import):
                    modules = [a.name for a in node.names]
                else:
                    continue
                for name in modules:
                    # 예전 파일 이름을 직접 import하면 새 구조에서 실행되지 않는다.
                    if rel.parts[0] in RESEARCH and re.match(r"(train|render|diagnose)_|debugging\b", name):
                        missing.append((str(rel), name))
                    if name.split(".")[0] not in LOCAL:
                        continue
                    target = module_file(name)
                    if target is None:
                        if not ROOT.joinpath(*name.split(".")).is_dir() and (path.name, name) not in KNOWN_MISSING:
                            missing.append((str(rel), name))
                    elif isinstance(node, ast.ImportFrom) and rel.parts[0] in RESEARCH:
                        names = defined_names(target)
                        for a in node.names:
                            if names is not None and a.name not in names and not module_file(f"{name}.{a.name}"):
                                missing.append((str(rel), f"{name}.{a.name}"))
        self.assertEqual(missing, [])

    def test_no_personal_paths(self):
        found = [str(p.relative_to(ROOT)) for p in FILES if re.search(r"/home/\w+/|/media/", p.read_text(encoding="utf-8"))]
        self.assertEqual(found, [])

    def test_readme_commands(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8").replace("\\\n", " ")
        commands = re.findall(r"^python (?:-m )?(\S+)(.*)$", text, re.M)
        self.assertTrue(commands)
        shared = (ROOT / "arguments/__init__.py").read_text(encoding="utf-8")
        for script, args in commands:
            path = ROOT / script if script.endswith(".py") else module_file(script)
            self.assertIsNotNone(path, script)
            source = path.read_text(encoding="utf-8")
            for arg in re.findall(r"--(\w+)", args):
                known = f'"--{arg}"' in source or re.search(rf"self\._?{arg}\b", shared)
                self.assertTrue(known, f"{script}: --{arg}")
        for path in re.findall(r"`([\w/.]+\.(?:py|json|md))`", text):
            self.assertTrue((ROOT / path).is_file(), path)


if __name__ == "__main__":
    unittest.main()
