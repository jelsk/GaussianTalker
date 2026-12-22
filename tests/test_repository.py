"""GPU와 외부 패키지 없이 저장소의 문법, import, 경로, README 명령을 확인한다."""
import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [p for p in ROOT.rglob("*.py") if not {"submodules", ".git", "tests"} & set(p.relative_to(ROOT).parts)]
LOCAL = re.compile(r"^(train_|render_|diagnose_|scene|debugging|utils|arguments|gaussian_renderer|lip_open)")
# 원본 GaussianTalker에 있던 문제로, 이 연구에서 사용하지 않는 파일이다.
KNOWN_MISSING = {("render_land.py", "render_util")}


class RepositoryTest(unittest.TestCase):
    def test_syntax_and_local_imports(self):
        missing = []
        for path in FILES:
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), str(path))):
                if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names = [node.module]
                elif isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                else:
                    continue
                for name in filter(LOCAL.match, names):
                    bases = [b.joinpath(*name.split(".")) for b in (ROOT, path.parent)]
                    if not any(b.is_dir() or b.with_suffix(".py").is_file() for b in bases):
                        if (path.name, name) not in KNOWN_MISSING:
                            missing.append((str(path.relative_to(ROOT)), name))
        self.assertEqual(missing, [])

    def test_no_personal_paths(self):
        found = [str(p.relative_to(ROOT)) for p in FILES if re.search(r"/home/\w+/|/media/", p.read_text(encoding="utf-8"))]
        self.assertEqual(found, [])

    def test_readme_commands(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8").replace("\\\n", " ")
        commands = re.findall(r"^python (\S+\.py)(.*)$", text, re.M)
        self.assertTrue(commands)
        shared = (ROOT / "arguments/__init__.py").read_text(encoding="utf-8")
        for script, args in commands:
            source = (ROOT / script).read_text(encoding="utf-8")
            for arg in re.findall(r"--(\w+)", args):
                known = f'"--{arg}"' in source or re.search(rf"self\._?{arg}\b", shared)
                self.assertTrue(known, f"{script}: --{arg}")
        for path in re.findall(r"`([\w/.]+\.(?:py|json|md))`", text):
            self.assertTrue((ROOT / path).is_file(), path)


if __name__ == "__main__":
    unittest.main()
