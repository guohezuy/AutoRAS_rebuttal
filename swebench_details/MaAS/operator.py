import ast
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from maas.actions.action_node import ActionNode
from maas.llm import LLM

from op_prompt import SC_ENSEMBLE_PROMPT, SELFREFINE_PROMPT
from operator_an import GenerateOp, ScEnsembleOp, SelfRefineOp


REPO_CACHE_ROOT = Path(
    os.environ.get(
        "MAAS_SWEBENCH_REPO_CACHE",
        str(Path.home() / ".cache" / "maas_swebench" / "repos"),
    )
)
REPO_CACHE_ROOT.mkdir(parents=True, exist_ok=True)

SKIP_DIRS = {
    ".git",
    "__pycache__",
    "node_modules",
    ".tox",
    ".venv",
    "venv",
    "env",
    "build",
    "dist",
    "docs/_build",
}
ALLOWED_SUFFIXES = {".py", ".pyi"}

FILE_LOCALIZE_PROMPT = """You are solving a SWE-bench issue.
Select exactly ONE candidate file that most likely needs modification.

Issue:
{issue}

Candidate files:
{candidate_files}

Return ONLY valid JSON:
{{"selected_file": "path/to/file.py", "reason": "short reason"}}
"""

FILE_LOCALIZE_COT_PROMPT = """You are solving a SWE-bench issue.
Think carefully about likely fault locations, then select exactly ONE file.
Keep the reasoning implicit and return only the required JSON.

Issue:
{issue}

Candidate files:
{candidate_files}

Return ONLY valid JSON:
{{"selected_file": "path/to/file.py", "reason": "short reason"}}
"""

FUNCTION_LOCALIZE_PROMPT = """You are localizing the bug inside a single file.
Select exactly ONE suspicious class or function.

Issue:
{issue}

File: {file_path}
Signatures:
{signatures}

Return ONLY valid JSON:
{{"target_name": "ClassName.method or function_name", "reason": "short reason"}}
"""

FUNCTION_LOCALIZE_COT_PROMPT = """You are localizing the bug inside a single file.
Reason about which symbol is most likely involved, then return exactly one target.
Keep the reasoning implicit and return only the JSON.

Issue:
{issue}

File: {file_path}
Signatures:
{signatures}

Return ONLY valid JSON:
{{"target_name": "ClassName.method or function_name", "reason": "short reason"}}
"""

PATCH_GENERATE_PROMPT = """You are generating a unified diff patch for a SWE-bench issue.
Modify only the selected file.
Return ONLY a valid unified diff patch starting with `diff --git`.
Do not use markdown fences.

Repository: {repo}
Issue:
{issue}

Selected file: {file_path}
Selected target: {target_name}
Target code with line numbers:
{numbered_code}
"""

PATCH_GENERATE_COT_PROMPT = """You are generating a unified diff patch for a SWE-bench issue.
First reason about the bug and the minimal fix, then output ONLY the final unified diff patch.
Modify only the selected file. No markdown fences.
The patch must start with `diff --git`.

Repository: {repo}
Issue:
{issue}

Selected file: {file_path}
Selected target: {target_name}
Target code with line numbers:
{numbered_code}
"""


class Operator:
    def __init__(self, llm: LLM, name: str):
        self.name = name
        self.llm = llm

    def __call__(self, *args, **kwargs):
        raise NotImplementedError

    async def _fill_node(self, op_class, prompt, mode=None, **extra_kwargs):
        fill_kwargs = {"context": prompt, "llm": self.llm}
        if mode:
            fill_kwargs["mode"] = mode
        fill_kwargs.update(extra_kwargs)
        node = await ActionNode.from_pydantic(op_class).fill(**fill_kwargs)
        return node.instruct_content.model_dump()


def _run_git(args: List[str], cwd: Optional[Path] = None, timeout: int = 300) -> str:
    proc = subprocess.run(
        args,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or proc.stdout.strip() or f"git command failed: {args}")
    return proc.stdout


def _repo_cache_dir(repo: str) -> Path:
    return REPO_CACHE_ROOT / repo.replace("/", "__")


def _repo_urls(repo: str) -> List[str]:
    base = f"https://github.com/{repo}"
    return [base, f"https://ghfast.top/{base}", f"https://mirror.ghproxy.com/{base}"]


def _has_commit(repo_dir: Path, commit: str) -> bool:
    try:
        _run_git(["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=repo_dir, timeout=30)
        return True
    except Exception:
        return False


def ensure_repo_commit(repo: str, commit: str) -> Path:
    repo_dir = _repo_cache_dir(repo)
    if not repo_dir.exists():
        last_err = None
        for url in _repo_urls(repo):
            try:
                _run_git(["git", "clone", "--filter=blob:none", "--no-checkout", url, str(repo_dir)], timeout=600)
                last_err = None
                break
            except Exception as e:
                last_err = e
                if repo_dir.exists():
                    subprocess.run(["rm", "-rf", str(repo_dir)], check=False)
        if last_err is not None:
            raise RuntimeError(f"failed to clone {repo}: {last_err}")

    if not _has_commit(repo_dir, commit):
        last_err = None
        for fetch_cmd in [
            ["git", "fetch", "--filter=blob:none", "origin", commit, "--depth", "1"],
            ["git", "fetch", "origin", commit, "--depth", "1"],
            ["git", "fetch", "--all", "--tags", "--prune"],
        ]:
            try:
                _run_git(fetch_cmd, cwd=repo_dir, timeout=600)
                if _has_commit(repo_dir, commit):
                    last_err = None
                    break
            except Exception as e:
                last_err = e
        if not _has_commit(repo_dir, commit):
            raise RuntimeError(f"commit {commit} unavailable for {repo}: {last_err}")
    return repo_dir


def _parse_problem_text(input_value: Any) -> Dict[str, str]:
    if isinstance(input_value, dict):
        return {
            "repo": str(input_value.get("repo", "")).strip(),
            "instance_id": str(input_value.get("instance_id", "")).strip(),
            "base_commit": str(input_value.get("base_commit", "")).strip(),
            "problem_statement": str(input_value.get("problem_statement", "")).strip(),
            "hints_text": str(input_value.get("hints_text", "")).strip(),
        }

    text = str(input_value or "")
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return _parse_problem_text(parsed)
    except Exception:
        pass

    payload = {
        "repo": "",
        "instance_id": "",
        "base_commit": "",
        "problem_statement": "",
        "hints_text": "",
    }
    repo_match = re.search(r"^Repository:\s*(.+)$", text, re.MULTILINE)
    iid_match = re.search(r"^Instance ID:\s*(.+)$", text, re.MULTILINE)
    commit_match = re.search(r"^Base commit:\s*(.+)$", text, re.MULTILINE)
    issue_match = re.search(r"\nIssue:\n(.*?)(?:\n\nHints:\n|\n\nFail-to-pass tests:\n|\n\nPass-to-pass tests:\n|$)", text, re.DOTALL)
    hints_match = re.search(r"\nHints:\n(.*?)(?:\n\nFail-to-pass tests:\n|\n\nPass-to-pass tests:\n|$)", text, re.DOTALL)

    if repo_match:
        payload["repo"] = repo_match.group(1).strip()
    if iid_match:
        payload["instance_id"] = iid_match.group(1).strip()
    if commit_match:
        payload["base_commit"] = commit_match.group(1).strip()
    payload["problem_statement"] = issue_match.group(1).strip() if issue_match else text.strip()
    payload["hints_text"] = hints_match.group(1).strip() if hints_match else ""
    return payload


def _parse_json_response(text: str) -> Dict[str, Any]:
    raw = str(text).strip()
    match = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
    if match:
        raw = match.group(1).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1:
            return json.loads(raw[start:end + 1])
        raise


def _list_candidate_files(repo_dir: Path, commit: str) -> List[str]:
    output = _run_git(["git", "ls-tree", "-r", "--name-only", commit], cwd=repo_dir, timeout=120)
    files = []
    for line in output.splitlines():
        path = line.strip()
        if not path:
            continue
        parts = set(path.split("/"))
        if parts & SKIP_DIRS:
            continue
        if Path(path).suffix in ALLOWED_SUFFIXES:
            files.append(path)
    return files


def _rank_candidate_files(issue: str, files: List[str], top_k: int = 120) -> List[str]:
    tokens = {tok.lower() for tok in re.findall(r"[A-Za-z_]{3,}", issue)}
    scored = []
    for path in files:
        lower = path.lower()
        score = 0
        for tok in tokens:
            if tok in lower:
                score += 3
            for part in Path(path).parts:
                lower_part = part.lower()
                if tok == lower_part or tok in lower_part:
                    score += 2
        score -= lower.count("test")
        scored.append((score, len(path), path))
    scored.sort(key=lambda x: (-x[0], x[1], x[2]))
    ranked = [path for _, _, path in scored[:top_k]]
    return ranked or files[:top_k]


def _get_file_content(repo_dir: Path, commit: str, file_path: str) -> str:
    return _run_git(["git", "show", f"{commit}:{file_path}"], cwd=repo_dir, timeout=120)


def _extract_signatures_and_spans(source: str) -> Tuple[str, Dict[str, Tuple[int, int]]]:
    tree = ast.parse(source)
    lines: List[str] = []
    spans: Dict[str, Tuple[int, int]] = {}
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.ClassDef):
            lines.append(f"class {node.name}  # line {node.lineno}")
            spans[node.name] = (node.lineno, getattr(node, "end_lineno", node.lineno))
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    name = f"{node.name}.{item.name}"
                    lines.append(f"    {name}  # line {item.lineno}")
                    spans[name] = (item.lineno, getattr(item, "end_lineno", item.lineno))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            lines.append(f"{node.name}  # line {node.lineno}")
            spans[node.name] = (node.lineno, getattr(node, "end_lineno", node.lineno))
    if not lines:
        lines.append("(no classes or functions found)")
    return "\n".join(lines), spans


def _extract_target_snippet(source: str, start: int, end: int) -> str:
    lines = source.splitlines()
    start_idx = max(0, start - 1)
    end_idx = min(len(lines), end)
    return "\n".join(f"{idx + 1:4d} | {lines[idx]}" for idx in range(start_idx, end_idx))


def _strip_fences(text: str) -> str:
    raw = str(text).strip()
    match = re.search(r"```(?:diff|patch)?\s*(.*?)```", raw, re.DOTALL)
    if match:
        return match.group(1).strip()
    return raw


async def _run_repo_aware_pipeline(llm: LLM, problem: Any, *, cot: bool, instruction: str = "") -> Dict[str, Any]:
    payload = _parse_problem_text(problem)
    issue = payload.get("problem_statement", "")
    hints = payload.get("hints_text", "")
    issue_for_prompt = issue if not hints else f"{issue}\n\nAdditional hints:\n{hints}"
    repo = payload.get("repo", "")
    commit = payload.get("base_commit", "")

    additional_guidance = instruction.strip()
    repo_dir = ensure_repo_commit(repo, commit)
    candidates = _rank_candidate_files(issue_for_prompt, _list_candidate_files(repo_dir, commit))

    file_prompt = (FILE_LOCALIZE_COT_PROMPT if cot else FILE_LOCALIZE_PROMPT).format(
        issue=issue_for_prompt,
        candidate_files="\n".join(candidates),
    )
    if additional_guidance:
        file_prompt += f"\n\nAdditional guidance:\n{additional_guidance}"
    file_resp = await llm.aask(file_prompt)
    file_data = _parse_json_response(file_resp)
    selected_file = file_data.get("selected_file") or (file_data.get("files") or [""])[0]
    if selected_file not in candidates:
        selected_file = candidates[0]

    source = _get_file_content(repo_dir, commit, selected_file)
    try:
        signatures, spans = _extract_signatures_and_spans(source)
    except SyntaxError:
        signatures, spans = "(unparseable python file)", {"<entire_file>": (1, max(1, len(source.splitlines())))}

    func_prompt = (FUNCTION_LOCALIZE_COT_PROMPT if cot else FUNCTION_LOCALIZE_PROMPT).format(
        issue=issue_for_prompt,
        file_path=selected_file,
        signatures=signatures,
    )
    if additional_guidance:
        func_prompt += f"\n\nAdditional guidance:\n{additional_guidance}"
    func_resp = await llm.aask(func_prompt)
    func_data = _parse_json_response(func_resp)
    target_name = func_data.get("target_name") or func_data.get("name") or next(iter(spans.keys()))
    if target_name not in spans:
        target_name = next(iter(spans.keys()))
    start, end = spans[target_name]
    snippet = _extract_target_snippet(source, start, end)

    patch_prompt = (PATCH_GENERATE_COT_PROMPT if cot else PATCH_GENERATE_PROMPT).format(
        repo=repo,
        issue=issue_for_prompt,
        file_path=selected_file,
        target_name=target_name,
        numbered_code=snippet,
    )
    if additional_guidance:
        patch_prompt += f"\n\nAdditional guidance:\n{additional_guidance}"
    patch_resp = await llm.aask(patch_prompt)
    patch = _strip_fences(patch_resp)
    idx = patch.find("diff --git ")
    if idx != -1:
        patch = patch[idx:].strip()
    else:
        patch = patch.strip()

    return {
        "response": patch,
        "selected_file": selected_file,
        "target_name": target_name,
        "prompt_used": "\n\n--- FILE LOCALIZE ---\n" + file_prompt + "\n\n--- FUNCTION LOCALIZE ---\n" + func_prompt + "\n\n--- PATCH GENERATE ---\n" + patch_prompt,
    }


class Generate(Operator):
    def __init__(self, llm: LLM, name: str = "Generate"):
        super().__init__(llm, name)

    async def __call__(self, input, instruction):
        return await _run_repo_aware_pipeline(self.llm, input, cot=False, instruction=instruction)


class GenerateCoT(Operator):
    def __init__(self, llm: LLM, name: str = "GenerateCoT"):
        super().__init__(llm, name)

    async def __call__(self, input, instruction):
        return await _run_repo_aware_pipeline(self.llm, input, cot=True, instruction=instruction)


class MultiGenerateCoT(Operator):
    def __init__(self, llm: LLM, name: str = "MultiGenerateCoT"):
        super().__init__(llm, name)

    async def __call__(self, input, instruction):
        response1 = await _run_repo_aware_pipeline(self.llm, input, cot=True, instruction=instruction)
        response2 = await _run_repo_aware_pipeline(self.llm, input, cot=True, instruction=instruction)
        response3 = await _run_repo_aware_pipeline(self.llm, input, cot=True, instruction=instruction)
        return {"response": [response1, response2, response3]}


class ScEnsemble(Operator):
    def __init__(self, llm: LLM, name: str = "ScEnsemble"):
        super().__init__(llm, name)

    async def __call__(self, solutions: List[str], problem: str):
        answer_mapping = {}
        solution_text = ""
        for index, solution in enumerate(solutions):
            answer_mapping[chr(65 + index)] = index
            solution_text += f"{chr(65 + index)}:\n{solution}\n\n"

        prompt = SC_ENSEMBLE_PROMPT.format(problem=problem, solutions=solution_text)
        response = await self._fill_node(ScEnsembleOp, prompt, mode="xml_fill")
        answer = response.get("solution_letter", "").strip().upper()
        if answer not in answer_mapping:
            return {"response": solutions[0] if solutions else ""}
        return {"response": solutions[answer_mapping[answer]], "prompt_used": prompt}


class SelfRefine(Operator):
    def __init__(self, llm: LLM, name: str = "SelfRefine"):
        super().__init__(llm, name)

    async def __call__(self, problem, solution):
        prompt = SELFREFINE_PROMPT.format(problem=problem, solution=solution)
        response = await self._fill_node(SelfRefineOp, prompt, mode="single_fill")
        return {"response": response.get("response", ""), "prompt_used": prompt}


class EarlyStop(Operator):
    def __init__(self, llm: LLM, name: str = "EarlyStop"):
        super().__init__(llm, name)

    async def __call__(self):
        return NotImplementedError
