\
"""Primitive behaviors for the shared SWE-bench execution unit."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from autoras.llm import LLM

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.append(str(CURRENT_DIR))

REPO_CACHE_ROOT = Path(
    os.environ.get(
        'AUTORAS_SWEBENCH_REPO_CACHE',
        str(Path.home() / '.cache' / 'autoras_swebench' / 'repos'),
    )
)
REPO_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
SKIP_DIRS = {'.git', '__pycache__', 'node_modules', '.tox', '.venv', 'venv', 'env', 'build', 'dist', 'docs/_build'}
ALLOWED_SUFFIXES = {'.py', '.pyi'}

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

PATCH_REFINE_PROMPT = """Refine this SWE-bench patch conservatively.
If you are not confident that a change is necessary, keep the patch unchanged.
Do not invent edits, do not broaden scope, and do not touch unrelated files.
Prefer smaller edits over larger ones.
Return ONLY the final unified diff patch starting with `diff --git`.

Issue:
{issue}

Current patch:
{patch}
"""

PATCH_SELECT_PROMPT = """Multiple candidate patches were produced for the same SWE-bench issue.
Choose the single best patch. Return ONLY the chosen unified diff patch.

Issue:
{issue}

Candidates:
{candidates}
"""

PATCH_PROGRAMMER_PROMPT_SUFFIX = """
After producing the patch, treat it as an executable candidate and prepare it to be checked by the external SWE-bench execution harness.
Do not emit explanations; only return the final unified diff patch.
"""


def _run_git(args: List[str], cwd: Optional[Path] = None, timeout: int = 300) -> str:
    proc = subprocess.run(
        args,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or proc.stdout.strip() or f'git command failed: {args}')
    return proc.stdout


def _repo_cache_dir(repo: str) -> Path:
    return REPO_CACHE_ROOT / repo.replace('/', '__')


def _repo_urls(repo: str) -> List[str]:
    base = f'https://github.com/{repo}'
    return [base, f'https://ghfast.top/{base}', f'https://mirror.ghproxy.com/{base}']


def _has_commit(repo_dir: Path, commit: str) -> bool:
    try:
        _run_git(['git', 'cat-file', '-e', f'{commit}^{{commit}}'], cwd=repo_dir, timeout=30)
        return True
    except Exception:
        return False


def ensure_repo_commit(repo: str, commit: str) -> Path:
    repo_dir = _repo_cache_dir(repo)
    if not repo_dir.exists():
        last_err = None
        for url in _repo_urls(repo):
            try:
                _run_git(['git', 'clone', '--filter=blob:none', '--no-checkout', url, str(repo_dir)], timeout=600)
                last_err = None
                break
            except Exception as e:
                last_err = e
                if repo_dir.exists():
                    subprocess.run(['rm', '-rf', str(repo_dir)], check=False)
        if last_err is not None:
            raise RuntimeError(f'failed to clone {repo}: {last_err}')

    if not _has_commit(repo_dir, commit):
        last_err = None
        for fetch_cmd in [
            ['git', 'fetch', '--filter=blob:none', 'origin', commit, '--depth', '1'],
            ['git', 'fetch', 'origin', commit, '--depth', '1'],
            ['git', 'fetch', '--all', '--tags', '--prune'],
        ]:
            try:
                _run_git(fetch_cmd, cwd=repo_dir, timeout=600)
                if _has_commit(repo_dir, commit):
                    last_err = None
                    break
            except Exception as e:
                last_err = e
        if not _has_commit(repo_dir, commit):
            raise RuntimeError(f'commit {commit} unavailable for {repo}: {last_err}')
    return repo_dir


def _parse_question_payload(input_value: Any) -> Tuple[Dict[str, Any], Optional[str]]:
    if isinstance(input_value, dict):
        question = input_value.get('question', input_value)
        previous = input_value.get('previous')
    else:
        question = input_value
        previous = None

    if isinstance(question, dict):
        payload = question
    else:
        text = str(question)
        try:
            payload = json.loads(text)
        except Exception:
            payload = {'problem_statement': text}
    return payload, previous


def _parse_json_response(text: str) -> Dict[str, Any]:
    raw = str(text).strip()
    match = re.search(r'```(?:json)?\s*(.*?)```', raw, re.DOTALL)
    if match:
        raw = match.group(1).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find('{')
        end = raw.rfind('}')
        if start != -1 and end != -1:
            return json.loads(raw[start:end + 1])
        raise


def _list_candidate_files(repo_dir: Path, commit: str) -> List[str]:
    output = _run_git(['git', 'ls-tree', '-r', '--name-only', commit], cwd=repo_dir, timeout=120)
    files = []
    for line in output.splitlines():
        path = line.strip()
        if not path:
            continue
        parts = set(path.split('/'))
        if parts & SKIP_DIRS:
            continue
        if Path(path).suffix in ALLOWED_SUFFIXES:
            files.append(path)
    return files


def _rank_candidate_files(issue: str, files: List[str], top_k: int = 120) -> List[str]:
    tokens = {tok.lower() for tok in re.findall(r'[A-Za-z_]{3,}', issue)}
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
        score -= lower.count('test')
        scored.append((score, len(path), path))
    scored.sort(key=lambda x: (-x[0], x[1], x[2]))
    ranked = [path for _, _, path in scored[:top_k]]
    return ranked or files[:top_k]


def _get_file_content(repo_dir: Path, commit: str, file_path: str) -> str:
    return _run_git(['git', 'show', f'{commit}:{file_path}'], cwd=repo_dir, timeout=120)


def _extract_signatures_and_spans(source: str) -> Tuple[str, Dict[str, Tuple[int, int]]]:
    tree = ast.parse(source)
    lines: List[str] = []
    spans: Dict[str, Tuple[int, int]] = {}
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.ClassDef):
            lines.append(f'class {node.name}  # line {node.lineno}')
            spans[node.name] = (node.lineno, getattr(node, 'end_lineno', node.lineno))
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    name = f'{node.name}.{item.name}'
                    lines.append(f'    {name}  # line {item.lineno}')
                    spans[name] = (item.lineno, getattr(item, 'end_lineno', item.lineno))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            lines.append(f'{node.name}  # line {node.lineno}')
            spans[node.name] = (node.lineno, getattr(node, 'end_lineno', node.lineno))
    if not lines:
        lines.append('(no classes or functions found)')
    return '\n'.join(lines), spans


def _extract_target_snippet(source: str, start: int, end: int) -> str:
    lines = source.splitlines()
    start_idx = max(0, start - 1)
    end_idx = min(len(lines), end)
    return '\n'.join(f'{idx + 1:4d} | {lines[idx]}' for idx in range(start_idx, end_idx))


def _strip_fences(text: str) -> str:
    raw = str(text).strip()
    match = re.search(r'```(?:diff|patch)?\s*(.*?)```', raw, re.DOTALL)
    if match:
        return match.group(1).strip()
    return raw


def _extract_patch(text: str) -> str:
    raw = _strip_fences(text)
    idx = raw.find('diff --git ')
    return raw[idx:].strip() if idx != -1 else raw.strip()


async def _run_pipeline(llm: LLM, payload: Dict[str, Any], *, cot: bool = False, additional_info: str = "") -> Dict[str, Any]:
    issue = payload.get('problem_statement', '')
    repo = payload.get('repo', '')
    commit = payload.get('base_commit', '')
    repo_dir = ensure_repo_commit(repo, commit)
    candidates = _rank_candidate_files(issue, _list_candidate_files(repo_dir, commit))

    file_prompt = (FILE_LOCALIZE_COT_PROMPT if cot else FILE_LOCALIZE_PROMPT).format(
        issue=issue,
        candidate_files='\n'.join(candidates),
    )
    if additional_info:
        file_prompt += f'\n\nAdditional guidance: {additional_info}'
    file_resp = await llm.aask(file_prompt)
    file_data = _parse_json_response(file_resp)
    selected_file = file_data.get('selected_file') or (file_data.get('files') or [''])[0]
    if selected_file not in candidates:
        selected_file = candidates[0]

    source = _get_file_content(repo_dir, commit, selected_file)
    try:
        signatures, spans = _extract_signatures_and_spans(source)
    except SyntaxError:
        signatures, spans = '(unparseable python file)', {'<entire_file>': (1, len(source.splitlines()) or 1)}

    func_prompt = (FUNCTION_LOCALIZE_COT_PROMPT if cot else FUNCTION_LOCALIZE_PROMPT).format(
        issue=issue,
        file_path=selected_file,
        signatures=signatures,
    )
    if additional_info:
        func_prompt += f'\n\nAdditional guidance: {additional_info}'
    func_resp = await llm.aask(func_prompt)
    func_data = _parse_json_response(func_resp)
    target_name = func_data.get('target_name') or func_data.get('name') or next(iter(spans.keys()))
    if target_name not in spans:
        target_name = next(iter(spans.keys()))
    start, end = spans[target_name]
    snippet = _extract_target_snippet(source, start, end)

    patch_prompt = (PATCH_GENERATE_COT_PROMPT if cot else PATCH_GENERATE_PROMPT).format(
        repo=repo,
        issue=issue,
        file_path=selected_file,
        target_name=target_name,
        numbered_code=snippet,
    )
    if additional_info:
        patch_prompt += f'\n\nAdditional guidance: {additional_info}'
    patch_resp = await llm.aask(patch_prompt)
    return {
        'patch': _extract_patch(patch_resp),
        'selected_file': selected_file,
        'target_name': target_name,
        'file_reason': file_data.get('reason', ''),
        'function_reason': func_data.get('reason', ''),
        'prompt_used': '\n\n--- FILE LOCALIZE ---\n' + file_prompt + '\n\n--- FUNCTION LOCALIZE ---\n' + func_prompt + '\n\n--- PATCH GENERATE ---\n' + patch_prompt,
    }


class AGT_DIRECT:

    def __init__(self, llm: LLM):
        self.llm = llm
        self.additional_info = ''

    async def __call__(self, input: Any) -> Dict[str, Any]:
        payload, _ = _parse_question_payload(input)
        result = await _run_pipeline(self.llm, payload, cot=False, additional_info=self.additional_info)
        return {'response': result['patch'], 'prompt_used': result['prompt_used']}


class AGT_COT:


    def __init__(self, llm: LLM):
        self.llm = llm
        self.additional_info = ''

    async def __call__(self, input: Any) -> Dict[str, Any]:
        payload, _ = _parse_question_payload(input)
        result = await _run_pipeline(self.llm, payload, cot=True, additional_info=self.additional_info)
        return {'response': result['patch'], 'prompt_used': result['prompt_used']}


class AGT_PROGRAMMER:


    def __init__(self, llm: LLM):
        self.llm = llm
        self.additional_info = ''

    async def __call__(self, input: Any) -> Dict[str, Any]:
        payload, _ = _parse_question_payload(input)
        extra = self.additional_info
        if extra:
            extra += "\n\n"
        extra += PATCH_PROGRAMMER_PROMPT_SUFFIX.strip()
        result = await _run_pipeline(self.llm, payload, cot=True, additional_info=extra)
        execution_feedback = None
        if payload.get('instance_id') and payload.get('gold_patch'):
            from evaluation import evaluate_patch_prediction

            execution_feedback = await evaluate_patch_prediction(None, result['patch'], payload)
        return {
            'response': result['patch'],
            'prompt_used': result['prompt_used'],
            'execution_feedback': execution_feedback,
        }


class AGT_REFINE:

    def __init__(self, llm: LLM):
        self.llm = llm
        self.additional_info = ''

    async def __call__(self, input: Any) -> Dict[str, Any]:
        payload, previous = _parse_question_payload(input)
        issue = payload.get('problem_statement', '')
        patch = _extract_patch(previous or '')
        prompt = PATCH_REFINE_PROMPT.format(issue=issue, patch=patch)
        if self.additional_info:
            prompt += f'\n\nAdditional guidance: {self.additional_info}'
        response = await self.llm.aask(prompt)
        return {'response': _extract_patch(response), 'prompt_used': prompt}


class AGT_ENS:
    def __init__(self, llm: LLM):
        self.llm = llm
        self.additional_info = ''

    async def __call__(self, solutions: List[str] = None, problem: str = '', input: str = None, **kwargs) -> Dict[str, Any]:
        if solutions is None and input is not None:
            solutions = input if isinstance(input, list) else [input]
        elif solutions is None:
            solutions = []
        payload, _ = _parse_question_payload(problem)
        issue = payload.get('problem_statement', str(problem))
        candidates = '\n\n'.join(
            f'Candidate {i+1}:\n{_extract_patch(sol)}' for i, sol in enumerate(solutions)
        ) or 'No candidates provided.'
        prompt = PATCH_SELECT_PROMPT.format(issue=issue, candidates=candidates)
        if self.additional_info:
            prompt += f'\n\nAdditional guidance: {self.additional_info}'
        response = await self.llm.aask(prompt)
        return {'response': _extract_patch(response), 'prompt_used': prompt}


