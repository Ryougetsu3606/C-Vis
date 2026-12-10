"""Propose, programmatically render, and vote on new visual questions."""

from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import os
from pathlib import Path
import random
import re
import subprocess

from PIL import Image

from .answers import majority, short_answer
from .inference import prompt, solver_request

GRID_PATTERNS = {
    "grid_path": r"grid[- _]path|maze|grid.{0,100}(?:path|start|goal)|(?:path|start|goal).{0,100}grid|迷宫|网格路径",
    "grid_tiling": r"grid[- _]tiling|tilings?|polyomino(?:es|s)?|tetromino(?:es|s)?|triomino(?:es|s)?|domino(?:es|s)?|tiles?.{0,100}cover|拼块|铺砖|铺满",
}
PROPOSAL = re.compile(r"\s*<plan>(.+?)</plan>\s*<question>(.+?)</question>\s*<answer>(.+?)</answer>\s*", re.S)
FENCED_PYTHON = re.compile(r"\s*```(?:python|py)?[ \t]*\n(.*?)\n```\s*", re.S)


def parse_proposal(response):
    result = PROPOSAL.fullmatch(response.rsplit("</think>", 1)[-1])
    if result:
        plan, question, answer = (value.strip() for value in result.groups())
        if plan and question and short_answer(answer):
            return plan, question
    return None


def render_request(case):
    category = case["category"].replace(" ", "_")
    plan = case["plan"]
    if category == "perception_and_puzzles":
        matched = [name for name, pattern in GRID_PATTERNS.items() if re.search(pattern, plan, re.I | re.S)]
        if len(matched) == 1:
            category = matched[0]
    template = prompt(f"templates/{category}.md")
    return [
        {"role": "system", "content": prompt("coder_system.md")},
        {"role": "user", "content": prompt("coder.md").format(plan=plan, template=template)},
    ]


def render_code(response, directory, config):
    code = FENCED_PYTHON.fullmatch(response.rsplit("</think>", 1)[-1])
    if code is None:
        return "Missing fenced Python code."
    directory.mkdir(parents=True, exist_ok=True)
    result = subprocess.run([
        "docker", "run", "--rm", "-i", "--pull=never", "--network=none", "--read-only",
        "--user", f"{os.getuid()}:{os.getgid()}", "--cap-drop=ALL",
        "--security-opt=no-new-privileges", "--pids-limit=64", "--memory=1g",
        "--log-driver=none", "--tmpfs", "/tmp:rw,nosuid,nodev,size=64m",
        "--mount", f"type=bind,src={directory.resolve()},dst=/output",
        "-e", "OUTPUT_IMAGE=/output/image.png", "-e", "HOME=/tmp", "-e", "MPLCONFIGDIR=/tmp",
        "-e", "MPLBACKEND=Agg", "-e", "OPENBLAS_NUM_THREADS=1",
        config["render_image"], "sh", "-c",
        'timeout -k 3s "$1" python -I - >/dev/null 2>/tmp/error; result=$?; '
        'tail -c 4096 /tmp/error >&2; exit "$result"',
        "render", str(config["render_timeout"]),
    ], input=code[1], text=True, encoding="utf-8", capture_output=True)
    if result.returncode in (125, 126, 127):
        raise RuntimeError(f"Docker failed to start the renderer: {result.stderr.strip()}")
    if result.returncode:
        return result.stderr.strip() or f"Renderer exit status {result.returncode}"
    target = directory / "image.png"
    try:
        if target.is_file() and not target.is_symlink() and target.stat().st_size <= 32 * 1024 * 1024:
            with Image.open(target) as image:
                if image.format == "PNG" and image.mode == "RGB":
                    image.load()
                    return None
    except (OSError, Image.DecompressionBombError):
        pass
    return "The script must save a readable RGB PNG to OUTPUT_IMAGE."


def render(generator, cases, output, config):
    ready = []
    pending = [(case, render_request(case)) for case in cases]
    repair = prompt("repair.md")
    with ThreadPoolExecutor(config["render_workers"]) as workers:
        for attempt in range(config["render_repairs"] + 1):
            if not pending:
                break
            requests = [request for _, request in pending]
            responses = [response for (response,) in generator.generate(requests)]
            directories = [output / str(case["id"]) / str(attempt) for case, _ in pending]
            jobs = [workers.submit(render_code, response, directory, config)
                    for response, directory in zip(responses, directories)]
            retry = []
            for (case, request), response, directory, job in zip(pending, responses, directories, jobs):
                error = job.result()
                if error is None:
                    ready.append(dict(case, image=str((directory / "image.png").resolve())))
                else:
                    retry.append((case, request[:2] + [
                        {"role": "assistant", "content": response or "(No script returned.)"},
                        {"role": "user", "content": repair.format(error=error)},
                    ]))
            pending = retry
    return sorted(ready, key=lambda case: case["id"])


def proposal_batches(quotas, batch_size, seed):
    pool = [cell for cell, count in quotas.items() for _ in range(count)]
    randomizer = random.Random(seed)
    while True:
        randomizer.shuffle(pool)
        for start in range(0, len(pool), batch_size):
            yield pool[start:start + batch_size]


def collect(generator, solver, quotas, bank, used, output, config, seed):
    accepted, known = [], set(used)
    budget = sum(quotas.values())
    proposer = prompt("proposer.md")
    proposer_system = prompt("proposer_system.md")
    solver_prompt = prompt("solver.md")
    batches = proposal_batches(quotas, config["batch_size"], seed)
    batch_size = config["batch_size"]
    eligible = iter(case for case in bank if quotas[case["category"], case["difficulty"]])
    candidate_id = 0
    while len(accepted) < budget:
        candidates = list(islice(eligible, batch_size))
        if candidates:
            known.update((case["plan"], case["question"]) for case in candidates)
        else:
            cells = next(batches)
            requests = [[{"role": "system", "content": proposer_system},
                         {"role": "user", "content": proposer.format(category=category, difficulty=difficulty)}]
                        for category, difficulty in cells]
            proposals = []
            for (category, difficulty), (response,) in zip(cells, generator.generate(requests, use_adapter=True)):
                proposal = parse_proposal(response)
                if proposal is None or proposal in known:
                    continue
                known.add(proposal)
                plan, question = proposal
                proposals.append(dict(id=candidate_id, category=category, difficulty=difficulty, plan=plan, question=question))
                candidate_id += 1
            candidates = render(generator, proposals, output, config)
        requests = [solver_request(case, solver_prompt) for case in candidates]
        for case, responses in zip(candidates, solver.generate(requests, n=config["votes"])):
            answer = majority(responses, config["agreement_band"])
            if answer is not None:
                accepted.append(dict(case, answer=answer))
        print(f"Accepted {min(len(accepted), budget)}/{budget} ({len(candidates)} candidates in this batch)", flush=True)
    return accepted[:budget], accepted[budget:]
