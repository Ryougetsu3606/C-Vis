"""Prepare the seven benchmark splits and evaluate a Solver."""

import argparse
import ast
from functools import lru_cache
from itertools import islice
import json
import operator
import os
from pathlib import Path
import re
import string

import sympy as sp
import yaml

from .answers import answer_key, matches, tagged_answer
from .data import read_rows, write_rows
from .inference import Inference, prompt, solver_request
from .numbers import _expression
from .training import last_checkpoint

BENCHMARKS = {
    "mathvision": ("MathLLMs/MathVision", None, "testmini"),
    "mathvista": ("AI4Math/MathVista", None, "testmini"),
    "mathverse": ("AI4Math/MathVerse", "testmini", "testmini"),
    "mmmu": ("MMMU/MMMU", None, "validation"),
    "mmstar": ("Lin-Chen/MMStar", None, "val"),
    "visualpuzzles": ("neulab/VisualPuzzles", None, "train"),
    "visnumbench": ("GML-FMGroup/VisNumBench", None, "train"),
}
LETTERS = string.ascii_uppercase
CHOICE_MARKER = re.compile(r"(?<!\S)(?:\(([A-H])\)|([A-H])[.):])\s*", re.I)


def choices_in(question):
    markers = list(CHOICE_MARKER.finditer(question))
    labels = "".join((match[1] or match[2]).upper() for match in markers)
    if len(markers) >= 2 and labels == LETTERS[:len(markers)]:
        return [question[mark.end():next_mark.start()].strip().removesuffix(",").rstrip()
                for mark, next_mark in zip(markers, markers[1:])] + [question[markers[-1].end():].strip()]
    return []


def with_choices(question, choices):
    return "\n".join([question, *(f"({letter}) {choice}" for letter, choice in zip(LETTERS, choices))])


def benchmark_case(name, row, verse_choices):
    question = str(row["question"]).strip()
    answer = str(row["answer"]).strip()
    choices, precision = [], None
    images = {1: row.get("decoded_image") or row.get("image")}
    if name == "mathvision":
        choices = row["options"] or []
        question = with_choices(question, choices)
    elif name == "mathvista":
        choices = row.get("choices") or []
        question = with_choices(question, choices)
        if answer in choices:
            answer = LETTERS[choices.index(answer)]
        elif row.get("answer_type") == "float" and not choices:
            precision = row["precision"]
    elif name == "mathverse":
        question = row.get("question_for_eval") or question or row["query_wo"]
        if row["question_type"] == "multi-choice":
            choices = verse_choices.get(str(row["problem_index"])) or [None] * 8
    elif name == "mmmu":
        if row["question_type"] == "multiple-choice":
            options = row["options"]
            choices = ast.literal_eval(options) if isinstance(options, str) else options
        question = with_choices(question, choices)
        images = {i: row.get(f"image_{i}") for i in range(1, 8)}
    elif name == "visualpuzzles":
        options = row["options"] or []
        question = with_choices(question, options)
        choices = options or [None] * 4
    elif name == "visnumbench":
        question = f"{question}\n{row['option']}"
        choices = choices_in(row["option"]) or [None] * 4
        gold = re.match(r"^\(([A-H])\)", answer, re.I)
        if gold:
            answer = gold[1].upper()
    else:
        choices = choices_in(question) or [None] * 4
    case = {"question": question, "answer": answer}
    if choices:
        case["choices"] = choices
    if precision is not None:
        case["precision"] = precision
    return case, {index: image for index, image in images.items() if image is not None}


def prepare(root):
    from datasets import get_dataset_config_names, load_dataset

    for name, (repo, subset, split) in BENCHMARKS.items():
        folders = root / name
        (folders / "images").mkdir(parents=True, exist_ok=True)
        subsets = get_dataset_config_names(repo, token=False) if name == "mmmu" else [subset]
        cases = []
        for subject in subsets:
            data = load_dataset(repo, subject, split=split, token=False)
            verse_choices = {}
            if name == "mathverse":
                for problem, question in zip(data["problem_index"], data["question"]):
                    if choices := choices_in(question):
                        verse_choices.setdefault(str(problem), choices)
            for row in data:
                case, images = benchmark_case(name, row, verse_choices)
                case["images"], case["image_indices"] = [], list(images)
                for index, image in images.items():
                    filename = f"images/{len(cases):05d}_{index}.png"
                    image.convert("RGB").save(folders / filename)
                    case["images"].append(filename)
                cases.append(case)
        write_rows(folders / "cases.jsonl", cases)
        print(f"{name}: {len(cases)} cases", flush=True)


def evaluate(base, solver, root, output, gpus, config):
    size = config.get("evaluation", {}).get("batch_size", 128)
    instruction = prompt("solver.md")
    report = {}
    models = (("solver", solver),)
    if base is not None:
        models = (("base", base), *models)
    for role, model in models:
        scores = {}
        with Inference(gpus, model, config["inference"], config["seed"]) as engine:
            for name in BENCHMARKS:
                cases = read_rows(Path(root) / name / "cases.jsonl")
                hits = total = 0
                while batch := list(islice(cases, size)):
                    requests = [solver_request(case, instruction) for case in batch]
                    for case, (response,) in zip(batch, engine.generate(requests)):
                        hits += benchmark_matches(response, case)
                    total += len(batch)
                scores[name] = {"correct": hits, "total": total, "accuracy": hits / total}
                print(f"{role} {name}: {hits}/{total}", flush=True)
        report[role] = {"benchmarks": scores, "average": sum(score["accuracy"] for score in scores.values()) / len(scores)}
    output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


@lru_cache(maxsize=4096)
def _symbolic(value):
    """Build SymPy objects from a small AST whitelist, never sympify/eval a string."""
    text = _expression(value)
    if text.count("=") == 1 and not re.search(r"[<>!]=", text):
        left, right = text.split("=")
        text = f"({left})-({right})"
    if not text or len(text) > 200:
        return None
    try:
        tree = ast.parse(text, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 60:
            return None

        def visit(node):
            if isinstance(node, ast.Expression):
                return visit(node.body)
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                return sp.Rational(str(node.value))
            if isinstance(node, ast.Name):
                if node.id in {"pi", "e"}:
                    return sp.pi if node.id == "pi" else sp.E
                if re.fullmatch(r"[a-z]", node.id):
                    return sp.Symbol(node.id, real=True)
            if isinstance(node, ast.Tuple):
                return sp.Tuple(*(visit(item) for item in node.elts))
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
                return -visit(node.operand) if isinstance(node.op, ast.USub) else visit(node.operand)
            if isinstance(node, ast.BinOp) and type(node.op) in {ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow}:
                left, right = visit(node.left), visit(node.right)
                if isinstance(node.op, ast.Pow) and (not right.is_number or abs(right) > 6):
                    raise ValueError("unsupported symbolic exponent")
                return {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
                        ast.Div: operator.truediv, ast.Pow: operator.pow}[type(node.op)](left, right)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sqrt" and len(node.args) == 1 and not node.keywords:
                return sp.sqrt(visit(node.args[0]))
            raise ValueError("unsupported symbolic syntax")

        return visit(tree)
    except (ArithmeticError, TypeError, ValueError, SyntaxError, RecursionError):
        return None


def symbolic_match(pred, gt):
    p, g = _symbolic(str(pred)), _symbolic(str(gt))
    if p is None or g is None:
        return False
    if isinstance(p, sp.Tuple) or isinstance(g, sp.Tuple):
        return isinstance(p, sp.Tuple) and isinstance(g, sp.Tuple) and len(p) == len(g) and all(
            sp.simplify(a - b) == 0 for a, b in zip(p, g))
    return sp.simplify(p - g) == 0

def benchmark_matches(response, case):
    if matches(response, case):
        return True
    if case.get("choices"):
        return False
    answer = tagged_answer(response)
    predicted = answer_key(answer)
    if predicted is None:
        return False
    for gold in [case["answer"], *case.get("answer_aliases", ())]:
        target = answer_key(gold)
        if target and predicted[0] == target[0] == "number":
            continue
        if symbolic_match(answer, str(gold)):
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("evaluate", "prepare-eval"), default="evaluate")
    parser.add_argument("--backbone", help="Also evaluate this backbone from config.yaml as the baseline")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config.yaml")
    parser.add_argument("--model", "--checkpoint", type=Path, help="Path to the Solver model directory")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = config_path.parent
    benchmarks = root / config.get("evaluation", {}).get("root", "data/benchmarks")
    if args.action == "prepare-eval":
        prepare(benchmarks)
        return

    base = None
    if args.backbone:
        settings = config["models"][args.backbone]
        base = settings["base"]
        if (base_dir := settings.get("base_dir")) and (root / base_dir).exists():
            base = str(root / base_dir)
        output = root / settings["output"]
        model = args.model or last_checkpoint(output / f"round_{config['rounds']:02d}" / "solver")
    elif args.model:
        model = args.model.resolve()
        output = root / "runs" / "evaluation" / model.name
    else:
        parser.error("Pass --model /path/to/model or select a saved run with --backbone.")

    gpus = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(config["gpus"])))).split(",")
    evaluate(base, str(model.resolve()), benchmarks, output, gpus, config)


if __name__ == "__main__":
    main()
