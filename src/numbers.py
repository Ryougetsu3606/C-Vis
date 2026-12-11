"""Restricted numeric answer parsing."""

import ast
from functools import lru_cache
import math
import operator
import re
import unicodedata

def _group(text, start):
    if start >= len(text) or text[start] != "{":
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{" and (i == 0 or text[i - 1] != "\\"):
            depth += 1
        elif text[i] == "}" and (i == 0 or text[i - 1] != "\\"):
            depth -= 1
            if depth == 0:
                return text[start + 1:i], i + 1
    return None


def _expression(value):
    text = unicodedata.normalize("NFKC", str(value)).strip().replace("−", "-").replace("π", "pi")
    # Normalize legacy mojibake for degree marks.
    text = text.replace("掳", "°")
    text = re.sub(r"\^\s*\{?\\circ\}?\s*T?", "", text)
    text = re.sub(r"°\s*T?", "", text)
    text = text.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    for command in ("frac", "sqrt"):
        for _ in range(30):
            match = re.search(r"\\" + command + r"\s*", text)
            if not match:
                break
            def argument(start):
                while start < len(text) and text[start].isspace():
                    start += 1
                group = _group(text, start)
                return group or ((text[start], start + 1) if start < len(text) and text[start].isdigit() else None)
            first = argument(match.end())
            if not first:
                return ""
            if command == "frac":
                second = argument(first[1])
                if not second:
                    return ""
                replacement, end = f"(({first[0]})/({second[0]}))", second[1]
            else:
                replacement, end = f"sqrt({first[0]})", first[1]
            text = text[:match.start()] + replacement + text[end:]
    text = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r"\1", text)
    text = text.replace("~", " ")
    text = re.sub(r"\\(?:left|right|,|!|;|:)", "", text)
    for old, new in ((r"\times", "*"), (r"\cdot", "*"), ("×", "*"), (r"\pi", "pi"),
                     ("^", "**"), (r"\(", ""), (r"\)", ""), (r"\[", ""), (r"\]", ""),
                     ("{", "("), ("}", ")"), ("$", ""), ("`", "")):
        text = text.replace(old, new)
    text = re.sub(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?", lambda m: m[0].replace(",", ""), text)
    text = re.sub(r"\\circ|°", "", text).replace(r"\%", "%")
    text = re.sub(r"(?<=[\d)])\s*%", "*(1/100)", text)
    text = re.sub(r"\s*(?:(?:square|cubic)\s+)?(?:units?|degrees?|radians?|centimeters?|centimetres?|millimeters?|meters?|metres?|kilometers?|litres?|liters?|cm|mm|km|kg|seconds?|minutes?|hours?|m|s)(?:\s*(?:\*\*|\^)?\s*\(?[23]\)?)?\s*$", "", text, flags=re.I)
    if re.fullmatch(r"[-+]?0+\d+", text.strip()):
        text = str(int(text))
    if text.count("=") == 1 and not re.search(r"[<>!]=" , text):
        left, right = text.split("=")
        if re.fullmatch(r"\s*(?:[A-Za-z_]+|[A-Za-z]\([A-Za-z]\))\s*", left):
            text = right
    text = re.sub(r"(?<=[\d)])\s*(?=[A-DF-Za-df-z(])", "*", text)
    text = re.sub(r"\bpi\s*(?=[A-Za-z(])", "pi*", text)
    text = re.sub(r"\b([a-df-z])\s*\(", r"\1*(", text)
    text = re.sub(r"(\d|\))\s*(?=pi\b|sqrt\()", r"\1*", text)
    return text.strip().rstrip(".")


@lru_cache(maxsize=8192)
def numeric_value(value):
    """Bounded numeric AST, without eval/sympify of model-produced strings."""
    expression = _expression(value)
    if not expression or len(expression) > 300:
        return None
    try:
        tree = ast.parse(expression, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 100:
            return None

        def visit(node):
            if isinstance(node, ast.Expression):
                return visit(node.body)
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                result = float(node.value)
            elif isinstance(node, ast.Name) and node.id in {"pi", "e"}:
                result = getattr(math, node.id)
            elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
                result = -visit(node.operand) if isinstance(node.op, ast.USub) else visit(node.operand)
            elif isinstance(node, ast.BinOp) and type(node.op) in {ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow}:
                left, right = visit(node.left), visit(node.right)
                if isinstance(node.op, ast.Pow) and abs(right) > 100:
                    raise ValueError("exponent too large")
                result = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
                          ast.Div: operator.truediv, ast.Pow: operator.pow}[type(node.op)](left, right)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sqrt" and len(node.args) == 1 and not node.keywords:
                result = math.sqrt(visit(node.args[0]))
            else:
                raise ValueError("not numeric")
            if not isinstance(result, (int, float)) or not math.isfinite(result) or abs(result) > 1e100:
                raise ValueError("not finite")
            return result
        return visit(tree)
    except (ArithmeticError, ValueError, TypeError, SyntaxError, RecursionError):
        return None
