"""Answer normalization shared by voting, diagnosis, and GRPO."""

from collections import Counter
from decimal import Decimal, ROUND_HALF_UP, localcontext
import math
import re
import unicodedata

from .numbers import numeric_value


def normalize(value):
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    return " ".join(text.strip(" \t\n$").rstrip(".").split())


def tagged_answer(response):
    without_thought = response.rsplit("</think>", 1)[-1]
    answers = re.findall(r"<answer>([^<>]+)</answer>", without_thought, re.I)
    return answers[-1].strip() if answers else ""


def short_answer(answer):
    return (bool(answer) and len(answer) <= 80 and len(answer.split()) <= 8
            and not re.search(r"[,，、;；\n\r\t|\[\]<>]|\b(?:and|or)\b|以及|或者|或|&|[A-Za-z]\s*/\s*[A-Za-z]", answer, re.I))


def answer_key(answer, choices=()):
    normalized = normalize(answer)
    if not normalized:
        return None
    if choices:
        letter = re.fullmatch(r"(?:option\s+)?\(?([a-z])\)?\s*(?::.*)?", normalized)
        if letter and ord(letter[1]) - ord("a") < len(choices):
            return "choice", letter[1].upper()
        matching = [index for index, choice in enumerate(choices) if choice is not None and normalize(choice) == normalized]
        number = numeric_value(answer) if not matching else None
        if number is not None:
            matching = [index for index, choice in enumerate(choices)
                        if choice is not None and numeric_value(str(choice)) == number]
        if len(matching) == 1:
            return "choice", chr(ord("A") + matching[0])
        return None
    number = numeric_value(answer)
    return ("number", format(number, ".12g")) if number is not None else ("text", normalized)


def majority(responses, band, choices=()):
    votes = Counter()
    representatives = {}
    for response in responses:
        answer = tagged_answer(response)
        key = answer_key(answer, choices) if short_answer(answer) else None
        if key is not None:
            votes[key] += 1
            representatives.setdefault(key, key[1] if key[0] == "choice" else answer)
    leaders = votes.most_common(2)
    if not leaders:
        return None
    key, count = leaders[0]
    lower, upper = Decimal("0.5") - Decimal(str(band)), Decimal("0.5") + Decimal(str(band))
    agreement = Decimal(count) / len(responses)
    if lower <= agreement <= upper and (len(leaders) == 1 or count > leaders[1][1]):
        return representatives[key]
    return None


def matches(response, case):
    answer = tagged_answer(response)
    choices = case.get("choices", ())
    predicted = answer_key(answer, choices)
    if predicted is None:
        return False
    for gold in [case["answer"], *case.get("answer_aliases", ())]:
        target = answer_key(gold, choices)
        if predicted == target:
            return True
        if target and predicted[0] == target[0] == "number":
            if (precision := case.get("precision")) is not None:
                unit = Decimal(1).scaleb(-int(precision))
                with localcontext() as context:
                    context.prec = 120
                    if (Decimal(predicted[1]).quantize(unit, rounding=ROUND_HALF_UP)
                            == Decimal(target[1]).quantize(unit, rounding=ROUND_HALF_UP)):
                        return True
            elif math.isclose(float(predicted[1]), float(target[1]), rel_tol=1e-3, abs_tol=1e-3):
                return True
    return False
