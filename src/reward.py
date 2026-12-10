"""ms-swift reward for the majority-voted answer."""

from swift.rewards import ORM, orms

from src.answers import matches


class MajorityAccuracy(ORM):
    def __call__(self, completions, solution, **kwargs):
        return [float(matches(completion, {"answer": answer})) for completion, answer in zip(completions, solution)]


orms["cvis_majority"] = MajorityAccuracy
