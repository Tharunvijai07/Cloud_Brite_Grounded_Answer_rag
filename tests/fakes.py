"""Test doubles shared by the test modules."""


class FakeLLM:
    """Returns scripted answers in order (the last one repeats) and records prompts. No network."""

    def __init__(self, *answers):
        self.answers = list(answers) or ["The policy clauses above apply."]
        self.prompts = []
        self.last_used_fallback = False

    def generate_answer(self, prompt, system_instruction=""):
        self.prompts.append(prompt)
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


def cites(citations, clause_id):
    """True when any citation is for clause_id, in any version ("§4.3.2 (before ...)")."""
    return any(c == f"§{clause_id}" or c.startswith(f"§{clause_id} ") for c in citations)
