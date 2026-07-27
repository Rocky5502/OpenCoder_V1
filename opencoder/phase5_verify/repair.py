"""Phase V, Step 13: Repair / Refine.

Sends the failed code + diagnostics back to the LLM for a focused
repair pass. The final repair loop revalidates the revised code without
rerunning retrieval.
"""
from __future__ import annotations

import re

from ..llm.client import LLMClient

_SYSTEM = (
    "You are repairing Python code that failed verification. Read the diagnostics, "
    "produce a corrected version. Return ONLY a single Python code block. If the "
    "original task is a missing-region completion, return only the repaired missing "
    "region, not the surrounding file."
)

_FENCE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)


def repair_code(
    code: str,
    diagnostics: str,
    llm: LLMClient,
    *,
    task: str | None = None,
    completion_mode: bool = False,
    expected_indent: str = "",
) -> str:
    prompt_parts = []
    if task:
        prompt_parts.append(f"# Original Task\n{task}")
    prompt_parts.append(f"# Failed Code\n```python\n{code}\n```")
    prompt_parts.append(
        f"# Diagnostics\n{diagnostics}\n\n"
        f"# Instruction\nReturn a corrected version that addresses the diagnostics."
    )
    if completion_mode:
        indent_desc = f"{len(expected_indent)} spaces" if expected_indent else "the prefix-implied indentation"
        prompt_parts.append(
            "# Completion Constraint\n"
            "Return only the missing middle region. Do not include the prefix code, "
            "suffix code, markdown commentary, tests, or a replacement full file. "
            f"Top-level statements in the missing region must use exactly {indent_desc}; "
            "nested blocks must add four spaces. If diagnostics mention indentation, "
            "fix indentation before changing behavior."
        )
    prompt = "\n\n".join(prompt_parts)
    resp = llm.complete_one(prompt, system=_SYSTEM, max_tokens=1200, temperature=0.2, return_logprobs=False)
    m = _FENCE.search(resp.text)
    return (m.group(1) if m else resp.text).strip()
