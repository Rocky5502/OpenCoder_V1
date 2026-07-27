"""Run OpenCoder's pipeline plumbing without credentials or network calls."""
from __future__ import annotations

import tempfile

from opencoder.data import Example
from opencoder.pipeline import Pipeline, PipelineConfig


def main() -> None:
    stub = '''def reverse(input_string):
    """Return the characters of a valid string in reverse order."""
'''
    reference = '''def reverse(input_string):
    """Return the characters of a valid string in reverse order."""
    if not is_string(input_string):
        raise InvalidInputError(input_string)

    return input_string[::-1]
'''
    context = '''
class InvalidInputError(ValueError):
    pass


def is_string(value):
    return isinstance(value, str)
'''
    example = Example(
        id="offline-demo",
        query=(
            "Complete the Python function from this repository. "
            "Return the complete target function definition.\n\n"
            f"# Function Stub\n```python\n{stub}```"
        ),
        repo_root=None,
        reference_code=reference,
        raw={"context_code": [["helpers.py", context]]},
    )
    with tempfile.TemporaryDirectory(prefix="opencoder-demo-") as cache_dir:
        config = PipelineConfig(
            llm_backend="offline",
            llm_model="offline-heuristic",
            cache_dir=cache_dir,
        )
        pipeline = Pipeline(config)
        _, retrievers = pipeline.index_example(example, describe_limit=20)
        result = pipeline.run(example, retrievers)
    print(f"example={result.example_id}")
    print(f"correctness_mode={result.correctness_mode}")
    print(f"selected_output_passed={result.test_report.get('passed')}")
    print(f"aggregate_uncertainty={result.uncertainty_trace['aggregate']:.3f}")


if __name__ == "__main__":
    main()
