# Benchmark Manifests

OpenCoder does not redistribute the benchmark datasets. Obtain each benchmark
from its official source and comply with its license and repository licenses.
The CLI consumes one normalized JSON object per line.

## RepoExec

Use `--dataset repoexec`. The loader recognizes `task_id`, `instruction` or
`target_function_prompt`, `repo_path`, `solution`, `test`, and optional
`current_file` fields.

## CoderEval

Use `--dataset codereval`. The loader recognizes `_id` or `id`, `docstring`,
`nl`, or `prompt`, `project_path`, `code`, `tests`, and optional
`current_file` fields. Project-level execution requires the corresponding
repository and test metadata.

## ExecRepoBench

Use `--dataset execrepobench`. The loader recognizes `task_id`, `prefix_code`,
`middle_code`, `suffix_code`, `file_name`, `context_code`, and executable-test
metadata. OpenCoder treats prefix/suffix records as missing-region completion
tasks.

Repository and test locations in local manifests should be supplied by the
user at run time. Do not commit local benchmark copies, generated model
responses, or machine-specific paths to a public fork.
