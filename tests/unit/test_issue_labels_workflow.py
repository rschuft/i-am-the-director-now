"""The label "in progress" leaves an issue when it closes (``.github/workflows/issue-labels.yml``).

The workflow runs on GitHub; here its file is read: what starts it, the rights it gets, that it uses no action from
anyone else, and that the issue's number reaches its script through ``env`` (text from an event written straight into
a script could run as code).
"""

from __future__ import annotations

from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "issue-labels.yml"
FLOW = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _job() -> dict:
    (job,) = FLOW["jobs"].values()
    return job


def test_it_runs_when_an_issue_closes_with_only_the_right_to_edit_issues() -> None:
    assert FLOW[True] == {"issues": {"types": ["closed"]}}  # YAML 1.1 reads the key "on" as True
    assert FLOW["permissions"] == {}
    assert _job()["permissions"] == {"issues": "write"}


def test_it_uses_no_action_from_anyone_else() -> None:
    assert all("uses" not in step for step in _job()["steps"])


def test_the_issue_number_reaches_the_script_through_env_only() -> None:
    (step,) = [step for step in _job()["steps"] if "run" in step]
    assert "${{" not in step["run"] and "$NUMBER" in step["run"]
    assert step["env"]["NUMBER"].replace(" ", "") == "${{github.event.issue.number}}"
    assert step["env"]["GH_TOKEN"].replace(" ", "") == "${{github.token}}"


def test_an_issue_without_the_label_is_left_alone() -> None:
    """The job runs only when the closed issue has the label, so a missing label is never an error."""
    assert _job()["if"].replace(" ", "") == "contains(github.event.issue.labels.*.name,'inprogress')"
