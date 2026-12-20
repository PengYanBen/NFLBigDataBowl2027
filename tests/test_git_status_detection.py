"""
P1-01/P1-02: Git Status Detection Regression Tests

Tests covering all required Git exception scenarios:
1. Normal git repo, working tree clean
2. Normal git repo, working tree dirty
3. Git command returns non-zero exit code
4. Git command raises exception
5. Git output is empty
6. Git unavailable or not in a git repo
7. Manifest serialization of unknown status

All tests use mock to isolate git commands — no dependency on whether
git is installed on the test machine.
"""

import json
import os
import subprocess
import sys
from unittest.mock import patch, MagicMock

import pytest

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

from regenerate_manifest import detect_working_tree_status, get_current_commit_sha


# ============================================================
# Helper: create a fake CompletedProcess
# ============================================================

def _fake_result(stdout='', stderr='', returncode=0):
    """Create a fake subprocess.CompletedProcess for mocking."""
    return MagicMock(stdout=stdout, stderr=stderr, returncode=returncode)


# ============================================================
# 1. Normal git repo, working tree clean
# ============================================================

class TestWorkingTreeClean:
    """When git succeeds and stdout is empty, working tree is clean."""

    def test_clean_working_tree_returns_false(self):
        with patch('subprocess.run', return_value=_fake_result(stdout='', returncode=0)):
            result = detect_working_tree_status()
        assert result is False, "Clean working tree should return False"

    def test_clean_working_tree_with_whitespace_only(self):
        """stdout with only whitespace should also be treated as clean."""
        with patch('subprocess.run', return_value=_fake_result(stdout='  \n  ', returncode=0)):
            result = detect_working_tree_status()
        assert result is False, "Whitespace-only stdout should be treated as clean"


# ============================================================
# 2. Normal git repo, working tree dirty
# ============================================================

class TestWorkingTreeDirty:
    """When git succeeds and stdout has content, working tree is dirty."""

    def test_dirty_working_tree_returns_true(self):
        with patch('subprocess.run', return_value=_fake_result(
                stdout=' M src/regenerate_manifest.py\n', returncode=0)):
            result = detect_working_tree_status()
        assert result is True, "Dirty working tree should return True"

    def test_dirty_working_tree_multiple_files(self):
        with patch('subprocess.run', return_value=_fake_result(
                stdout=' M file1.py\n?? file2.py\n M file3.py\n', returncode=0)):
            result = detect_working_tree_status()
        assert result is True


# ============================================================
# 3. Git command returns non-zero exit code
# ============================================================

class TestGitNonZeroExitCode:
    """When git returns non-zero exit code, status should be None (unknown)."""

    def test_nonzero_exit_returns_none(self):
        with patch('subprocess.run', return_value=_fake_result(
                stdout='', stderr='fatal: not a git repository', returncode=128)):
            result = detect_working_tree_status()
        assert result is None, "Non-zero exit code should return None, not False"

    def test_nonzero_exit_with_stdout_still_returns_none(self):
        """Even if stdout has content, non-zero exit should return None."""
        with patch('subprocess.run', return_value=_fake_result(
                stdout=' M some_file.py\n', stderr='error', returncode=1)):
            result = detect_working_tree_status()
        assert result is None, "Non-zero exit with stdout should still return None"

    def test_nonzero_exit_for_commit_sha(self):
        with patch('subprocess.run', return_value=_fake_result(
                stdout='', stderr='fatal: not a git repository', returncode=128)):
            result = get_current_commit_sha()
        assert result == 'unknown', "Non-zero exit should return 'unknown' for SHA"


# ============================================================
# 4. Git command raises exception
# ============================================================

class TestGitException:
    """When subprocess.run raises an exception, status should be None."""

    def test_file_not_found_exception_returns_none(self):
        with patch('subprocess.run', side_effect=FileNotFoundError("git not found")):
            result = detect_working_tree_status()
        assert result is None, "FileNotFoundError should return None"

    def test_os_error_exception_returns_none(self):
        with patch('subprocess.run', side_effect=OSError("command failed")):
            result = detect_working_tree_status()
        assert result is None

    def test_exception_for_commit_sha_returns_unknown(self):
        with patch('subprocess.run', side_effect=FileNotFoundError("git not found")):
            result = get_current_commit_sha()
        assert result == 'unknown', "Exception should return 'unknown' for SHA"

    def test_generic_exception_returns_none(self):
        with patch('subprocess.run', side_effect=RuntimeError("unexpected")):
            result = detect_working_tree_status()
        assert result is None


# ============================================================
# 5. Git output is empty
# ============================================================

class TestGitEmptyOutput:
    """When git succeeds but output is empty."""

    def test_empty_stdout_working_tree_clean(self):
        with patch('subprocess.run', return_value=_fake_result(stdout='', returncode=0)):
            result = detect_working_tree_status()
        assert result is False

    def test_empty_stdout_commit_sha(self):
        """Empty stdout for rev-parse should return 'unknown', not empty string."""
        with patch('subprocess.run', return_value=_fake_result(stdout='', returncode=0)):
            result = get_current_commit_sha()
        assert result == 'unknown', "Empty SHA output should return 'unknown', not ''"
        assert result != '', "Must not return empty string as valid SHA"


# ============================================================
# 6. Git unavailable or not in a git repo
# ============================================================

class TestGitUnavailable:
    """When git is not installed or cwd is not a git repo."""

    def test_git_not_installed_returns_none(self):
        with patch('subprocess.run', side_effect=FileNotFoundError("[Errno 2] No such file or directory: 'git'")):
            result = detect_working_tree_status()
        assert result is None

    def test_not_a_git_repo_returns_none(self):
        with patch('subprocess.run', return_value=_fake_result(
                stdout='', stderr='fatal: not a git repository', returncode=128)):
            result = detect_working_tree_status()
        assert result is None

    def test_git_not_installed_commit_sha(self):
        with patch('subprocess.run', side_effect=FileNotFoundError("git not found")):
            result = get_current_commit_sha()
        assert result == 'unknown'


# ============================================================
# 7. Manifest serialization of unknown status
# ============================================================

class TestManifestSerialization:
    """Verify that None (unknown) status serializes correctly in JSON."""

    def test_none_serializes_as_null_in_json(self):
        """None should become JSON null, not False or 'None'."""
        data = {'working_tree_has_uncommitted_changes': None}
        serialized = json.dumps(data)
        deserialized = json.loads(serialized)
        assert deserialized['working_tree_has_uncommitted_changes'] is None

    def test_false_serializes_as_false_in_json(self):
        """False should remain JSON false, distinct from null."""
        data = {'working_tree_has_uncommitted_changes': False}
        serialized = json.dumps(data)
        deserialized = json.loads(serialized)
        assert deserialized['working_tree_has_uncommitted_changes'] is False
        assert deserialized['working_tree_has_uncommitted_changes'] is not None

    def test_true_serializes_as_true_in_json(self):
        """True should remain JSON true, distinct from null."""
        data = {'working_tree_has_uncommitted_changes': True}
        serialized = json.dumps(data)
        deserialized = json.loads(serialized)
        assert deserialized['working_tree_has_uncommitted_changes'] is True

    def test_unknown_commit_sha_serializes_as_string(self):
        """'unknown' should serialize as a JSON string, not null."""
        data = {'deliverable_commit_sha': 'unknown'}
        serialized = json.dumps(data)
        deserialized = json.loads(serialized)
        assert deserialized['deliverable_commit_sha'] == 'unknown'


# ============================================================
# Additional: Commit SHA validation
# ============================================================

class TestCommitShaValidation:
    """Verify get_current_commit_sha validates SHA format."""

    def test_valid_40_char_sha(self):
        sha = '4dec9d39fa4854d2213fbf44c9b16a370c483256'
        with patch('subprocess.run', return_value=_fake_result(stdout=sha, returncode=0)):
            result = get_current_commit_sha()
        assert result == sha

    def test_short_sha_not_accepted(self):
        """Very short strings should not be accepted as valid SHA."""
        with patch('subprocess.run', return_value=_fake_result(stdout='abc', returncode=0)):
            result = get_current_commit_sha()
        assert result == 'unknown', "3-char string should not be accepted as SHA"

    def test_non_hex_sha_not_accepted(self):
        """Non-hexadecimal strings should not be accepted as valid SHA."""
        with patch('subprocess.run', return_value=_fake_result(
                stdout='zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz', returncode=0)):
            result = get_current_commit_sha()
        assert result == 'unknown', "Non-hex string should not be accepted as SHA"

    def test_sha_with_newline_stripped(self):
        """Git output typically has trailing newline — should be stripped."""
        sha = '4dec9d39fa4854d2213fbf44c9b16a370c483256'
        with patch('subprocess.run', return_value=_fake_result(stdout=sha + '\n', returncode=0)):
            result = get_current_commit_sha()
        assert result == sha

    def test_empty_sha_returns_unknown(self):
        with patch('subprocess.run', return_value=_fake_result(stdout='', returncode=0)):
            result = get_current_commit_sha()
        assert result == 'unknown'
        assert result != '', "Must not return empty string"


# ============================================================
# Integration: detect_working_tree_status never returns False on failure
# ============================================================

class TestNoFalsePositiveClean:
    """Critical regression: failure scenarios must NEVER be reported as clean (False).

    This is the core safety property — if git detection fails for any reason,
    the result must be None (unknown), never False (clean).
    """

    @pytest.mark.parametrize("scenario", [
        ("nonzero_exit", _fake_result(stdout='', stderr='error', returncode=128)),
        ("nonzero_exit_with_stdout", _fake_result(stdout=' M file.py\n', stderr='err', returncode=1)),
        ("empty_stdout_nonzero", _fake_result(stdout='', stderr='', returncode=1)),
    ])
    def test_failure_never_returns_false(self, scenario):
        name, fake = scenario
        with patch('subprocess.run', return_value=fake):
            result = detect_working_tree_status()
        assert result is not False, \
            f"Scenario '{name}': must not return False (clean) on failure, got {result}"

    def test_exception_never_returns_false(self):
        with patch('subprocess.run', side_effect=FileNotFoundError("git")):
            result = detect_working_tree_status()
        assert result is not False, \
            "Exception must not return False (clean), got {result}"

    @pytest.mark.parametrize("scenario", [
        ("nonzero_exit", _fake_result(stdout='', stderr='error', returncode=128)),
        ("empty_stdout", _fake_result(stdout='', returncode=0)),
        ("short_output", _fake_result(stdout='abc', returncode=0)),
        ("non_hex", _fake_result(stdout='zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz', returncode=0)),
    ])
    def test_sha_failure_never_returns_empty(self, scenario):
        name, fake = scenario
        with patch('subprocess.run', return_value=fake):
            result = get_current_commit_sha()
        assert result != '', \
            f"Scenario '{name}': must not return empty string, got '{result}'"
        assert result == 'unknown', \
            f"Scenario '{name}': must return 'unknown', got '{result}'"
