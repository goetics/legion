"""Worktree scope enforcement and patch extraction."""

from legion.worktree.guard import check_worktree, clean_worktree, create_worktree_job, extract_patch
from legion.worktree.policy import WorktreeCheckResult, WorktreePatchResult, WorktreePolicy, WorktreeViolation

__all__ = [
    "WorktreeCheckResult",
    "WorktreePatchResult",
    "WorktreePolicy",
    "WorktreeViolation",
    "check_worktree",
    "clean_worktree",
    "create_worktree_job",
    "extract_patch",
]
