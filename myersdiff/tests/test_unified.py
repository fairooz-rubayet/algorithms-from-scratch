"""Tests for unified-diff rendering and statistics."""
import pytest

from myersdiff import diff_stats, myers_diff, unified_diff


def hunk_headers(text):
    return [ln for ln in text.splitlines() if ln.startswith("@@")]


class TestUnifiedDiff:
    def test_identical_is_empty(self):
        assert unified_diff(myers_diff(["a", "b"], ["a", "b"])) == ""

    def test_middle_change_context1(self):
        a = ["1", "2", "3", "4", "5"]
        b = ["1", "2", "three", "4", "5"]
        text = unified_diff(myers_diff(a, b), "a/f", "b/f", context=1)
        assert text == (
            "--- a/f\n"
            "+++ b/f\n"
            "@@ -2,3 +2,3 @@\n"
            " 2\n"
            "-3\n"
            "+three\n"
            " 4\n"
        )

    def test_empty_old_file(self):
        text = unified_diff(myers_diff([], ["x"]), context=3)
        assert "@@ -0,0 +1,1 @@" in text
        assert "+x" in text

    def test_empty_new_file(self):
        text = unified_diff(myers_diff(["x"], []), context=3)
        assert "@@ -1,1 +0,0 @@" in text
        assert "-x" in text

    def test_change_at_start_clips_context(self):
        a = ["x", "b", "c", "d"]
        b = ["y", "b", "c", "d"]
        text = unified_diff(myers_diff(a, b), context=3)
        assert "@@ -1,4 +1,4 @@" in text

    def test_two_far_changes_two_hunks_context0(self):
        a = ["%d" % i for i in range(20)]
        b = list(a)
        b[2] = "X"
        b[17] = "Y"
        text = unified_diff(myers_diff(a, b), context=0)
        assert len(hunk_headers(text)) == 2

    def test_close_changes_merge_into_one_hunk(self):
        a = ["%d" % i for i in range(20)]
        b = list(a)
        b[5] = "X"
        b[9] = "Y"
        text = unified_diff(myers_diff(a, b), context=3)
        assert len(hunk_headers(text)) == 1

    def test_pure_insertion_counts(self):
        a = ["a", "b"]
        b = ["a", "x", "y", "b"]
        text = unified_diff(myers_diff(a, b), context=3)
        assert "@@ -1,2 +1,4 @@" in text

    def test_headers_match_op_counts(self):
        a = ["l%d" % i for i in range(30)]
        b = list(a)
        del b[10:13]
        b.insert(20, "new1")
        b.insert(21, "new2")
        text = unified_diff(myers_diff(a, b), context=2)
        for header in hunk_headers(text):
            parts = header.split()
            old_count = int(parts[1].split(",")[1])
            new_count = int(parts[2].split(",")[1])
            assert old_count > 0 and new_count > 0


class TestStats:
    def test_counts(self):
        ops = myers_diff(["a", "b", "c"], ["a", "x", "c", "d"])
        stats = diff_stats(ops)
        assert stats.added == 2
        assert stats.removed == 1
        assert stats.unchanged == 2
        assert stats.distance == 3
        assert "added=2" in str(stats)

    def test_stats_identical(self):
        stats = diff_stats(myers_diff(["a"], ["a"]))
        assert stats.added == stats.removed == stats.distance == 0
        assert stats.unchanged == 1
