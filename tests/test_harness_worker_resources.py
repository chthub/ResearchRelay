"""Worker start facts from synthetic proc and cgroup files."""

import os

import pytest

from researchrelay.harness import worker_resources


@pytest.fixture
def proc(tmp_path):
    proc = tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    (proc / "meminfo").write_text("MemTotal:  32768000 kB\nMemFree:  5000 kB\n")
    return proc


def v2_limit(folder, limit):
    (folder / "memory.max").write_text(f"{limit}\n")
    (folder / "memory.stat").write_text("anon 0\nshmem 0\n")


@pytest.mark.parametrize("limited", [True, False])
def test_memory_capacity_from_v2_ancestors_or_physical(proc, tmp_path, limited):
    mount = tmp_path / "cgroup"
    parent = mount / "job"
    leaf = parent / "step" / "task"
    leaf.mkdir(parents=True)
    (proc / "self/cgroup").write_text("0::/job/step/task\n")
    v2_limit(mount, "max")
    v2_limit(parent, 8 * 2**30 if limited else "max")
    v2_limit(leaf.parent, "max")
    v2_limit(leaf, 16 * 2**30 if limited else "max")
    expected = (8 * 2**30, True) if limited else (32768000 * 1024, False)
    assert worker_resources.memory_capacity(proc, mount) == expected


def test_memory_capacity_from_container_subtree_mount(proc, tmp_path):
    mount = tmp_path / "container memory"
    leaf = mount / "task"
    leaf.mkdir(parents=True)
    (proc / "self/cgroup").write_text("0::/container/task\n")
    escaped = str(mount).replace(" ", "\\040")
    (proc / "self/mountinfo").write_text(
        f"30 25 0:26 /container {escaped} ro - cgroup2 cgroup rw\n"
    )
    v2_limit(mount, 2**30)
    v2_limit(leaf, "max")
    assert worker_resources.memory_capacity(proc, mount) == (2**30, True)


@pytest.mark.parametrize("limited", [True, False])
def test_memory_capacity_from_v1_ancestors_ignores_unlimited(proc, tmp_path, limited):
    mount = tmp_path / "memory"
    job = mount / "job"
    task = job / "task"
    task.mkdir(parents=True)
    (proc / "self/cgroup").write_text("5:cpu:/elsewhere\n4:memory:/job/task\n")
    (proc / "self/mountinfo").write_text(f"30 25 0:26 / {mount} rw - cgroup cgroup rw,memory\n")
    unlimited = 2**63 - os.sysconf("SC_PAGE_SIZE")
    (mount / "memory.limit_in_bytes").write_text(f"{unlimited}\n")
    (job / "memory.limit_in_bytes").write_text(f"{2**30 if limited else unlimited}\n")
    (task / "memory.limit_in_bytes").write_text(f"{2**31 if limited else unlimited}\n")
    expected = (2**30, True) if limited else (32768000 * 1024, False)
    assert worker_resources.memory_capacity(proc, tmp_path / "cgroup") == expected


def test_memory_capacity_without_readable_cgroups_or_meminfo(proc, tmp_path):
    mount = tmp_path / "cgroup"
    assert worker_resources.memory_capacity(proc, mount) == (32768000 * 1024, False)
    (proc / "meminfo").unlink()
    assert worker_resources.memory_capacity(proc, mount) == (None, False)


def test_worker_resource_message_omits_unavailable_facts(monkeypatch):
    def no_affinity(_):
        raise OSError("affinity unavailable")

    monkeypatch.setattr(worker_resources.os, "sched_getaffinity", no_affinity)
    monkeypatch.setattr(worker_resources, "memory_capacity", lambda: (None, False))
    assert worker_resources.worker_resource_message(3) == "Configured parallel workers: 3."
