"""With explicit approval, submit one CUDA smoke job through the harness GPU backend."""

import argparse
import json
import re
import time
from pathlib import Path

from researchrelay.agentbox import RestrictedMount
from researchrelay.harness.gpu import GPUJobs
from researchrelay.harness.gpu_backends import memory_mib
from researchrelay.harness.gpu_config import validate_gpu

PROBE = """\
import os
from pathlib import Path
import re
import stat

import torch

assert Path('/inputs/data/smoke').read_text() == 'public input\\n'
assert Path.cwd() == Path('/work/worker_reviewer1')
assert not Path('/run/relay-model.sock').exists()
assert not Path('/run/relay-proxy.sock').exists()
assert not Path('/inputs/private').exists()
assert not Path('/pi/auth.json').exists()
assert os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-')
visible = [p.name for p in Path('/dev').iterdir() if re.fullmatch(r'nvidia[0-9]+', p.name)]
assert len(visible) == 1, visible
for node in [*visible, 'nvidiactl', 'nvidia-uvm']:
    assert stat.S_ISCHR(Path('/dev', node).stat().st_mode), node
assert torch.cuda.is_available(), 'CUDA could not initialize in the GPU sandbox'
assert torch.cuda.device_count() == 1
assert (torch.arange(4, device='cuda') ** 2).sum().item() == 14
Path('cuda-ok.txt').write_text(torch.cuda.get_device_name(0) + '\\n')
print('CUDA OK:', torch.cuda.get_device_name(0), visible[0], os.environ['CUDA_VISIBLE_DEVICES'])
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new directory on shared storage")
    parser.add_argument("--approve", action="store_true", help="authorize one real job submission")
    args = parser.parse_args()
    if not args.approve:
        parser.error("--approve is required to submit a real job")
    runtime = args.runtime.resolve(strict=True)
    config = json.loads(runtime.read_text())
    gpu = validate_gpu(config.get("gpu"), runtime.parent)
    if gpu["backend"] != "slurm":
        parser.error("the runtime GPU backend must be slurm")
    environment = (runtime.parent / Path(config["runtime_env"]).expanduser()).resolve(strict=True)
    run = args.out.resolve()
    workspace = run / "work/worker_reviewer1"
    run.mkdir(mode=0o700, parents=True)
    workspace.mkdir(parents=True)
    public_input = run / "public.txt"
    public_input.write_text("public input\n")
    (workspace / "check_cuda.py").write_text(PROBE)
    jobs = GPUJobs(run, gpu, environment)
    try:
        job = jobs.submit(
            1,
            workspace,
            (RestrictedMount(public_input, "/inputs/data/smoke"),),
            {
                "interpreter": "python",
                "script": "check_cuda.py",
                "minutes": 1,
                "cpus": 1,
                "memory": min(4096, memory_mib(gpu["slurm"]["memory_per_gpu"], "memory_per_gpu")),
            },
        )
        identifier = job["job_id"]
        print(f"GPU job {identifier}; evidence directory: {run}", flush=True)
        deadline = time.monotonic() + 600
        previous = ""
        while time.monotonic() < deadline:
            job = jobs.status(1, {"job_id": identifier, "wait_seconds": 30}, deadline=deadline)
            if job["state"] != previous:
                previous = job["state"]
                print(json.dumps(job), flush=True)
            if previous not in {"queued", "running"}:
                break
        logs = workspace / "gpu-jobs" / identifier
        if job["state"] != "succeeded" or not (workspace / "cuda-ok.txt").is_file():
            raise SystemExit(
                f"CUDA check did not succeed. Logs: {logs}; record: {jobs.root / identifier}"
            )
        text = (logs / "stdout.log").read_text().strip()
        if not re.search(r"^CUDA OK:", text, re.MULTILINE):
            raise SystemExit(f"Missing CUDA success marker in {logs / 'stdout.log'}")
        print(text)
    finally:
        jobs.close()


if __name__ == "__main__":
    main()
