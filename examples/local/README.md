# Local deployment template (no scheduler)

Runs a frozen ResearchRelay package on the current machine. Use it on a workstation or a
cloud VM without Slurm; the [bundled Slurm template](../slurm/) is the batch-cluster equivalent.

You do not need a frozen package to run locally: `researchrelay harness run --approve` starts
a run directly (see the [README](../../README.md#run-a-task-on-your-machine)). Freeze when you
want the run tied to an exact source commit, checked offline before it starts, and launched in
the background with progress lines and a `_SUCCESS` marker.

```bash
.venv/bin/researchrelay harness freeze --template-dir examples/local \
  --task /tmp/toy-task/task.json --runtime outputs/setup/runtime.json \
  --out outputs/launches/toy-1 --cpus 4 --job-name toy --output-root runs --log-dir logs
cat outputs/launches/toy-1/README.md       # run plan and the launch command
# then start it with the printed command, for example:
nohup bash outputs/launches/toy-1/toy.sh > logs/toy.log 2>&1 &
```

| File | Purpose |
|---|---|
| `template.json` | package script name, checks run before sealing (`bash -n`, offline `--startup-check`) and the printed launch command; no required settings |
| `run.sh.in` | launch script template; `@FIELD@` / `@FIELD_Q@` are replaced from the deployment settings |

The launcher is shared with the Slurm template ([`launch.py`](../../src/researchrelay/deploy/slurm/launch.py)). Outside Slurm it names
the run `<run-prefix>-<RELAY_RUN_ID>`, or `<run-prefix>-local-<UTC time>` when `RELAY_RUN_ID`
is unset, and uses the runtime's `cpus`. The run's wall-clock budget (`seconds` in the
runtime) is its only time limit. Ctrl-C or SIGTERM stops the roles and keeps the outputs.

Requirements are the same as for any run: Linux with unprivileged user namespaces and
`bwrap` (every role and the evaluator run in bubblewrap sandboxes), and the CPUs the runtime
asks for. The memory guard needs a cgroup v2 memory limit and stays off without one.
