# Slurm deployment template (optional)

The core harness does not depend on Slurm. `researchrelay harness freeze` renders the launch
script from the template given by `--template-dir`. By default it uses the [bundled Slurm
template](../../src/researchrelay/deploy/slurm/). For another cluster or scheduler, copy the
bundled template directory and adapt it. The optional helper scripts remain here.

| File | Purpose |
|---|---|
| `template.json` | script template and package script name, deployment defaults (time, memory), required fields, pre-seal checks (`bash -n`, offline `--startup-check`) and the submit command |
| `slurm.sbatch.in` | sbatch template; `@FIELD@` / `@FIELD_Q@` are replaced from the deployment settings |
| `launch.py` | launcher copied into every frozen package; shared with the local template and supports local run IDs; the Slurm shell wrapper requires `SLURM_JOB_ID` for a real run. `--startup-check` is offline. |
| `providers.json` | deployment-side provider defaults: model descriptor files and pre-launch commands (for example a local GLM tunnel check) |
| `glm-models.json` | model descriptor for a local GLM endpoint (`apiKey` names an environment variable that is never set; the host relay supplies the token) |
| `gpu_smoke.py` | with explicit approval, submit one short GPU job to check CUDA inside the worker job sandbox |
| `compare_packages.py` | file-by-file comparison of two frozen packages |
| `slurm_audit.py` | audit plugin: queries `sacct` for a run's job IDs |

`account` and `partition` have no defaults and must be given for your cluster. The
`~/bin/glm-pi` command in `providers.json` is a site-specific helper; change it or drop the
provider.

For a task that requires GPU execution, the reviewer should check for a succeeded GPU
job and a log that shows the device name and no error.
