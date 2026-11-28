# Adding New Databases

This skill is designed to grow. Each database is a self-contained file in `references/`. To add one: create `references/<name>.md` following the format of the existing files (base URL, auth, key endpoints with parameter tables, example calls, response shape, pagination/count behavior, rate limits, identifier conventions, and any known hazards), then update the routing table in `SKILL.md`.

Run every call you document and record what came back, including the failure modes — the hazard sections in these files are the part that earns the skill its keep. If the new API paginates *and the walk is easy to get wrong* (bioRxiv-style cursors, silent short pages), add an adapter to `scripts/paginate.py` and a case to `tests/paper-lookup/`. Simple `page`/`size` APIs and dump-all citation lists stay in the reference file.

Upstream regression tests live in `tests/paper-lookup/` of the original repository; this copy does not include them. This is an autonomous-run copy of the host's paper-lookup skill (MIT): when updating it, check the scripts and reference files against the original, and keep the unattended wording (no step asks a person or waits for confirmation).
