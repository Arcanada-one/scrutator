# How-to Guides

How-to guides are task-oriented operating procedures.

- [Operate the LTM Reflect Layer](ltm-reflect.md) — configure, pilot, roll back,
  backfill, and schedule bounded reflection runs.
- [Wire Datarim known-fix recall to Scrutator](known-fix-recall.md) — bind the
  `/dr-do` Step 7.4 recall seam to the KB, with quarantine and untrusted-data handling.
- [Rotate the feeder write token and the LTM writer token](rotate-capability-tokens.md) — single-value tokens,
  no overlap, the deploy route and the checks that prove the old value is dead.
- [Read the access log](access-log.md) — who uses the knowledge base, which namespaces, how; retention,
  the report command and the limits.
- [Install and roll back a muneral-kb-sync release](muneral-kb-sync-release.md) — the sealed-release installer, what it refuses,
  the rollback target and the start-limit relation.
- [Exercise FI10 namespaces (`fi10-public` / `fi10-private`)](fi10-namespaces.md) — namespace ACL, generation readback, and withdrawal purge without enabling live Feeder grants.
