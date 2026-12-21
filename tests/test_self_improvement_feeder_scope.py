from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

# Every namespace appended to SCRUTATOR_FEEDER_NAMESPACES is a write scope the
# kb-feeder token carries at runtime. kb-feeder is fail-closed on exactly this:
# `feeder.py` aborts the whole batch with `unexpected_runtime_grants=<ns>` when
# the token holds a namespace its reconcile run does not expect.
#
# The two sides live in different repositories on different hosts. Appending
# `skills` here on 2026-08-02 (commit 5270848) stopped KB ingestion the same
# evening — last success 18:08, first halt 18:29 — and it stayed stopped for
# sixteen days. The compose contract test of the day was satisfied by updating
# the expected string, which is why nothing objected.
#
# So the literal list below is not only a review record; each entry must also be
# accounted for on the consumer side, in arcanada-workspace:
#   dev-tools/kb-feeder/deploy/kb-reconcile-run.sh  --runtime-only-namespace <ns>
#   dev-tools/kb-feeder/deploy/authoritative-namespaces.txt  (projected corpus)
# Gate there: dev-tools/check-kb-feeder-grant-drift.sh.
#
# `talomnia` (2026-08-30) is the projected-corpus kind, not the runtime-only
# kind, so it needs no --runtime-only-namespace: arcana-kb's live
# /var/lib/kb-feeder/corpus/.authoritative-namespaces already lists it (line 52
# of 58), which is why the feeder reported it as `missing_namespace_grants`
# rather than halting on `unexpected_runtime_grants`. The accounting it does
# need is the repo-side copy of that manifest, added in the paired
# arcanada-workspace change to
# dev-tools/kb-feeder/deploy/authoritative-namespaces.txt — without it
# check-kb-feeder-grant-drift.sh sees a grant nobody declared.
#
# `kc2-store` (2026-09-13, Arcanada 2 plan §8 step 4) is the runtime-only kind, like
# `self-improvement`: it is fed by its own kb-feeder lane (arcanada-workspace
# dev-tools/kb-feeder/config/kc2-store/, runner kb-kc2-store-reconcile-run.sh) and is
# declared with --runtime-only-namespace kc2-store in ALL THREE reconcile runners
# there (core, self-improvement, kc2-store) in the paired arcanada-workspace change —
# every lane's run sees the whole feeder token, so every runner must expect it.
# `governance` (2026-09-19) is the PROJECTED-CORPUS kind, like `talomnia` and
# unlike `kc2-store`: kb_feeder/taxonomy.py routes governance/ to its own
# namespace, so the projection itself declares it in .authoritative-namespaces
# and no --runtime-only-namespace is needed. Verified before appending it here:
# `governance` appears in /home/dev/.kb-feeder/export/.authoritative-namespaces
# while `skills` and `self-improvement` do not — which is exactly the
# distinction the 2026-08-02 outage above turns on.
#
# Why it was appended at all: KB-024 measured that the program of record
# (Arcanada-one/arcanada-universal-program, 643 .md including every DEC-AUP
# decision) reaches the knowledge base through nothing, and KB-023 measured
# that the governance material which DOES arrive resolved to `misc`. Ingestion
# then halted on missing_namespace_grants=governance — the feeder had the
# namespace and not the write scope.
# The five Datarim corpus scopes (2026-09-22) are the RUNTIME-ONLY kind, like `kc2-store` and
# `self-improvement`: they are produced by the kb-feeder `history-datarim` lane
# (arcanada-workspace dev-tools/kb-feeder/config/history-datarim/, runner
# kb-history-datarim-reconcile-run.sh) rather than by the core projection, so each one needs a
# --runtime-only-namespace declaration in EVERY reconcile runner there — core, self-improvement,
# kc2-store, program and history-datarim. All five runners are updated in the paired
# arcanada-workspace change (PR #1221); every run sees the whole feeder token, so a runner that
# does not expect a scope halts its batch, which is precisely the 2026-08-02 outage above.
#
# Why five and not one `history-datarim`: measured, only ~20-27% of that corpus is about the
# Datarim framework — the rest is the history of the Arcanada ecosystem that happened to be
# recorded in it. The cut is by shelf life of the claim: `decisions` (1,323), `lessons` (802),
# `research` (169), `history-datarim` (619). `unreviewed` is the third verdict for a document no
# rule reaches; it is empty today and declared anyway, because a document that acquires it later
# would otherwise be refused at write time and disappear silently.
# `collective`, `contract-place`, `conversion-arcana` and `prime-agent` (2026-11-05, Muneral 9701c9ab) are the
# PROJECTED-CORPUS kind, like `governance`: Projects/<X>/ routes to kebab(<X>) and the projection already lists
# each in .authoritative-namespaces, so the token lacked them (`missing_namespace_grants`, exit 4 on every run
# since the live ingest was restored). No --runtime-only-namespace is needed; the arcanada-workspace mirror
# dev-tools/kb-feeder/deploy/authoritative-namespaces.txt declares them in the paired change.
# `doclab-arcana` (2026-11-05, KCP-ROOT-REPLY-110) is the same PROJECTED-CORPUS kind: Projects/Doclab Arcana/ routes
# to `doclab-arcana`, the projection lists it, the token lacked it (`missing_namespace_grants=doclab-arcana`, seq
# 6328..6331 on prd). The arcanada-workspace mirror declares it in the paired change; no
# --runtime-only-namespace is needed.
# `mail-arcana` (2026-11-15, Muneral 7f47617d) is the same PROJECTED-CORPUS kind: Projects/Mail Arcana/ routes to
# `mail-arcana`; the arcanada-workspace mirror declares it in the paired change; no --runtime-only-namespace is needed.
# `collective-mailbox` (2026-11-19) is the same kind: Projects/Collective-Mailbox/ routes to it;
# the arcanada-workspace mirror declares it in the paired change.
# `custodium-arcana` (2026-12-06, Muneral 8c95b307) is the same kind: Projects/Custodium Arcana/ routes to it;
# the arcanada-workspace mirror declares it in the paired change.
# `contracts`, `integrations`, `universal-program` (2026-11-06, Muneral b435) are the RUNTIME-ONLY kind, like
# `kc2-store`: the program lane indexes them (kb-program-reconcile-run.sh); they are not in the core
# authoritative-namespaces mirror. After PR1830 the program runner expects them; natural tick
# run-20261106T114010Z failed missing_namespace_grants for these three. Every reconcile runner in the
# paired arcanada-workspace change must declare --runtime-only-namespace for each.
FEEDER_APPENDED_SCOPES = (
    "self-improvement",
    "arcanada-design-system",
    "skills",
    "talomnia",
    "kc2-store",
    "governance",
    "decisions",
    "lessons",
    "research",
    "history-datarim",
    "unreviewed",
    "collective",
    "contract-place",
    "conversion-arcana",
    "prime-agent",
    "doclab-arcana",
    "contracts",
    "integrations",
    "universal-program",
    "knowledge-contract",
    "road-mapmd",
    "mail-arcana",
    "collective-mailbox",
    "custodium-arcana",
    "arcanada-books-kb",
)


def test_appended_feeder_scopes_are_declared_for_the_kb_feeder_consumer():
    """Appending a write scope here is half a change; the consumer must follow.

    This test cannot reach the other repository, so it asserts the reviewed
    inventory instead: adding a namespace to the compose grant forces this tuple
    to change, and the comment above says what else has to change with it.
    """
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text())
    grant = compose["services"]["scrutator"]["environment"]["SCRUTATOR_FEEDER_NAMESPACES"]

    base, _, appended = grant.partition("}")
    assert base + "}" == "${SCRUTATOR_FEEDER_NAMESPACES:-}", "operator-configured base must stay first"

    actual = tuple(ns for ns in appended.lstrip(",").split(",") if ns)
    assert actual == FEEDER_APPENDED_SCOPES, (
        "the feeder write grant changed — each appended namespace must also be declared in "
        "arcanada-workspace (kb-reconcile-run.sh --runtime-only-namespace, or the projected "
        "authoritative-namespaces list), or kb-feeder halts every batch and KB ingestion stops"
    )


def test_compose_appends_only_reviewed_skills_proof_scopes():
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text())
    environment = compose["services"]["scrutator"]["environment"]

    assert environment["SCRUTATOR_FEEDER_NAMESPACES"] == (
        "${SCRUTATOR_FEEDER_NAMESPACES:-},self-improvement,arcanada-design-system,skills,talomnia,"
        "kc2-store,governance,decisions,lessons,research,history-datarim,unreviewed,"
        "collective,contract-place,conversion-arcana,prime-agent,doclab-arcana,"
        "contracts,integrations,universal-program,knowledge-contract,road-mapmd,mail-arcana,"
        "collective-mailbox,custodium-arcana,arcanada-books-kb"
    )
    assert environment["SCRUTATOR_LTM_WRITER_NAMESPACES"] == ("${SCRUTATOR_LTM_WRITER_NAMESPACES:-},arcanada-books-kb")
    assert environment["SCRUTATOR_ROLLBACK_NAMESPACES"] == (
        "${SCRUTATOR_ROLLBACK_NAMESPACES:-},skills,arcanada-books-kb"
    )
    assert "SCRUTATOR_CAPABILITY_PROJECTION_TOKEN" not in environment
    assert "SCRUTATOR_CAPABILITY_PROJECTION_TENANTS" not in environment


def test_production_deploy_injects_dense_sparse_flag_without_mutating_dotenv():
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text())
    workflow = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "deploy.yml").read_text())

    environment = compose["services"]["scrutator"]["environment"]
    assert environment["SCRUTATOR_EMBEDDING_DENSE_SPARSE_ENABLED"] == (
        "${SCRUTATOR_EMBEDDING_DENSE_SPARSE_ENABLED:-true}"
    )

    deploy_step = next(step for step in workflow["jobs"]["deploy"]["steps"] if step.get("name") == "Deploy")
    assert deploy_step["env"]["SCRUTATOR_EMBEDDING_DENSE_SPARSE_ENABLED"] == (
        "${{ vars.SCRUTATOR_EMBEDDING_DENSE_SPARSE_ENABLED }}"
    )
