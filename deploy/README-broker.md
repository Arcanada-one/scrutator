# Scrutator deploy broker — installation

MEASURED 2026-09-19 (KB-028, KB-027). Two things were left behind when
Scrutator moved to arcana-prd, and both must be repaired for a deploy to run.

## 1. Deploy authority (this broker)

Install as root on arcana-prd:

```
install -o root -g root -m 0755 deploy/scrutator-deploy-broker \
  /usr/local/sbin/scrutator-deploy-broker
install -o root -g root -m 0440 deploy/scrutator-deploy-broker.sudoers \
  /etc/sudoers.d/scrutator-deploy
visudo -c
```

The broker is deliberately NOT run from the workflow checkout: gh-triage in
arcanada-workspace records why — "a deploy script that ships itself would let
any change to it take effect with the same push". The copies here are the
source of truth for review and reinstallation; a change to them reaches
production through an ordinary deploy of the previously reviewed script.

## 2. Deploy-state ownership

`/var/lib/scrutator/deploy-state` is owned by uid 1002 — an account that does
not exist on this host. It is a fragment of the old host, where the deploy
user had that id. The transaction script requires the state directory to be
owned by the caller (`[[ -O "$STATE_DIR" ]]`) with mode 0700, so it refuses
before doing anything:

```
chown -R root:root /var/lib/scrutator/deploy-state
```

Neither step is a convenience. Without the first the deploy cannot touch a
root-owned checkout; without the second it refuses on a directory owned by
nobody.

## Why the error message's suggestion was not taken

git suggests `git config --global --add safe.directory /srv/apps/scrutator`.
That does not grant write access to root-owned files, so it converts one clear
failure into a later unclear one — and insofar as it worked, it would declare
a production checkout writable by the CI account because a message suggested a
command.

## 3. Enable verified main-push deployments

The push job uses the separate `/usr/local/sbin/scrutator-deploy-push` entry
point. Enable it by setting the repository variable
`SCRUTATOR_PUSH_DEPLOY_ENABLED` to exactly `true` after completing installation.
An absent variable or any other value skips automatic deployment. When enabled
before installation, a push records that it is awaiting installation.
Until installation, manual dispatch uses the original broker. Installation
replaces the runner's original deploy grant. Both modes then take a host lock
and use the separate entry point. Manual mode requires a Root-written exact-SHA
grant. The entry point uses a root-owned snapshot of the transaction and its
proof verifier, outside the deployment checkout. GitHub evidence is read over
public TLS without credentials. API errors and incomplete proof stop deployment.

Before merging a protected PR, obtain a formal approval on its final head from
a reviewer Root has authorized. Merge as a two-parent merge with a tree equal
to that reviewed head. The verifier checks all app-pinned contexts in both
effective rulesets and legacy main protection and requires the installed minimum
to remain present. Coordinate changes to the check policy with that installed
minimum. Required checks and approval
must precede the merge. GitHub API shapes that cannot prove these constraints
are refused. Review every protected first-parent delta still ahead of the
resident deployment. A later push cannot authorize an unreviewed earlier delta.
The resident transaction reads main again after building the image and before
replacing the container. A superseded push restores and verifies the previous
state before reporting a skip. A failed freshness read fails the run.

On the production host, from an independently reviewed source checkout
containing the approved merge object, Root prepares the versioned assets.
Supply the actual reviewed 40-hex `approved_sha` and the absolute path to a
root-private file of approved GitHub numeric reviewer IDs, one per line. The
reviewer policy comes from Root, separately from the repository.

```bash
set -euo pipefail
umask 077
test "$(id -u)" -eq 0
[[ "$approved_sha" =~ ^[0-9a-f]{40}$ ]]
test -f "$approved_reviewers" && test ! -L "$approved_reviewers"
test "$(stat -c '%u:%g:%a' "$approved_reviewers")" = 0:0:600
grep -q '[0-9]' "$approved_reviewers"
! grep -qExv '[1-9][0-9]{0,15}' "$approved_reviewers"

version=/usr/local/libexec/scrutator-deploy-v2
entry=/usr/local/sbin/scrutator-deploy-push
test ! -e "$version" && test ! -L "$version"
test ! -e "$entry" && test ! -L "$entry"
test -f /etc/sudoers.d/scrutator-deploy
test ! -L /etc/sudoers.d/scrutator-deploy
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
git archive "$approved_sha" -- deploy/scrutator-deploy-push \
  deploy/scrutator-deploy-push.sudoers deploy/scrutator-deploy-transaction.sh \
  deploy/scrutator_deploy_proof.py | tar -x -C "$stage"
visudo -cf "$stage/deploy/scrutator-deploy-push.sudoers"
install -d -o root -g root -m 0700 "$version"
install -o root -g root -m 0700 "$stage/deploy/scrutator-deploy-transaction.sh" "$version/"
install -o root -g root -m 0600 "$stage/deploy/scrutator_deploy_proof.py" "$version/"
install -o root -g root -m 0600 "$approved_reviewers" "$version/reviewers"
sudoers_next=$(mktemp /etc/sudoers.d/.scrutator-deploy.XXXXXXXX)
install -o root -g root -m 0440 "$stage/deploy/scrutator-deploy-push.sudoers" "$sudoers_next"
mv -T -- "$sudoers_next" /etc/sudoers.d/scrutator-deploy
visudo -c
# Check the full listing for alternate paths or unrestricted grants before publishing.
sudo -l -U ci-runner-deploy
if sudo -l -U ci-runner-deploy /usr/local/sbin/scrutator-deploy-broker deploy "$approved_sha"; then
  echo "previous mutating grant is still effective" >&2
  exit 1
fi

# Publish the workflow-visible capability only after all installed inputs exist.
next=$(mktemp /usr/local/sbin/.scrutator-deploy-push.XXXXXXXX)
install -o root -g root -m 0755 "$stage/deploy/scrutator-deploy-push" "$next"
mv -T -- "$next" "$entry"
```

Hold the existing production change window during installation, with no manual
deployment in flight. Once installed and enabled, Root can rerun the previously skipped push
on the still-current approved SHA. For proof of activation, require the completed
deployment step, the exact deployed Git SHA and candidate image identity, and
the canary verdict. If the target has been superseded, use the current main-push
run. For manual recovery after installation, Root reviews the exact current
main SHA before publishing a one-line manual grant under the same maintenance
window. The resident transaction re-reads main and refuses a stale target:

```bash
[[ "$reviewed_manual_sha" =~ ^[0-9a-f]{40}$ ]]
grant=$(mktemp /usr/local/libexec/scrutator-deploy-v2/.manual-sha.XXXXXXXX)
printf '%s\n' "$reviewed_manual_sha" >"$grant"
chmod 600 "$grant"
mv -T -- "$grant" /usr/local/libexec/scrutator-deploy-v2/manual-sha
```

Dispatch the workflow from main, confirm the exact SHA, and retire the grant
after the run. Clear the variable to disable automatic deployment on subsequent
runs. Unpublishing the separate executable after all jobs finish removes the
installed route. The replaced sudoers policy still denies the old
mutating route.
