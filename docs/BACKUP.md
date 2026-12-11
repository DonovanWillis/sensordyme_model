# Backend database backup and recovery

The backend keeps everything (accounts, devices, events, pairings) in ONE
SQLite file on ONE Fly volume (`SENSORDYME_DB=/data/sensordyme.db`, fly.toml).
Before 2026-12-10 nothing backed it up except Fly's automatic volume snapshots.

## What exists now (no provider, no account, nothing leaves the volume)

`python -m cloud.backup` (cloud/backup.py, tests/test_cloud_backup.py):

| Command | Does |
|---|---|
| `create --dest /data/backups [--keep 14]` | Online, consistent copy via SQLite's backup API (includes commits still in the WAL; the service keeps running), `PRAGMA integrity_check` on the copy before it counts, sha256 sidecar, 0600 file in a 0700 directory, keeps the newest N |
| `verify FILE` | Checksum + integrity check + per-table row counts |
| `list --dest DIR` | The rotation set |
| `restore FILE --to DB [--force]` | Verifies first; refuses to overwrite an existing database (or replay a stale `-wal`) without `--force`; with `--force` first saves a `pre-restore` copy that rotation never deletes |

Run it on the Fly machine (operator, whenever needed and before every deploy
that migrates the schema):

```bash
fly ssh console -C "python -m cloud.backup create --dest /data/backups --keep 14"
```

Not scheduled automatically yet: a daily in-process job would be a change to
the service's behaviour and is left for a deliberate decision. The JWT secret
file is deliberately not in these backups (rotate it instead of restoring it).

**Limit, stated:** copies on the same volume protect against bad migrations,
operator mistakes and logical corruption, not against losing the volume or the
region. That is what Fly's snapshots or an off-site replica are for.

## Restore procedure

1. `fly scale count 0` (stop the single writer; SQLite here has exactly one).
2. `fly ssh console` is unavailable with no machine running, so restore from a
   one-off machine with the volume attached, or restore Fly's volume snapshot
   (step 5) instead.
3. `python -m cloud.backup verify /data/backups/<file>` then
   `python -m cloud.backup restore /data/backups/<file> --to /data/sensordyme.db --force`.
4. `fly scale count 1`; check `/v1/health`; check a known account can log in.
5. Volume loss: `fly volumes snapshots list <vol>` then
   `fly volumes create --snapshot-id <id> ...` and attach it.

Practise this on a scratch app before you need it; it has not been rehearsed
on Fly (only the tool is tested, locally).

## Off-site options (decision needed: provider and spend)

Prices read from the providers' official pages on 2026-12-10.

| Option | How it works | Recovery point | Cost for a small DB (< 1 GB) | Notes |
|---|---|---|---|---|
| Fly volume snapshots (already on) | Daily snapshot of the whole volume, kept 5 days by default (1-60 configurable) | Up to 24 h of data lost | $0.08/GB-month of snapshot data, first 10 GB free | Same provider as the service; set retention with `fly volumes update --snapshot-retention` |
| Litestream -> Cloudflare R2 | Streams WAL changes continuously to object storage | Seconds | Storage $0.015/GB-month (rising to $0.0185 in 2027), first 10 GB free; Class A ops $4.50/M (1 M free), egress free: effectively $0 at this size | Needs a Cloudflare account and API token stored as a Fly secret |
| Litestream -> Backblaze B2 | Same | Seconds | $6.95/TB-month (first 10 GB free), API calls free on pay-as-you-go, egress free up to 3x storage: effectively $0 | Needs a B2 account |
| Litestream -> AWS S3 | Same | Seconds | Standard storage + per-request charges (rate table not captured; check the AWS calculator) | Most operational options, most configuration |
| Litestream -> SFTP / another Fly volume | Same, to a host you run | Seconds | That host's cost | No third party, but you operate and secure the target |
| Scheduled `cloud.backup` + upload | A daily copy pushed off the volume | Up to 24 h | Provider storage only | Simplest; worse recovery point than Litestream |

**Recommendation:** Litestream to Cloudflare R2 or Backblaze B2 (both free at
this size), with Fly snapshot retention raised to 14 days as the second line.
Either way the replica holds account emails, password hashes and device
records: use a dedicated bucket, a write-only scoped token where the provider
supports it, server-side encryption, and never a public bucket.

What you need to do to turn it on (not done; needs your account and approval):
1. Choose the provider; create a private bucket and a scoped API token.
2. `fly secrets set LITESTREAM_ACCESS_KEY_ID=... LITESTREAM_SECRET_ACCESS_KEY=...`
3. Fill in `deploy/litestream.yml` (template, inactive), add the Litestream
   binary to `cloud/Dockerfile`, and run the service under `litestream replicate -exec`.
4. Rehearse `litestream restore` into a scratch app before relying on it.
