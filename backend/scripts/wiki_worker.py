from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def deployment_snapshot(path):
    import base64
    import hashlib
    import hmac
    from urllib.parse import urlencode
    from urllib.request import Request, ProxyHandler, build_opener
    import yaml

    deployment = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    containers = deployment["spec"]["template"]["spec"]["containers"]
    candidates = [container for container in containers if any(
        entry.get("name") == "NACOS_SERVER" for entry in container.get("env", []))]
    if len(candidates) != 1:
        raise ValueError("preflight_container_ambiguous")
    container = candidates[0]
    if container.get("envFrom") or any("valueFrom" in entry for entry in container.get("env", [])):
        raise ValueError("preflight_unresolved_secret_reference")
    environment = {entry["name"]: str(entry.get("value", "")) for entry in container.get("env", [])}
    if environment.get("ENV") not in ("UAT", "PRO"):
        raise ValueError("preflight_environment_required")
    if not environment.get("NACOS_AK") or not environment.get("NACOS_SK"):
        raise ValueError("preflight_ram_credentials_required")
    server = environment["NACOS_SERVER"].rstrip("/")
    server = server if "://" in server else "http://" + server
    group = environment.get("NACOS_GROUP", "lat")
    namespace = environment.get("NACOS_NAMESPACE", "")
    timestamp = str(int(time.time() * 1000))
    signing = "+".join(part for part in (namespace, group, timestamp) if part)
    signature = base64.b64encode(hmac.new(environment["NACOS_SK"].encode(), signing.encode(), hashlib.sha1).digest()).decode()
    parameters = {"dataId": environment.get("NACOS_DATA_ID", "hrrag-secrets.yaml"), "group": group, "tenant": namespace}
    request = Request(server + "/nacos/v1/cs/configs?" + urlencode(parameters), headers={
        "Spas-AccessKey": environment["NACOS_AK"], "timeStamp": timestamp, "Spas-Signature": signature})
    with build_opener(ProxyHandler({})).open(request, timeout=10) as response:
        configuration = yaml.safe_load(response.read().decode("utf-8"))
    if not isinstance(configuration, dict) or not configuration.get("app_db"):
        raise ValueError("preflight_app_database_missing")
    return environment, configuration


def inspect_environment(environment, configuration, kb_id):
    import psycopg2
    from retrieval.wiki_contracts import digest
    from retrieval.wiki_store import source_digest

    database = configuration["app_db"]
    fallback = configuration.get("database", {})
    host = database.get("host", environment.get("APP_DB_HOST", ""))
    port = int(environment.get("APP_DB_PORT", "5432"))
    if host.count(":") == 1:
        host, raw_port = host.rsplit(":", 1)
        port = int(raw_port)
    if not host:
        raise ValueError("preflight_postgresql_required")
    connection = psycopg2.connect(host=host, port=port,
        database=database.get("name", environment.get("APP_DB_NAME", "hrrag")),
        user=database.get("user", environment.get("APP_DB_USER", fallback.get("user", environment.get("POLARDB_USER", "")))),
        password=database.get("password", environment.get("APP_DB_PASSWORD", fallback.get("password", environment.get("POLARDB_PASSWORD", "")))),
        connect_timeout=10, options="-c statement_timeout=10000 -c default_transaction_read_only=on")
    try:
        connection.set_session(readonly=True, isolation_level="REPEATABLE READ")
        with connection.cursor() as cursor:
            cursor.execute("SELECT current_database(), inet_server_addr()::text, inet_server_port(), "
                           "current_schema(), to_regclass('kb_meta_kv')::oid")
            identity = cursor.fetchone()
            if not identity[-1]:
                raise ValueError("preflight_application_kv_missing")

            def load(key):
                cursor.execute("SELECT value FROM kb_meta_kv WHERE key = %s", (key,))
                row = cursor.fetchone()
                return json.loads(row[0]) if row else None

            def scan(prefix):
                last = ""
                pattern = prefix.replace("\\", "\\\\").replace("_", "\\_").replace("%", "\\%") + "%"
                while True:
                    cursor.execute("SELECT key, value FROM kb_meta_kv WHERE key LIKE %s AND key > %s ORDER BY key LIMIT 100",
                                   (pattern, last))
                    page = cursor.fetchall()
                    for key, value in page:
                        yield key, json.loads(value)
                    if len(page) < 100:
                        break
                    last = page[-1][0]

            registry = load("kb_registry_v1") or {}
            entries = [entry for entry in registry.get("kbs", []) if entry.get("id") == kb_id]
            if len(entries) != 1 or not isinstance(entries[0].get("suffix"), str):
                raise ValueError("preflight_registered_scope_required")
            entry = entries[0]
            suffix = entry["suffix"]
            files = load(f"standards_registry{suffix}")
            if files is None:
                raise ValueError("preflight_file_registry_missing")
            codes = sorted({item["standard_code"] for item in files.get("entries", [])
                            if item.get("standard_code") and not item["standard_code"].startswith("UPLOAD")})
            tombstones = load(f"registry_tombstones{suffix}") or {}
            metadata = load(f"doc_meta{suffix}") or {}
            disabled = set(tombstones) | {code for code, value in metadata.items()
                                         if isinstance(value, dict) and value.get("enabled") is False}
            source_prefix = f"page_index_doc{suffix}:"
            hashes, unavailable, conflicts = {}, {}, []
            for key, value in scan(source_prefix):
                code = key[len(source_prefix):]
                if code not in codes:
                    continue
                raw = value.get("doc") or {}
                hashes[code] = source_digest(raw)
                if raw.get("standard_code") != code:
                    conflicts.append(code)
                elif not any(str(item.get("text", "")).strip() for item in raw.get("clauses", {}).values()) and not any(
                        item.get("rows") for item in raw.get("tables", {}).values()):
                    unavailable[code] = "empty_source"
            for code in codes:
                if code in disabled:
                    unavailable[code] = "disabled_deleted"
                elif code not in hashes:
                    unavailable[code] = "missing_shared_source"
            prefix = f"wiki:{digest(['wiki-v2', kb_id, suffix])[:20]}:"
            manifest = load(prefix + "manifest:" + digest("")[:24]) or {"revision": "0", "documents": {}}
            published, stale, review = 0, 0, 0
            for code, revision in manifest["documents"].items():
                if code not in codes:
                    continue
                card = load(prefix + "card:" + digest([code, revision])[:24])
                if not card:
                    conflicts.append(code)
                    continue
                published += 1
                stale += card.get("source_hash") != hashes.get(code)
                review += bool(card.get("review_required"))
            jobs = {}
            for key, value in scan(prefix + "job:"):
                status = value.get("status", "unknown")
                jobs[status] = jobs.get(status, 0) + 1
            legacy_keys = 0
            for legacy_environment in ("uat", "pro", "UAT", "PRO"):
                for profile in ("uat", "pro"):
                    legacy_prefix = f"wiki:{digest([legacy_environment, profile, kb_id, suffix])[:20]}:"
                    legacy_keys += sum(1 for key, value in scan(legacy_prefix))
            valid = len(set(codes) - set(unavailable) - set(conflicts))
            return {"environment": environment["ENV"], "database_identity": digest(list(identity)),
                    "scope": {key: entry.get(key) for key in ("id", "suffix", "embed_display")},
                    "registered": len(codes), "registry_fingerprint": digest(codes),
                    "source_fingerprint": digest(hashes), "unavailable_fingerprint": digest(unavailable),
                    "valid_source": valid, "published": published, "missing": len(codes) - published,
                    "stale": stale, "review_required": review, "jobs": jobs, "legacy_keys": legacy_keys,
                    "manifest_revision": manifest["revision"], "conflicts": sorted(set(conflicts)),
                    "unavailable": unavailable}
    finally:
        connection.rollback()
        connection.close()


def verify_environments(paths, kb_id):
    from concurrent.futures import ThreadPoolExecutor

    def inspect(path):
        stage, environment = "configuration", None
        try:
            snapshot, configuration = deployment_snapshot(path)
            environment = snapshot["ENV"]
            stage = "database"
            return inspect_environment(snapshot, configuration, kb_id)
        except Exception as exc:
            message = str(exc).lower()
            reason = next((reason for marker, reason in (
                ("timeout", "connection_timeout"), ("timed out", "connection_timeout"),
                ("could not translate host", "dns_resolution_failed"),
                ("name or service not known", "dns_resolution_failed"),
                ("connection refused", "connection_refused"),
                ("password authentication failed", "authentication_failed"),
                ("no pg_hba.conf entry", "database_access_rule_denied"),
                ("permission denied", "permission_denied"), ("network is unreachable", "network_unreachable"))
                if marker in message), None)
            return {"environment": environment, "deployment": str(Path(path).parent.name), "stage": stage,
                    "error": str(exc) if isinstance(exc, ValueError) and str(exc).startswith("preflight_") else type(exc).__name__,
                    "reason": reason, "sqlstate": getattr(exc, "pgcode", None)}

    with ThreadPoolExecutor(max_workers=2) as executor:
        reports = list(executor.map(inspect, paths))
    valid = len(reports) == 2 and all("error" not in report for report in reports)
    shared = valid and {report["environment"] for report in reports} == {"UAT", "PRO"}
    comparisons = ("database_identity", "scope", "registry_fingerprint", "source_fingerprint",
                   "unavailable_fingerprint", "manifest_revision")
    differences = [key for key in comparisons if valid and reports[0][key] != reports[1][key]]
    ready = shared and not differences and not any(report.get("conflicts") for report in reports)
    return {"read_only": True, "kb_id": kb_id, "ready": bool(ready), "differences": differences,
            "environments": reports, "deployment_verified": False, "model_verified": False}


def main():
    parser = argparse.ArgumentParser(description="注册知识库 Wiki worker，不切换活跃库")
    parser.add_argument("--kb-id", required=True)
    parser.add_argument("--batch-id")
    parser.add_argument("--missing-only", action="store_true")
    parser.add_argument("--migrate-legacy", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--sync-sources", action="store_true", help="已初始化库的原文变更自动排队")
    parser.add_argument("--concurrency", type=int, choices=range(1, 33), metavar="1..32",
                        help="集群全局构建并发槽位（共享配置，缺省保持当前值/2）")
    parser.add_argument("--verify-environments", nargs=2, metavar=("UAT_DEPLOYMENT", "PRO_DEPLOYMENT"),
                        help="只读核验双端配置与共享原文；不启动应用、不创建任务")
    options = parser.parse_args()
    if options.verify_environments:
        if any((options.batch_id, options.missing_only, options.migrate_legacy, options.sync_sources,
                options.concurrency is not None)):
            parser.error("只读核验不能与构建或迁移选项组合")
        result = verify_environments(options.verify_environments, options.kb_id)
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result["ready"] else 1
    from retrieval.wiki_contracts import WikiError, resolve_scope
    from retrieval.wiki_jobs import WikiJobs
    from retrieval.wiki_router import create_services
    service = create_services(resolve_scope(options.kb_id))
    jobs = WikiJobs(service.repository, service.sources, service.gateway)
    if options.concurrency is not None:
        jobs.set_concurrency(options.concurrency, "worker-cli")
    if options.migrate_legacy:
        result = service.repository.migrate_legacy(service.sources)
        print(json.dumps(result, ensure_ascii=False))
        if result["conflicts"]:
            return 1
    if options.missing_only:
        batch = jobs.start_batch(service.sources.registered_codes(), "worker-cli")
        options.batch_id = batch["id"]
        print(json.dumps(batch, ensure_ascii=False))
    while True:
        try:
            if options.sync_sources:
                jobs.sync_sources()
            targets = None
            if options.batch_id:
                batch = jobs.storage.get(jobs.repository.key("batch", options.batch_id))
                if batch is None:
                    raise WikiError("wiki_batch_not_found", 404)
                targets = {target["job_id"] for target in batch["targets"] if target.get("job_id")}
            completed = jobs.run_once(targets)
            if options.batch_id:
                result = jobs.batch(options.batch_id)
                if result["terminal"]:
                    print(json.dumps(result, ensure_ascii=False))
                    return 0 if not any(result["counts"].get(status) for status in
                                        ("failed", "blocked", "superseded")) else 1
            if options.once:
                return 0 if completed else 1
        except WikiError as exc:
            logging.error("Wiki worker: %s", exc.reason)
            if options.once:
                return 1
        if options.once:
            return 0
        time.sleep(30)


if __name__ == "__main__":
    raise SystemExit(main())
