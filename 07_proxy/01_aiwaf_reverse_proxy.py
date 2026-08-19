"""
AIWAF Engine v2 - Framework-Agnostic ASGI Reverse Proxy Gateway
Complete with 12-Layer Defense Architecture & Built-in Live Security Dashboard
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import re
import sys
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import unquote_plus

import httpx
import joblib
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response as FastAPIResponse
from starlette.types import ASGIApp, Receive, Scope, Send

# Dynamic root resolution
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "06_anomaly_detection")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

TARGET_APP_URL = os.getenv("TARGET_APP_URL", "http://127.0.0.1:5000")
AIWAF_THRESHOLD = float(os.getenv("AIWAF_THRESHOLD", "0.75"))
AIWAF_DRY_RUN = os.getenv("AIWAF_DRY_RUN", "false").lower() == "true"
AIWAF_MODEL_NAME = os.getenv("AIWAF_MODEL", "best")
RATE_WINDOW = int(os.getenv("AIWAF_RATE_WINDOW", "5"))
RATE_MAX = int(os.getenv("AIWAF_RATE_MAX", "30"))
RATE_FLOOD = int(os.getenv("AIWAF_RATE_FLOOD", "60"))
HEADER_BLOCK_SCORE = int(os.getenv("AIWAF_HEADER_SCORE", "80"))
PROBE_LIMIT = int(os.getenv("AIWAF_PROBE_LIMIT", "5"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("AIWAF-Gateway")


# Dynamic feature extraction loader
def get_feature_extractor() -> Callable[[dict], dict]:
    feat_path = os.path.join(PROJECT_ROOT, "03_features", "01_feature_engineering.py")
    if not os.path.exists(feat_path):
        raise FileNotFoundError(f"Feature script missing: {feat_path}")

    spec = importlib.util.spec_from_file_location("feature_engineering", feat_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if hasattr(module, "RequestFeatureExtractor"):
        extractor_cls = getattr(module, "RequestFeatureExtractor")
        def _wrapper_cls(raw_dict: dict) -> dict:
            return extractor_cls(
                url=raw_dict.get("url", ""),
                body=raw_dict.get("content", "") or raw_dict.get("body", ""),
                headers=raw_dict.get("headers", {}),
                method=raw_dict.get("method", "GET"),
            ).extract()
        return _wrapper_cls

    if hasattr(module, "extract_features_single_request"):
        return getattr(module, "extract_features_single_request")

    raise AttributeError("Could not load RequestFeatureExtractor.")

extract_features_single_request = get_feature_extractor()


def normalise(text: str) -> str:
    result = text
    for _ in range(3):
        decoded = unquote_plus(result)
        if decoded == result:
            break
        result = decoded
    return result.lower()


class ModelLoader:
    def __init__(self):
        self.binary_pipeline = None
        self.multiclass_pipeline = None
        self.isolation_forest = None
        self.autoencoder = None
        self.autoencoder_threshold = 0.0112
        self.feature_names = []
        self.label_encoder = None
        self.int_to_attack = {}
        self._load()

    def _load_pkl(self, filename: str, required: bool = True):
        path = os.path.join(MODELS_DIR, filename)
        if os.path.exists(path):
            log.info(f"Loading: {filename}")
            return joblib.load(path)
        if required:
            raise FileNotFoundError(f"Missing file: {path}")
        return None

    def _load(self):
        log.info("Loading ML models...")
        best_txt = os.path.join(MODELS_DIR, "best_model_name.txt")
        binary_file = "binary_random_forest.pkl"

        if AIWAF_MODEL_NAME != "best":
            binary_file = f"binary_{AIWAF_MODEL_NAME}.pkl"
        elif os.path.exists(best_txt):
            name = Path(best_txt).read_text().strip()
            binary_file = f"{name}.pkl"

        self.binary_pipeline = self._load_pkl(binary_file, required=True)

        for n in ["multiclass_xgboost", "multiclass_random_forest"]:
            p = os.path.join(MODELS_DIR, f"{n}.pkl")
            if os.path.exists(p):
                self.multiclass_pipeline = joblib.load(p)
                break

        self.isolation_forest = self._load_pkl("isolation_forest.pkl", required=False)
        self.autoencoder = self._load_pkl("autoencoder.pkl", required=False)
        self.feature_names = self._load_pkl("feature_names.pkl", required=True)
        self.label_encoder = self._load_pkl("label_encoder.pkl", required=True)

        i2a_path = os.path.join(MODELS_DIR, "int_to_attack_type.pkl")
        if os.path.exists(i2a_path):
            self.int_to_attack = joblib.load(i2a_path)

        ae_metrics = os.path.join(REPORTS_DIR, "autoencoder_metrics.json")
        if os.path.exists(ae_metrics):
            try:
                with open(ae_metrics) as f:
                    self.autoencoder_threshold = json.load(f).get("threshold", 0.0112)
            except Exception:
                pass

        log.info(f"Loaded {len(self.feature_names)} features and primary model: {binary_file}")

    def reload(self):
        log.info("Hot-reloading model weights into memory...")
        self._load()

    def predict(self, url: str, body: str, headers: dict, method: str) -> dict:
        raw_dict = {
            "method": method,
            "url": url,
            "content": body,
            "headers": headers,
        }

        feat_dict = extract_features_single_request(raw_dict)
        vector = np.array(
            [feat_dict.get(fn, 0.0) for fn in self.feature_names],
            dtype=np.float32
        ).reshape(1, -1)

        pred = int(self.binary_pipeline.predict(vector)[0])
        prob = (
            float(self.binary_pipeline.predict_proba(vector)[0][1])
            if hasattr(self.binary_pipeline, "predict_proba")
            else float(pred)
        )

        attack_type = ""
        if self.multiclass_pipeline and (pred == 1 or prob > 0.40):
            mc_pred = int(self.multiclass_pipeline.predict(vector)[0])
            attack_type = self.int_to_attack.get(mc_pred, "suspicious_payload")

        ae_anomaly = False
        recon_error = 0.0
        if self.autoencoder:
            try:
                scaler = self.autoencoder.named_steps["scaler"]
                model = self.autoencoder.named_steps["model"]
                scaled_vec = scaler.transform(vector)
                reconstructed = model.predict(scaled_vec)
                recon_error = float(np.mean(np.power(scaled_vec - reconstructed, 2)))
                ae_anomaly = recon_error > (self.autoencoder_threshold * 2.5)
            except Exception as e:
                log.debug(f"Autoencoder error: {e}")

        iso_anomaly = False
        iso_score = 0.0
        if self.isolation_forest:
            try:
                raw = self.isolation_forest.predict(vector)[0]
                score = float(self.isolation_forest.decision_function(vector)[0])
                iso_score = max(0.0, min(1.0, (-score + 0.5)))
                iso_anomaly = (raw == -1)
            except Exception as e:
                log.debug(f"Isolation forest error: {e}")

        return {
            "is_malicious": pred == 1,
            "confidence": round(prob, 4),
            "attack_type": attack_type,
            "ae_anomaly": ae_anomaly,
            "recon_error": round(recon_error, 5),
            "iso_anomaly": iso_anomaly,
            "iso_score": round(iso_score, 4),
            "features": feat_dict,
        }


class IPBlocklist:
    def __init__(self, persist_path: str = os.path.join(LOG_DIR, "ip_blocklist.json")):
        self.persist_path = persist_path
        self._blocked: Dict[str, Dict] = {}
        self._load()

    def _load(self):
        if os.path.exists(self.persist_path):
            try:
                with open(self.persist_path, "r", encoding="utf-8") as f:
                    self._blocked = json.load(f)
            except Exception as e:
                log.warning(f"Could not load blocklist: {e}")

    def _save(self):
        try:
            with open(self.persist_path, "w", encoding="utf-8") as f:
                json.dump(self._blocked, f, indent=2)
        except Exception as e:
            log.warning(f"Could not save blocklist: {e}")

    def is_blocked(self, ip: str) -> Tuple[bool, str]:
        if ip not in self._blocked:
            return False, ""
        entry = self._blocked[ip]
        if entry.get("expires") and time.time() > entry["expires"]:
            del self._blocked[ip]
            self._save()
            return False, ""
        return True, entry.get("reason", "Blocked")

    def ban(self, ip: str, reason: str, duration_seconds: Optional[int] = None):
        self._blocked[ip] = {
            "reason": reason,
            "banned_at": datetime.utcnow().isoformat() + "Z",
            "expires": time.time() + duration_seconds if duration_seconds else None,
        }
        self._save()
        log.warning(f"BANNED IP: {ip} | Reason: {reason} | Duration: {duration_seconds}s")

    def unban(self, ip: str):
        self._blocked.pop(ip, None)
        self._save()

    def clear(self):
        self._blocked.clear()
        if os.path.exists(self.persist_path):
            try:
                os.remove(self.persist_path)
            except Exception as e:
                log.warning(f"Could not remove blocklist file: {e}")

    def list_all(self) -> Dict[str, Dict]:
        return dict(self._blocked)


class RateLimiter:
    def __init__(self, max_requests: int = 20, window_seconds: int = 60, flood_limit: int = 50):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.flood_limit = flood_limit
        self.requests: Dict[str, List[float]] = defaultdict(list)

    def check(self, client_ip: str) -> Tuple[bool, str]:
        now = time.time()
        window_start = now - self.window_seconds

        # Keep timestamps within the window
        reqs = [t for t in self.requests[client_ip] if t > window_start]
        reqs.append(now)
        self.requests[client_ip] = reqs

        count = len(reqs)
        if count > self.flood_limit:
            return True, f"HTTP Flood detected ({count} req in {self.window_seconds}s)"
        if count > self.max_requests:
            return True, f"Rate limit exceeded ({count}/{self.max_requests} req in {self.window_seconds}s)"
        return False, ""

    def is_rate_limited(self, client_ip: str) -> bool:
        blocked, _ = self.check(client_ip)
        return blocked

    def clear(self):
        self.requests.clear()

class HeaderScorer:
    _SCANNER = re.compile(
        r"sqlmap|nikto|nmap|burpsuite|hydra|nuclei|dirbuster|gobuster|wfuzz|masscan|zgrab|metasploit|acunetix|nessus",
        re.I
    )

    def is_scanner(self, ua: str) -> bool:
        return bool(self._SCANNER.search(ua or ""))

    def score(self, headers: dict, method: str) -> Tuple[int, List[str]]:
        score, reasons = 0, []
        ua = headers.get("user-agent", "").lower()

        if not headers.get("host"):
            score += 50; reasons.append("missing Host")
        if not headers.get("user-agent"):
            score += 30; reasons.append("missing UA")
        if self._SCANNER.search(ua):
            score += 100; reasons.append("scanner UA")
        if method in ("POST", "PUT") and not headers.get("content-type"):
            score += 25; reasons.append(f"{method} no Content-Type")
        if headers.get("x-forwarded-for", "").count(",") > 4:
            score += 20; reasons.append("excessive XFF hops")

        return score, reasons


class ExtensionProbeDetector:
    _DANGEROUS = {
        ".php", ".asp", ".aspx", ".jsp", ".cgi", ".pl",
        ".sh", ".env", ".bak", ".config", ".sql", ".db", ".git", ".yml", ".ini"
    }

    def __init__(self):
        self._counts: Dict[str, int] = defaultdict(int)

    def check(self, ip: str, path: str) -> Tuple[bool, str]:
        ext = os.path.splitext(path.lower())[1]
        if ext in self._DANGEROUS:
            self._counts[ip] += 1
            if self._counts[ip] >= PROBE_LIMIT:
                return True, f"Extension probing ({self._counts[ip]}x {ext})"
        return False, ""


class RuleEngine:
    _SQLI = re.compile(
        r"('\s*(?:or|and)\s*'?\w+'?\s*=\s*'?\w+"
        r"|(?:\b(?:or|and)\b\s+\(?\d+\s*=\s*\d+\)?)"
        r"|'\s*(?:or|and)\s*[\d\w]+"
        r"|\bunion\b.{0,30}\bselect\b"
        r"|\bselect\b.{0,50}\bfrom\b"
        r"|\bdrop\s+table\b|\binsert\s+into\b|\bdelete\s+from\b"
        r"|\bwaitfor\s+delay\b|\bsleep\s*\(\s*\d+\s*\)"
        r"|'\s*;\s*(?:drop|delete|insert|update)\b"
        r"|\b(?:exec|execute)\s*\("
        r"|\bextractvalue\s*\(|\bupdatexml\s*\(|\bexp\s*\(~"
        r"|0x[0-9a-f]{6,}\b)",
        re.I
    )

    _XSS = re.compile(
        r"(<script[\s>]|</script>|javascript\s*:"
        r"|on(?:load|error|click|mouseover|focus|blur|submit|input)\s*="
        r"|<iframe[\s>]|document\.cookie|\beval\s*\("
        r"|<svg[\s>].{0,40}on\w+\s*="
        r"|<img[^>]+on\w+\s*="
        r"|expression\s*\()",
        re.I
    )

    _CMD = re.compile(
        r"((?:;|\||&&)\s*(?:cat|wget|curl|bash|sh|nc|netcat|python|perl|ruby|id|whoami)\b"
        r"|/etc/(?:passwd|shadow)"
        r"|\|\s*(?:bash|sh)\b"
        r"|`[^`]{1,50}`"
        r"|\$\((?:cat|id|whoami|ls|uname)[^)]*\)"
        r"|\$IFS(?:\$|\d|\b))",
        re.I
    )

    _PATH = re.compile(
        r"(\.\.[/\\]|%2e%2e[%2f%5c/\\]|%252e%252e|\.\.[%2f%5c]|\\\\\w+\\"
        r"|/\.env\b|/\.git\b|/wp-config\.php\b|/backup\.sql\b|/server-status\b)",
        re.I
    )

    _LOG4SHELL = re.compile(
        r"(\$\{.*j.*n.*d.*i.*:"
        r"|\$\{.*(?::|-|lower|upper|base64|date|env|sys|main).*?\}"
        r"|\$\{jndi:)",
        re.I
    )

    _XXE = re.compile(r"(<!DOCTYPE[^>]+SYSTEM|<!ENTITY[^>]+SYSTEM)", re.I)

    _SSRF = re.compile(
        r"(169\.254\.169\.254|metadata\.google\.internal"
        r"|gopher://|dict://|ftp://(?:127|192\.168|10\.)"
        r"|http://(?:127\.|0\.|10\.|192\.168\.|172\.(?:1[6-9]|2\d|3[01])\.)"
        r"|2130706433|0x7f000001|file:///)",
        re.I
    )

    _JWT = re.compile(
        r"eyJ[a-zA-Z0-9_-]+\.eyJ[a-zA-Z0-9_-]+\."
        r"(?:forged|injected|tampered|none|invalid|bypass)",
        re.I
    )

    def check(self, payload: str, query_and_body: str = "") -> Tuple[bool, str]:
        if not query_and_body:
            query_and_body = payload

        # De-obfuscate inline SQL comments
        normalized_payload = re.sub(r"/\*.*?\*/", " ", payload)
        normalized_payload = re.sub(r"\s+", " ", normalized_payload)

        # De-obfuscate Log4Shell nested lookups
        deobf_log4j = payload
        for _ in range(3):
            deobf_log4j = re.sub(r"\$\{(?:lower|upper):([a-zA-Z0-9_-]+)\}", r"\1", deobf_log4j, flags=re.I)
            deobf_log4j = re.sub(r"\$\{::-([a-zA-Z0-9_-]+)\}", r"\1", deobf_log4j, flags=re.I)

        if self._LOG4SHELL.search(payload) or self._LOG4SHELL.search(deobf_log4j) or "jndi:" in deobf_log4j.lower():
            return True, "Log4Shell"
        if self._PATH.search(payload):
            return True, "Path Traversal"
        if self._XXE.search(payload):
            return True, "XXE Injection"
        if self._CMD.search(payload):
            return True, "Command Injection"
        if self._XSS.search(payload):
            return True, "Cross-Site Scripting"
        if self._SQLI.search(payload) or self._SQLI.search(normalized_payload):
            return True, "SQL Injection"
        if query_and_body and self._SSRF.search(query_and_body):
            return True, "SSRF"
        if query_and_body and self._JWT.search(query_and_body):
            return True, "JWT Abuse"

        return False, ""

    def is_safe_passthrough(self, method: str, path: str, query_str: str, body_str: str, ua: str = "") -> bool:
        if method not in ("GET", "HEAD", "OPTIONS", "POST"):
            return False

        # Fast discard of obvious attack signatures & sensitive probes
        raw_combined = f"{path}?{query_str} {ua}".lower()
        if any(tok in raw_combined for tok in (
            "<script", "<svg", "<img", "javascript:", "${", "jndi:",
            "../", "..\\", "%2e%2e", "/*",
            "/.env", "/.git", "/wp-config.php", "/backup.sql", "/server-status"
        )):
            return False

        if method == "POST" and body_str:
            lower_body = body_str.lower()
            dangerous_tokens = (
                "<script", "<svg", "<iframe", "${", "jndi:",
                "/*", "union", "waitfor delay", "extractvalue(",
                "/etc/passwd", "system(", "eval("
            )
            if any(tok in lower_body for tok in dangerous_tokens):
                return False

        return True


class WAFLogger:
    def __init__(self, log_path: str = os.path.join(LOG_DIR, "aiwaf_traffic.jsonl")):
        self.log_path = log_path

    def record(self, request_id: str, method: str, url: str, client_ip: str, result: dict, blocked_by: str = "allowed"):
        entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "request_id": request_id,
            "method": method,
            "url": url,
            "client_ip": client_ip,
            "is_malicious": result.get("is_malicious", False),
            "confidence": result.get("confidence", 0.0),
            "attack_type": result.get("attack_type", ""),
            "latency_ms": result.get("latency_ms", 0.0),
            "blocked_by": blocked_by,
        }
        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception as e:
            log.warning(f"Log write error: {e}")

    def stats(self) -> dict:
        if not os.path.exists(self.log_path):
            return {"message": "No traffic logged yet."}
        entries = []
        with open(self.log_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    entries.append(json.loads(line.strip()))
                except Exception:
                    pass
        if not entries:
            return {"message": "Log file is empty."}

        total = len(entries)
        blocked = sum(1 for e in entries if e.get("is_malicious"))
        ml_e = [e for e in entries if e.get("confidence", 0) > 0]
        avg_conf = sum(e["confidence"] for e in ml_e) / max(len(ml_e), 1)
        avg_lat = sum(e.get("latency_ms", 0) for e in entries) / total

        attack_breakdown: Dict[str, int] = {}
        for e in entries:
            if e.get("is_malicious"):
                at = e.get("attack_type") or e.get("blocked_by", "unknown")
                attack_breakdown[at] = attack_breakdown.get(at, 0) + 1

        top_ips: Dict[str, int] = {}
        for e in entries:
            if e.get("is_malicious"):
                ip = e.get("client_ip", "unknown")
                top_ips[ip] = top_ips.get(ip, 0) + 1
        top_ips = dict(sorted(top_ips.items(), key=lambda x: x[1], reverse=True)[:10])

        return {
            "total_requests": total,
            "allowed": total - blocked,
            "blocked": blocked,
            "block_rate_pct": round(blocked / max(total, 1) * 100, 2),
            "avg_confidence": round(avg_conf, 4),
            "avg_latency_ms": round(avg_lat, 3),
            "attack_breakdown": attack_breakdown,
            "top_attacking_ips": top_ips,
        }

    def clear(self):
        open(self.log_path, "w", encoding="utf-8").close()


shared_blocklist = IPBlocklist()
shared_waf_logger = WAFLogger()


class AIWAFMiddleware:
    WHITELIST = {
        "/health", "/ping", "/favicon.ico",
        "/docs", "/redoc", "/openapi.json",
        "/waf/stats", "/waf/inspect", "/waf/reset", "/waf/blocklist", "/waf/dashboard", "/waf/reload"
    }

    def __init__(self, app: ASGIApp, block_threshold: float = AIWAF_THRESHOLD, dry_run: bool = AIWAF_DRY_RUN):
        self.app = app
        self.threshold = block_threshold
        self.dry_run = dry_run
        self.models = ModelLoader()
        self.blocklist = shared_blocklist
        self.logger = shared_waf_logger
        self.rate = RateLimiter()
        self.headers = HeaderScorer()
        self.probes = ExtensionProbeDetector()
        self.rules = RuleEngine()
        log.info(f"AIWAF online (Dry-Run: {dry_run}, Threshold: {block_threshold})")

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        body = b""
        more_body = True
        while more_body:
            message = await receive()
            body += message.get("body", b"")
            more_body = message.get("more_body", False)

        has_read = False

        async def replay_receive():
            nonlocal has_read
            if not has_read:
                has_read = True
                return {"type": "http.request", "body": body, "more_body": False}
            return {"type": "http.request", "body": b"", "more_body": False}

        method = scope["method"]
        path = scope["path"]
        headers = {k.decode("utf-8").lower(): v.decode("utf-8", errors="replace") for k, v in scope.get("headers", [])}
        query_str = scope.get("query_string", b"").decode("utf-8", errors="replace")
        body_str = body.decode("utf-8", errors="replace")
        
        # --- THIS IS THE UPDATED PART ---
        client = scope.get("client")
        raw_ip = client[0] if client else "127.0.0.1"
        xff = headers.get("x-forwarded-for", "")
        client_ip = xff.split(",")[0].strip() if xff else headers.get("x-real-ip", raw_ip)
        # ---------------------------------

        scheme = scope.get("scheme", "http")
        server = scope.get("server", ("127.0.0.1", 8000))
        url_str = f"{scheme}://{server[0]}:{server[1]}{path}" + (f"?{query_str}" if query_str else "")
        request_id = str(uuid.uuid4())[:8]
        ua = headers.get("user-agent", "")
        t_start = time.perf_counter()

        if path in self.WHITELIST or path.startswith("/waf/"):
            await self.app(scope, replay_receive, send)
            return

        async def send_block(reason: str, confidence: float = 1.0, attack_type: str = ""):
            latency = (time.perf_counter() - t_start) * 1000
            log.warning(f"[{request_id}] BLOCKED {method} {path} | Reason: {reason} | IP: {client_ip}")
            self.logger.record(
                request_id, method, url_str, client_ip,
                {"is_malicious": True, "confidence": confidence, "attack_type": attack_type, "latency_ms": round(latency, 2)},
                blocked_by=reason
            )
            accept = headers.get("accept", "")
            is_api = "application/json" in accept or "json" in accept
            at_clean = attack_type.replace("Attack pattern: ", "") or reason.replace("Attack pattern: ", "")

            if is_api:
                body_resp = json.dumps({
                    "status": 403,
                    "error": "Request blocked by AIWAF",
                    "request_id": request_id,
                    "reason": reason,
                    "confidence": confidence,
                    "attack_type": at_clean,
                }).encode("utf-8")
                ct = b"application/json"
            else:
                body_resp = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Request Blocked</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{background:#f8f9fa;font-family:'Inter',system-ui,sans-serif;min-height:100vh;display:flex;flex-direction:column}}
.top-bar{{height:52px;background:#fff;border-bottom:1px solid #e5e7eb;display:flex;align-items:center;padding:0 32px;gap:12px}}
.brand{{font-size:14px;font-weight:600;color:#111;font-family:'JetBrains Mono',monospace}}
.brand span{{background:#111;color:#fff;padding:2px 6px;border-radius:3px;font-size:11px;margin-right:4px}}
.nav-link{{font-size:13px;color:#6b7280;text-decoration:none;margin-left:auto}}
.nav-link:hover{{color:#111}}
.main{{flex:1;display:flex;align-items:center;justify-content:center;padding:40px 20px}}
.card{{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:40px;max-width:480px;width:100%;box-shadow:0 1px 3px rgba(0,0,0,.06)}}
.icon{{width:44px;height:44px;border-radius:8px;background:#fef2f2;border:1px solid #fecaca;display:flex;align-items:center;justify-content:center;margin-bottom:20px}}
.icon svg{{width:20px;height:20px;color:#dc2626;stroke:#dc2626}}
.code{{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.8px;color:#dc2626;margin-bottom:8px}}
h1{{font-size:20px;font-weight:600;color:#111;letter-spacing:-.3px;margin-bottom:8px}}
.desc{{font-size:14px;color:#6b7280;line-height:1.6;margin-bottom:24px}}
.detail-row{{display:flex;align-items:center;justify-content:space-between;padding:10px 0;border-bottom:1px solid #f3f4f6;font-size:13px}}
.detail-row:last-of-type{{border-bottom:none}}
.detail-label{{color:#9ca3af;font-weight:500}}
.detail-val{{color:#111;font-family:'JetBrains Mono',monospace;font-size:12px}}
.detail-val.red{{color:#dc2626}}
.detail-val.green{{color:#16a34a}}
.actions{{display:flex;gap:10px;margin-top:24px}}
.btn{{display:inline-flex;align-items:center;padding:9px 18px;border-radius:6px;font-size:13px;font-weight:500;text-decoration:none;cursor:pointer;border:none;font-family:'Inter',sans-serif;transition:background 120ms}}
.btn-back{{background:#111;color:#fff}}.btn-back:hover{{background:#333}}
.btn-ghost{{background:transparent;color:#6b7280;border:1px solid #e5e7eb}}.btn-ghost:hover{{background:#f9fafb;color:#111}}
.footer{{padding:16px 32px;border-top:1px solid #e5e7eb;display:flex;align-items:center;justify-content:space-between;font-size:11px;color:#9ca3af;font-family:'JetBrains Mono',monospace}}
</style>
</head>
<body>
<div class="top-bar">
  <div class="brand"><span>AIWAF</span> Security</div>
  <a href="/" class="nav-link">Return to app</a>
</div>
<div class="main">
  <div class="card">
    <div class="icon">
      <svg fill="none" stroke-width="1.5" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
        <path stroke-linecap="round" stroke-linejoin="round" d="M12 9v3.75m-9.303 3.376c-.866 1.5.217 3.374 1.948 3.374h14.71c1.73 0 2.813-1.874 1.948-3.374L13.949 3.378c-.866-1.5-3.032-1.5-3.898 0L2.697 16.126zM12 15.75h.007v.008H12v-.008z"/>
      </svg>
    </div>
    <div class="code">403 Forbidden</div>
    <h1>Request blocked</h1>
    <p class="desc">This request was identified as potentially malicious and has been blocked by AIWAF.</p>
    <div class="detail-row"><span class="detail-label">Request ID</span><span class="detail-val">{request_id}</span></div>
    <div class="detail-row"><span class="detail-label">Threat detected</span><span class="detail-val red">{at_clean}</span></div>
    <div class="detail-row"><span class="detail-label">Confidence</span><span class="detail-val red">{int(confidence*100)}%</span></div>
    <div class="detail-row"><span class="detail-label">Protected by</span><span class="detail-val green">AIWAF v2.0.0</span></div>
    <div class="actions">
      <a href="javascript:history.back()" class="btn btn-back">Go back</a>
      <a href="/" class="btn btn-ghost">Home</a>
    </div>
  </div>
</div>
<div class="footer">
  <span>AIWAF Security &mdash; AI-Based Web Application Firewall</span>
  <span>Blocked at {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC</span>
</div>
</body>
</html>""".encode("utf-8")
                ct = b"text/html"

            await send({"type": "http.response.start", "status": 403, "headers": [
                [b"content-type", ct],
                [b"x-aiwaf-decision", b"blocked"],
                [b"x-aiwaf-reason", reason.encode("utf-8")]
            ]})
            await send({"type": "http.response.body", "body": body_resp})

        # L1: IP Blocklist
        is_blocked, b_reason = self.blocklist.is_blocked(client_ip)
        if is_blocked and not self.dry_run:
            await send_block(f"IP blocked: {b_reason}")
            return

        # L2 & L3: Rate Limiting & Floods
        r_blocked, r_reason = self.rate.check(client_ip)
        if r_blocked:
            if "Flood" in r_reason:
                self.blocklist.ban(client_ip, r_reason, duration_seconds=300)
            if not self.dry_run:
                await send_block(r_reason)
                return

        # L4: Attack Scanners in UA
        if self.headers.is_scanner(ua):
            self.blocklist.ban(client_ip, f"Scanner UA: {ua[:60]}", duration_seconds=3600)
            if not self.dry_run:
                await send_block(f"Scanner tool: {ua[:40]}")
                return

        # L5: Header Scorer
        h_score, h_reasons = self.headers.score(headers, method)
        if h_score >= HEADER_BLOCK_SCORE and not self.dry_run:
            await send_block(f"Suspicious headers: {', '.join(h_reasons)}", confidence=round(h_score / 100, 2))
            return

        # L6: File Extension Probing
        p_blocked, p_reason = self.probes.check(client_ip, path)
        if p_blocked:
            self.blocklist.ban(client_ip, p_reason, duration_seconds=1800)
            if not self.dry_run:
                await send_block(p_reason)
                return

        # L7: Deterministic Rule Engine
        payload_eval = normalise(f"{path} {query_str} {body_str} {ua}")
        query_and_body = normalise(f"{query_str} {body_str}")
        rule_blocked, rule_reason = self.rules.check(payload_eval, query_and_body)
        if rule_blocked and not self.dry_run:
            await send_block(f"Attack pattern: {rule_reason}", confidence=1.0, attack_type=rule_reason)
            return

        # L8: Fast Safe Passthrough
        if self.rules.is_safe_passthrough(method, path, query_str, body_str, ua):
            latency = (time.perf_counter() - t_start) * 1000
            self.logger.record(
                request_id, method, url_str, client_ip,
                {"is_malicious": False, "confidence": 0.0, "attack_type": "", "latency_ms": round(latency, 2)},
                blocked_by="allowed"
            )
            await self.app(scope, replay_receive, send)
            return

        # L9-L11: ML & Anomaly Inference
        try:
            result = self.models.predict(url_str, body_str, headers, method)
            is_mal = result["is_malicious"]
            confidence = result["confidence"]
            attack_type = result["attack_type"]
            iso_anomaly = result["iso_anomaly"]
            iso_score = result["iso_score"]
            ae_anomaly = result["ae_anomaly"]

            req_threshold = 0.85 if attack_type in ("unknown_attack", "") else self.threshold
            ml_block = is_mal and confidence >= req_threshold
            anomaly_block = (ae_anomaly or (iso_anomaly and iso_score > 0.85)) and confidence > 0.60

            latency = (time.perf_counter() - t_start) * 1000

            if ml_block or anomaly_block:
                src = "ML" if ml_block else "Anomaly Detector"
                conf = confidence if ml_block else iso_score
                reason = f"{src} detection" + (f": {attack_type}" if attack_type else "")
                if not self.dry_run:
                    await send_block(reason, round(conf, 4), attack_type)
                    return
            else:
                self.logger.record(
                    request_id,
                    method,
                    url_str,
                    client_ip,
                    {
                        "is_malicious": False,
                        "confidence": round(confidence, 4),
                        "attack_type": "",
                        "latency_ms": round(latency, 2),
                    },
                    blocked_by="allowed",
                )
        except Exception as e:
            log.error(f"[{request_id}] ML error: {e}")

        await self.app(scope, replay_receive, send)


_app = FastAPI(title="AIWAF Engine v2", version="2.0.0")
shared_waf_middleware: Optional[AIWAFMiddleware] = None


@_app.get("/health")
async def health():
    return {"status": "ok", "service": "aiwaf", "version": "2.0.0"}


@_app.get("/waf/stats")
async def waf_stats():
    return shared_waf_logger.stats()


@_app.get("/waf/reset")
async def waf_reset(request: Request):
    shared_blocklist.clear()
    if shared_waf_middleware and hasattr(shared_waf_middleware, "rate"):
        shared_waf_middleware.rate.clear()
    return JSONResponse({"status": "ok", "message": "All IP bans, rate counters, and blocklists cleared."})


@_app.get("/waf/blocklist")
async def get_blocklist():
    return {"blocked_ips": shared_blocklist.list_all(), "count": len(shared_blocklist.list_all())}


@_app.post("/waf/ban/{ip}")
async def ban_ip(ip: str, reason: str = "Manual ban", duration: int = 3600):
    shared_blocklist.ban(ip, reason, duration_seconds=duration)
    return {"message": f"IP {ip} banned for {duration}s", "reason": reason}


@_app.delete("/waf/unban/{ip}")
async def unban_ip(ip: str):
    shared_blocklist.unban(ip)
    return {"message": f"IP {ip} unbanned."}


@_app.post("/waf/reload")
async def waf_reload():
    if shared_waf_middleware:
        shared_waf_middleware.models.reload()
    return {"status": "success", "message": "Models hot-reloaded successfully."}


@_app.api_route("/waf/inspect", methods=["GET", "POST"])
async def waf_inspect(request: Request):
    body = await request.body()
    feat = extract_features_single_request({
        "url": str(request.url),
        "content": body.decode("utf-8", "replace"),
        "headers": dict(request.headers),
        "method": request.method,
    })
    return {"features": feat, "feature_count": len(feat)}


@_app.get("/waf/dashboard", response_class=FastAPIResponse)
async def waf_dashboard():
    stats = shared_waf_logger.stats()
    all_logs = []
    if os.path.exists(shared_waf_logger.log_path):
        with open(shared_waf_logger.log_path, encoding="utf-8") as f:
            for line in f:
                try:
                    all_logs.append(json.loads(line.strip()))
                except Exception:
                    pass

    recent = list(reversed(all_logs[-60:]))
    blocked_log = [l for l in recent if l.get("is_malicious")][:20]

    total = stats.get("total_requests", 0)
    blocked = stats.get("blocked", 0)
    allowed = stats.get("allowed", 0)
    blk_rate = stats.get("block_rate_pct", 0.0)

    ATTACK_COLORS = {
        "SQL Injection": "#cc2200", "XSS": "#cc7700", "Cross-Site Scripting": "#cc7700",
        "Command Injection": "#7733cc", "Path Traversal": "#0055cc", "SSRF": "#007799",
        "Log4Shell": "#cc0044", "XXE": "#cc5500", "JWT Abuse": "#8800cc",
        "Rate Limiting": "#666666", "unknown_attack": "#995500", "Scanner": "#cc0077",
    }

    CSS = """
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
html{font-size:14px;-webkit-font-smoothing:antialiased}
:root{
  --bg:#0c0c0c;--bg2:#141414;--bg3:#1c1c1c;
  --border:#252525;--border2:#333;
  --text:#e4e4e4;--text2:#888;--text3:#555;
  --accent:#4d8fff;--red:#ff4422;--green:#22cc66;--amber:#ffbb33;
  --mono:'JetBrains Mono','Fira Code',monospace;
  --sans:'Inter',system-ui,sans-serif;
}
[data-theme=light]{
  --bg:#ffffff;--bg2:#f5f5f5;--bg3:#eeeeee;
  --border:#e0e0e0;--border2:#ccc;
  --text:#111;--text2:#666;--text3:#aaa;
  --accent:#0055cc;--red:#cc2200;--green:#007733;--amber:#996600;
}
body{background:var(--bg);color:var(--text);font-family:var(--sans);line-height:1.5}
a{color:inherit;text-decoration:none}
.nav{position:sticky;top:0;z-index:100;height:46px;background:var(--bg);border-bottom:1px solid var(--border);display:flex;align-items:center;padding:0 20px;gap:20px}
.brand{font-family:var(--mono);font-size:12px;font-weight:600;display:flex;align-items:center;gap:8px}
.brand-mark{background:var(--text);color:var(--bg);padding:2px 5px;border-radius:2px;font-size:10px}
.nav-links{display:flex;gap:2px}
.nav-a{font-size:12px;color:var(--text2);padding:4px 8px;border-radius:3px;transition:color 100ms,background 100ms}
.nav-a:hover,.nav-a.on{color:var(--text);background:var(--bg3)}
.nav-right{margin-left:auto;display:flex;align-items:center;gap:10px;font-family:var(--mono);font-size:11px;color:var(--text3)}
.live{display:flex;align-items:center;gap:5px}
.dot{width:5px;height:5px;border-radius:50%;background:var(--green);animation:p 2s infinite}
@keyframes p{0%,100%{opacity:1}50%{opacity:.3}}
.btn{display:inline-flex;align-items:center;gap:5px;padding:5px 10px;font-size:12px;font-family:var(--sans);border:1px solid var(--border);border-radius:3px;background:transparent;color:var(--text2);cursor:pointer;transition:background 100ms,color 100ms}
.btn:hover{background:var(--bg3);color:var(--text)}
.theme-btn{width:28px;height:28px;padding:0;justify-content:center}
.stat-row{display:grid;grid-template-columns:repeat(4,1fr);border-bottom:1px solid var(--border)}
.stat{padding:18px 20px;border-right:1px solid var(--border)}
.stat:last-child{border-right:none}
.stat-k{font-size:10px;font-weight:600;text-transform:uppercase;letter-spacing:.6px;color:var(--text3);margin-bottom:7px}
.stat-v{font-family:var(--mono);font-size:26px;font-weight:600;letter-spacing:-1px;line-height:1}
.stat-n{font-size:11px;color:var(--text3);margin-top:4px;font-family:var(--mono)}
.main{display:grid;grid-template-columns:1fr 280px;border-bottom:1px solid var(--border)}
.left{border-right:1px solid var(--border)}
.sec{height:34px;display:flex;align-items:center;justify-content:space-between;padding:0 14px;border-bottom:1px solid var(--border);font-size:10px;font-weight:600;text-transform:uppercase;letter-spacing:.5px;color:var(--text3)}
.feed-row{display:flex;align-items:center;height:32px;padding:0 14px;border-bottom:1px solid var(--border);font-family:var(--mono);font-size:11px;border-left:2px solid transparent;transition:background 80ms}
.feed-row:hover{background:var(--bg2)}
.feed-row.bl{border-left-color:var(--red)}
.feed-row.ok{border-left-color:var(--green)}
.ft{color:var(--text3);width:62px;flex-shrink:0}
.fm{color:var(--accent);width:38px;flex-shrink:0}
.fp{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:var(--text2)}
.fi{width:96px;color:var(--text3);flex-shrink:0;text-align:right}
.fs{width:110px;flex-shrink:0;text-align:right}
.tag{display:inline-flex;padding:1px 6px;font-size:10px;font-weight:600;font-family:var(--mono);border-radius:2px}
.tag-r{background:rgba(255,68,34,.1);color:var(--red)}
.tag-g{background:rgba(34,204,102,.1);color:var(--green)}
.bk-row{display:flex;align-items:center;gap:8px;padding:8px 14px;border-bottom:1px solid var(--border);font-family:var(--mono);font-size:11px}
.bk-row:last-child{border-bottom:none}
.bk-dot{width:6px;height:6px;border-radius:50%;flex-shrink:0}
.bk-name{flex:1;color:var(--text2);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.bk-bg{width:50px;height:2px;background:var(--bg3);border-radius:1px;overflow:hidden;flex-shrink:0}
.bk-bar{height:100%;border-radius:1px}
.bk-n{width:22px;text-align:right;color:var(--red);font-weight:600}
.ip-row{display:flex;align-items:center;padding:7px 14px;border-bottom:1px solid var(--border);font-family:var(--mono);font-size:11px}
.ip-row:last-child{border-bottom:none}
.ip-a{flex:1;color:var(--text2)}
.ip-n{color:var(--text3)}
.chart-area{display:flex;align-items:flex-end;gap:2px;height:60px;padding:8px 14px 0}
.bar-g{flex:1;display:flex;flex-direction:column;align-items:center;gap:3px;height:52px}
.bar-inner{width:100%;display:flex;align-items:flex-end;gap:1px;flex:1}
.bar{width:48%;border-radius:1px 1px 0 0;min-height:1px}
.bar-l{font-family:var(--mono);font-size:9px;color:var(--text3)}
.atk-table{width:100%;border-collapse:collapse;font-family:var(--mono);font-size:11px}
.atk-table th{font-size:9px;font-weight:600;text-transform:uppercase;letter-spacing:.4px;color:var(--text3);padding:7px 14px;text-align:left;border-bottom:1px solid var(--border)}
.atk-table td{padding:8px 14px;color:var(--text2);border-bottom:1px solid var(--border)}
.atk-table tr:hover td{background:var(--bg2)}
.atk-table tr:last-child td{border-bottom:none}
.layers{display:grid;grid-template-columns:repeat(6,1fr)}
.layer{padding:10px 12px;border-right:1px solid var(--border);border-bottom:1px solid var(--border);font-family:var(--mono);font-size:10px}
.layer:nth-child(6n){border-right:none}
.layer:nth-last-child(-n+6){border-bottom:none}
.l-n{color:var(--text3);margin-bottom:2px}
.l-name{color:var(--text);font-weight:500;margin-bottom:3px}
.l-ok{color:var(--green)}
.empty{padding:28px;text-align:center;font-family:var(--mono);font-size:11px;color:var(--text3)}
@media(max-width:768px){.stat-row{grid-template-columns:repeat(2,1fr)}.main{grid-template-columns:1fr}.layers{grid-template-columns:repeat(3,1fr)}}
"""

    feed_html = ""
    for e in recent[:40]:
        bl = e.get("is_malicious", False)
        cls = "bl" if bl else "ok"
        at = e.get("attack_type", "") or e.get("blocked_by", "")
        at_short = at[:14] if at else ""
        tag = f'<span class="tag tag-r">{at_short}</span>' if bl else '<span class="tag tag-g">ok</span>'
        ts = e.get("timestamp", "")
        try:
            time_str = ts[11:19]
        except Exception:
            time_str = ""
        path_display = e.get("url", "")[:60].split("?")[0].split("//")[-1].split("/", 1)[-1]
        feed_html += f"""
        <div class="feed-row {cls}">
          <span class="ft">{time_str}</span>
          <span class="fm">{e.get('method','GET')}</span>
          <span class="fp">/{path_display}</span>
          <span class="fi">{e.get('client_ip','')}</span>
          <span class="fs">{tag}</span>
        </div>"""
    if not feed_html:
        feed_html = '<div class="empty">No requests recorded yet.</div>'

    bk = stats.get("attack_breakdown", {})
    mx = max(bk.values(), default=1)
    bd_html = ""
    for k, v in sorted(bk.items(), key=lambda x: x[1], reverse=True)[:8]:
        c = ATTACK_COLORS.get(k, "#888888")
        bd_html += f"""
        <div class="bk-row">
          <div class="bk-dot" style="background:{c}"></div>
          <div class="bk-name">{k}</div>
          <div class="bk-bg"><div class="bk-bar" style="width:{int(v/mx*100)}%;background:{c}"></div></div>
          <div class="bk-n">{v}</div>
        </div>"""
    if not bd_html:
        bd_html = '<div class="empty">No attacks logged yet.</div>'

    top_ips = stats.get("top_attacking_ips", {})
    ip_html = "".join(f'<div class="ip-row"><div class="ip-a">{ip}</div><div class="ip-n">{n}</div></div>' for ip, n in list(top_ips.items())[:8])
    if not ip_html:
        ip_html = '<div class="empty">No IP telemetry.</div>'

    hourly: dict = defaultdict(lambda: {"total": 0, "blocked": 0})
    for e in all_logs:
        try:
            h = e["timestamp"][11:13]
            hourly[h]["total"] += 1
            if e.get("is_malicious"):
                hourly[h]["blocked"] += 1
        except Exception:
            pass

    now_h = datetime.utcnow().hour
    chart_html = ""
    mx_h = 1
    bars = []
    for i in range(12):
        h = (now_h - 11 + i) % 24
        hk = f"{h:02d}"
        d = hourly.get(hk, {"total": 0, "blocked": 0})
        bars.append({"l": hk, "t": d["total"], "b": d["blocked"]})
        if d["total"] > mx_h:
            mx_h = d["total"]

    for b in bars:
        th = max(int(b["t"] / mx_h * 44), 1) if b["t"] else 1
        bh = max(int(b["b"] / mx_h * 44), 1) if b["b"] else 0
        chart_html += f"""
        <div class="bar-g">
          <div class="bar-inner">
            <div class="bar" style="height:{th}px;background:rgba(34,204,102,0.35)"></div>
            <div class="bar" style="height:{bh}px;background:var(--red)"></div>
          </div>
          <div class="bar-l">{b['l']}</div>
        </div>"""

    atk_rows = ""
    for e in blocked_log[:12]:
        at = e.get("attack_type", "") or e.get("blocked_by", "unknown")
        c = ATTACK_COLORS.get(at, "#888")
        ts = e.get("timestamp", "")[11:19]
        conf = f"{int(e.get('confidence',0)*100)}%"
        path_str = e.get("url", "")[:50].split("?")[0].split("//")[-1].split("/", 1)[-1]
        atk_rows += f"""<tr>
          <td>{ts}</td>
          <td style="color:var(--accent)">{e.get('method','GET')}</td>
          <td style="max-width:160px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">/{path_str}</td>
          <td>{e.get('client_ip','')}</td>
          <td><span class="tag" style="background:{c}22;color:{c}">{at[:18]}</span></td>
          <td style="color:var(--text3)">{conf}</td>
        </tr>"""
    if not atk_rows:
        atk_rows = '<tr><td colspan="6" class="empty">No attacks blocked yet.</td></tr>'

    layer_names = [
        "IP Blocklist", "Rate Limiter", "Flood Detect", "Scanner UA",
        "Header Score", "Probe Detector", "Rule Engine", "Safe Pass",
        "ML Binary", "Autoencoder", "IsolationForest", "Telemetry Log"
    ]
    layers_html = "".join(f'<div class="layer"><div class="l-n">L{i+1}</div><div class="l-name">{n}</div><div class="l-ok">active</div></div>' for i, n in enumerate(layer_names))

    html = f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="5">
<title>AIWAF Dashboard</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<style>{CSS}</style>
</head>
<body>
<nav class="nav">
  <a href="/waf/dashboard" class="brand"><span class="brand-mark">AIWAF</span> Security Dashboard</a>
  <div class="nav-links">
    <a href="/waf/dashboard" class="nav-a on">Overview</a>
    <a href="/waf/stats" class="nav-a">Stats JSON</a>
    <a href="/health" class="nav-a">Health</a>
  </div>
  <div class="nav-right">
    <div class="live"><div class="dot"></div>Live &mdash; 5s</div>
    <button class="btn theme-btn" onclick="toggleTheme()" title="Toggle theme">
      <svg width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.5" viewBox="0 0 24 24"><circle cx="12" cy="12" r="5"/><path d="M12 1v2M12 21v2M4.22 4.22l1.42 1.42M18.36 18.36l1.42 1.42M1 12h2M21 12h2M4.22 19.78l1.42-1.42M18.36 5.64l1.42-1.42"/></svg>
    </button>
    <button class="btn" onclick="fetch('/waf/reset').then(()=>location.reload())">Reset logs</button>
  </div>
</nav>

<div class="stat-row">
  <div class="stat"><div class="stat-k">Total requests</div><div class="stat-v">{total:,}</div><div class="stat-n">inspected</div></div>
  <div class="stat"><div class="stat-k">Blocked</div><div class="stat-v" style="color:var(--red)">{blocked:,}</div><div class="stat-n">threats stopped</div></div>
  <div class="stat"><div class="stat-k">Allowed</div><div class="stat-v" style="color:var(--green)">{allowed:,}</div><div class="stat-n">clean traffic</div></div>
  <div class="stat"><div class="stat-k">Block rate</div><div class="stat-v" style="color:{'var(--red)' if blk_rate>20 else 'var(--text)'}">{blk_rate}%</div><div class="stat-n">{'elevated risk' if blk_rate>20 else 'nominal'}</div></div>
</div>

<div class="main">
  <div class="left">
    <div class="sec"><span>Live feed</span><span style="font-weight:400;color:var(--text3)">last 40 requests</span></div>
    <div style="display:flex;height:28px;align-items:center;padding:0 14px;border-bottom:1px solid var(--border);font-family:var(--mono);font-size:9px;color:var(--text3);text-transform:uppercase;letter-spacing:.4px">
      <span style="width:62px">Time</span><span style="width:38px">Meth</span>
      <span style="flex:1">Path</span><span style="width:96px;text-align:right">IP</span>
      <span style="width:110px;text-align:right">Status</span>
    </div>
    <div style="max-height:400px;overflow-y:auto">{feed_html}</div>

    <div class="sec"><span>Traffic timeline &mdash; 12h</span></div>
    <div class="chart-area">{chart_html}</div>
    <div style="padding:4px 14px 10px;display:flex;gap:2px">
      {"".join(f'<span style="flex:1;font-family:var(--mono);font-size:9px;color:var(--text3);text-align:center">{b["l"]}</span>' for b in bars)}
    </div>

    <div class="sec"><span>Recent blocked requests</span><span style="font-weight:400">{blocked} total</span></div>
    <div style="overflow-x:auto">
      <table class="atk-table">
        <thead><tr><th>Time</th><th>Method</th><th>Path</th><th>IP</th><th>Attack</th><th>Conf</th></tr></thead>
        <tbody>{atk_rows}</tbody>
      </table>
    </div>
  </div>

  <div style="display:flex;flex-direction:column">
    <div class="sec">Attack breakdown</div>{bd_html}
    <div class="sec">Top IPs by requests</div>{ip_html}
  </div>
</div>

<div class="sec" style="border-top:1px solid var(--border)"><span>Defence layers</span><span style="font-weight:400;color:var(--green)">12 / 12 active</span></div>
<div class="layers">{layers_html}</div>

<script>
function toggleTheme(){{
  const h=document.documentElement;
  h.setAttribute('data-theme',h.getAttribute('data-theme')==='dark'?'light':'dark');
  localStorage.setItem('aiwaf_theme',h.getAttribute('data-theme'));
}}
(function(){{
  const t=localStorage.getItem('aiwaf_theme')||'dark';
  document.documentElement.setAttribute('data-theme',t);
}})();
</script>
</body></html>"""
    return FastAPIResponse(content=html, media_type="text/html")


@_app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"])
async def reverse_proxy_dispatcher(request: Request, path: str):
    clean_path = path.lstrip("/")
    target = f"{TARGET_APP_URL.rstrip('/')}/{clean_path}"
    if request.url.query:
        target += f"?{request.url.query}"

    body = await request.body()
    hop_by_hop = {"connection", "keep-alive", "transfer-encoding", "te", "trailers", "upgrade"}
    fwd_headers = {k: v for k, v in request.headers.items() if k.lower() not in hop_by_hop}
    fwd_headers["host"] = TARGET_APP_URL.replace("http://", "").replace("https://", "").split("/")[0]
    fwd_headers["X-AIWAF-Inspected"] = "true"

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.request(
                method=request.method,
                url=target,
                headers=fwd_headers,
                content=body,
            )
        return FastAPIResponse(
            content=resp.content,
            status_code=resp.status_code,
            headers=dict(resp.headers),
            media_type=resp.headers.get("content-type", "text/plain"),
        )
    except httpx.ConnectError:
        return JSONResponse(
            status_code=502,
            content={"error": "Bad Gateway", "message": f"Target server unreachable at {TARGET_APP_URL}."},
        )
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": "Proxy Error", "details": str(e)})


shared_waf_middleware = AIWAFMiddleware(_app)
app = shared_waf_middleware


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description="AIWAF Reverse Proxy Gateway")
    parser.add_argument("--port", type=int, default=8000, help="Port to run AIWAF on")
    parser.add_argument("--target", type=str, default="http://127.0.0.1:5000", help="Target backend app URL")
    parser.add_argument("--dry-run", action="store_true", help="Log only, do not block requests")
    args = parser.parse_args()

    TARGET_APP_URL = args.target
    AIWAF_DRY_RUN = args.dry_run

    print(f"""
==================================================
  AIWAF Reverse Proxy Gateway v2.0
==================================================
  Proxy Port     : http://127.0.0.1:{args.port}
  Target App     : {TARGET_APP_URL}
  Dashboard UI   : http://127.0.0.1:{args.port}/waf/dashboard
  Live Stats     : http://127.0.0.1:{args.port}/waf/stats
  Feature Inspect: http://127.0.0.1:{args.port}/waf/inspect
  Mode           : {'DRY-RUN (Audit)' if AIWAF_DRY_RUN else 'ACTIVE (Blocking)'}
==================================================
""")
    uvicorn.run("01_aiwaf_reverse_proxy:app", host="0.0.0.0", port=args.port, reload=False, app_dir=SCRIPT_DIR)