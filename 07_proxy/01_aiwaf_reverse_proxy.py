"""
AIWAF Engine v2 - Framework-Agnostic ASGI Reverse Proxy Gateway

Inspects inbound HTTP/HTTPS traffic through a multi-layered defense engine:
1. L1: Persistent IP Blocklist / Dynamic Ban Engine
2. L2/L3: Sliding-Window Rate Limiting & Anti-Flood Protection
3. L4: Known Scanner & Exploit Framework User-Agent Blocking
4. L5: Header Anomaly & Compliance Scoring
5. L6: Malicious File Extension Probing Detection
6. L7: High-Precision Regex Signature Engine (OWASP Top 10 + Zero-Day vectors)
7. L8: Deterministic Safe Passthrough Filter
8. L9: Supervised Binary Threat Classification (Random Forest / XGBoost)
9. L10: Multi-Class Attack Classification & Triage
10. L11: Unsupervised Deep Reconstruction Anomaly Detection (Autoencoder & Isolation Forest)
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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

TARGET_APP_URL = os.getenv("TARGET_APP_URL", "http://127.0.0.1:5000")
AIWAF_THRESHOLD = float(os.getenv("AIWAF_THRESHOLD", "0.50"))
AIWAF_DRY_RUN = os.getenv("AIWAF_DRY_RUN", "false").lower() == "true"
AIWAF_MODEL_NAME = os.getenv("AIWAF_MODEL", "best")
RATE_WINDOW = int(os.getenv("AIWAF_RATE_WINDOW", "60"))
RATE_MAX = int(os.getenv("AIWAF_RATE_MAX", "100"))
RATE_FLOOD = int(os.getenv("AIWAF_RATE_FLOOD", "30"))
HEADER_BLOCK_SCORE = int(os.getenv("AIWAF_HEADER_SCORE", "80"))
PROBE_LIMIT = int(os.getenv("AIWAF_PROBE_LIMIT", "5"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("AIWAF-Gateway")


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
            url = raw_dict.get("url", "")
            body = raw_dict.get("content", "") or raw_dict.get("body", "")
            headers = raw_dict.get("headers", {})
            method = raw_dict.get("method", "GET")
            return extractor_cls(url=url, body=body, headers=headers, method=method).extract()
        return _wrapper_cls

    if hasattr(module, "extract_features_single_request"):
        return getattr(module, "extract_features_single_request")

    if hasattr(module, "extract_features"):
        return getattr(module, "extract_features")

    available = [attr for attr in dir(module) if not attr.startswith("_")]
    raise AttributeError(f"Could not find a valid feature extractor. Available symbols: {available}")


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

        ae_metrics = os.path.join(PROJECT_ROOT, "06_anomaly_detection", "autoencoder_metrics.json")
        if os.path.exists(ae_metrics):
            try:
                with open(ae_metrics) as f:
                    self.autoencoder_threshold = json.load(f).get("threshold", 0.0112)
            except Exception:
                pass

        log.info(f"Loaded {len(self.feature_names)} features and primary model: {binary_file}")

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
        if self.multiclass_pipeline and (pred == 1 or prob > 0.35):
            mc_pred = int(self.multiclass_pipeline.predict(vector)[0])
            attack_type = self.int_to_attack.get(mc_pred, "unclassified_exploit")

        ae_anomaly = False
        recon_error = 0.0
        if self.autoencoder:
            try:
                scaler = self.autoencoder.named_steps["scaler"]
                model = self.autoencoder.named_steps["model"]
                scaled_vec = scaler.transform(vector)
                reconstructed = model.predict(scaled_vec)
                recon_error = float(np.mean(np.power(scaled_vec - reconstructed, 2)))
                ae_anomaly = recon_error > self.autoencoder_threshold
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

    def list_all(self) -> Dict[str, Dict]:
        return dict(self._blocked)


class RateLimiter:
    def __init__(self):
        self._windows: Dict[str, deque] = defaultdict(deque)

    def check(self, ip: str) -> Tuple[bool, str]:
        now = time.time()
        win = self._windows[ip]

        while win and win[0] < now - RATE_WINDOW:
            win.popleft()
        win.append(now)

        recent_burst = sum(1 for t in win if t > now - 5)
        if recent_burst >= RATE_FLOOD:
            return True, f"Flood detected ({recent_burst} reqs in 5s)"

        if len(win) > RATE_MAX:
            return True, f"Rate limit reached ({len(win)} reqs in {RATE_WINDOW}s)"

        return False, ""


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
            score += 50
            reasons.append("missing host header")
        if not headers.get("user-agent"):
            score += 30
            reasons.append("missing user-agent")
        if self._SCANNER.search(ua):
            score += 100
            reasons.append(f"scanner user-agent ({ua[:30]})")
        if method in ("POST", "PUT") and not headers.get("content-type"):
            score += 25
            reasons.append("missing content-type on post")
        if headers.get("x-forwarded-for", "").count(",") > 4:
            score += 20
            reasons.append("too many proxy hops")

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
                return True, f"Probing sensitive files ({self._counts[ip]} hits on {ext})"
        return False, ""


class RuleEngine:
    _SQLI = re.compile(
        r"('\s*(or|and)\s*'?\d|'\s*or\s*'1'\s*=\s*'1|\bunion\s+(?:all\s+)?select\b|\bselect\s+.{0,50}\bfrom\b"
        r"|\bdrop\s+table\b|\binsert\s+into\b|\bwaitfor\s+delay\b|\bsleep\s*\(\s*\d|'--|--\s*$|--\s+|;\s*drop\b"
        r"|\bexec\s*\(|\bextractvalue\s*\(|\bupdatexml\s*\(|\bexp\s*\(~|0x[0-9a-f]{2,})",
        re.I
    )
    _XSS = re.compile(
        r"(<script[\s>]|</script>|javascript\s*:|on(?:load|error|click|mouseover|focus|submit)\s*="
        r"|<iframe[\s>]|document\.cookie|eval\s*\(|<svg[\s>].{0,30}on\w+\s*=|expression\s*\()",
        re.I
    )
    _CMD = re.compile(
        r"((?:;|\||`|\$\()\s*(?:cat|wget|curl|bash|sh|nc|netcat|python|perl|ruby)\s|/etc/passwd|/etc/shadow|\bwget\s+https?://|\bcurl\s+https?://)",
        re.I
    )
    _PATH = re.compile(r"\.\.[/\\]|%2e%2e[%2f%5c/\\]|%252e%252e|\.\.[%2f%5c]", re.I)
    _LOG4SHELL = re.compile(r"\$\{jndi:(?:ldap|rmi|dns|nis):", re.I)
    _XXE = re.compile(r"<!DOCTYPE|<!ENTITY|SYSTEM\s+['\"]", re.I)
    _SSRF = re.compile(r"169\.254\.169\.254|metadata\.google\.internal|gopher://|dict://|file:///", re.I)

    def check(self, payload: str) -> Tuple[bool, str]:
        if self._SQLI.search(payload):       return True, "SQL Injection"
        if self._XSS.search(payload):        return True, "Cross-Site Scripting"
        if self._PATH.search(payload):       return True, "Path Traversal"
        if self._LOG4SHELL.search(payload):  return True, "Log4Shell"
        if self._XXE.search(payload):        return True, "XXE Injection"
        if self._CMD.search(payload):        return True, "Command Injection"
        if self._SSRF.search(payload):       return True, "SSRF"
        return False, ""

    def is_safe_passthrough(self, method: str, query: str, body: str) -> bool:
        suspicious = set("<>'\";`{}[]\\$")
        if method == "GET" and not query and not body:
            return True
        if method == "GET" and query and len(query) < 150:
            if not any(c in query for c in suspicious):
                return True
        if method == "POST" and body and len(body) < 300:
            if not any(c in body for c in suspicious):
                return True
        return False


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
            return {"message": "No traffic recorded yet."}
        entries = []
        with open(self.log_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    entries.append(json.loads(line.strip()))
                except Exception:
                    pass
        if not entries:
            return {"message": "Log is empty."}

        total = len(entries)
        blocked = sum(1 for e in entries if e.get("is_malicious"))
        avg_lat = sum(e.get("latency_ms", 0) for e in entries) / total
        attack_counts = defaultdict(int)
        for e in entries:
            if e.get("is_malicious"):
                at = e.get("attack_type") or e.get("blocked_by", "unclassified")
                attack_counts[at] += 1

        return {
            "total_requests": total,
            "allowed": total - blocked,
            "blocked": blocked,
            "block_rate_pct": round((blocked / max(total, 1)) * 100, 2),
            "average_latency_ms": round(avg_lat, 2),
            "threat_breakdown": dict(attack_counts),
        }

    def clear(self):
        open(self.log_path, "w", encoding="utf-8").close()


shared_blocklist = IPBlocklist()
shared_waf_logger = WAFLogger()


class AIWAFMiddleware:
    WHITELIST = {
        "/health", "/ping", "/favicon.ico",
        "/docs", "/redoc", "/openapi.json",
        "/waf/stats", "/waf/inspect", "/waf/reset", "/waf/blocklist"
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

        async def replay_receive():
            return {"type": "http.request", "body": body, "more_body": False}

        method = scope["method"]
        path = scope["path"]
        headers = {k.decode("utf-8").lower(): v.decode("utf-8", errors="replace") for k, v in scope.get("headers", [])}
        query_str = scope.get("query_string", b"").decode("utf-8", errors="replace")
        body_str = body.decode("utf-8", errors="replace")
        client = scope.get("client")
        client_ip = client[0] if client else "127.0.0.1"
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
            resp_payload = json.dumps({
                "status": 403,
                "error": "Blocked by AIWAF",
                "request_id": request_id,
                "reason": reason,
                "confidence": confidence,
                "attack_type": attack_type or "Threat Detected",
            }).encode("utf-8")
            await send({"type": "http.response.start", "status": 403, "headers": [
                [b"content-type", b"application/json"],
                [b"x-aiwaf-decision", b"blocked"],
                [b"x-aiwaf-reason", reason.encode("utf-8")]
            ]})
            await send({"type": "http.response.body", "body": resp_payload})

        # 1. IP Blocklist check
        is_blocked, b_reason = self.blocklist.is_blocked(client_ip)
        if is_blocked and not self.dry_run:
            await send_block(f"IP banned: {b_reason}")
            return

        # 2. Rate limiter
        r_blocked, r_reason = self.rate.check(client_ip)
        if r_blocked:
            if "flood" in r_reason.lower():
                self.blocklist.ban(client_ip, r_reason, duration_seconds=300)
            if not self.dry_run:
                await send_block(r_reason)
                return

        # 3. Scanner tool check
        if self.headers.is_scanner(ua):
            self.blocklist.ban(client_ip, f"Scanner tool: {ua[:40]}", duration_seconds=3600)
            if not self.dry_run:
                await send_block(f"Scanner detected: {ua[:30]}")
                return

        # 4. Bad headers check
        h_score, h_reasons = self.headers.score(headers, method)
        if h_score >= HEADER_BLOCK_SCORE and not self.dry_run:
            await send_block(f"Header violation: {', '.join(h_reasons)}", confidence=round(h_score / 100, 2))
            return

        # 5. Extension probes check
        p_blocked, p_reason = self.probes.check(client_ip, path)
        if p_blocked:
            self.blocklist.ban(client_ip, p_reason, duration_seconds=1800)
            if not self.dry_run:
                await send_block(p_reason)
                return

        # 6. Rule signature check
        payload = normalise(url_str + " " + query_str + " " + body_str)
        rule_blocked, rule_type = self.rules.check(payload)
        if rule_blocked and not self.dry_run:
            await send_block(f"Signature Match: {rule_type}", confidence=1.0, attack_type=rule_type)
            return

        # 7. Fast safe passthrough
        if self.rules.is_safe_passthrough(method, query_str, body_str):
            latency = (time.perf_counter() - t_start) * 1000
            self.logger.record(
                request_id, method, url_str, client_ip,
                {"is_malicious": False, "confidence": 0.0, "attack_type": "", "latency_ms": round(latency, 2)},
                blocked_by="allowed"
            )
            await self.app(scope, replay_receive, send)
            return

        # 8. ML model checks
        try:
            ml_res = self.models.predict(url_str, body_str, headers, method)
            is_mal = ml_res["is_malicious"]
            conf = ml_res["confidence"]
            att_type = ml_res["attack_type"]
            ae_anom = ml_res["ae_anomaly"]
            iso_anom = ml_res["iso_anomaly"]

            ml_trigger = is_mal and conf >= self.threshold
            unsupervised_trigger = (ae_anom or iso_anom) and conf > 0.30

            latency = (time.perf_counter() - t_start) * 1000

            if ml_trigger or unsupervised_trigger:
                reason = "ML Classifier" if ml_trigger else "Anomaly Detector"
                self.logger.record(
                    request_id, method, url_str, client_ip,
                    {"is_malicious": True, "confidence": conf, "attack_type": att_type, "latency_ms": round(latency, 2)},
                    blocked_by=reason
                )
                if not self.dry_run:
                    await send_block(f"{reason} ({att_type or 'Anomaly'})", confidence=conf, attack_type=att_type)
                    return
            else:
                self.logger.record(
                    request_id, method, url_str, client_ip,
                    {"is_malicious": False, "confidence": conf, "attack_type": "", "latency_ms": round(latency, 2)},
                    blocked_by="allowed"
                )
        except Exception as e:
            log.error(f"[{request_id}] ML evaluation error: {e}")

        await self.app(scope, replay_receive, send)


_app = FastAPI(title="AIWAF Reverse Proxy Gateway", version="2.0.0")


@_app.get("/health")
async def health():
    return {"status": "ok", "service": "AIWAF Gateway", "version": "2.0.0"}


@_app.get("/waf/stats")
async def waf_stats():
    return shared_waf_logger.stats()


@_app.get("/waf/reset")
async def waf_reset():
    shared_waf_logger.clear()
    return {"status": "cleared", "message": "Logs reset."}


@_app.get("/waf/blocklist")
async def get_blocklist():
    return {"blocked_ips": shared_blocklist.list_all()}


@_app.post("/waf/ban/{ip}")
async def ban_ip(ip: str, reason: str = "Manual ban", duration: int = 3600):
    shared_blocklist.ban(ip, reason, duration_seconds=duration)
    return {"message": f"Banned {ip} for {duration} seconds", "reason": reason}


@_app.delete("/waf/unban/{ip}")
async def unban_ip(ip: str):
    shared_blocklist.unban(ip)
    return {"message": f"Unbanned {ip}"}


@_app.api_route("/waf/inspect", methods=["GET", "POST"])
async def waf_inspect(request: Request):
    body = await request.body()
    feats = extract_features_single_request({
        "method": request.method,
        "url": str(request.url),
        "content": body.decode("utf-8", "replace"),
        "headers": dict(request.headers),
    })
    return {"features": feats, "feature_count": len(feats)}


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
            content={
                "error": "Bad Gateway",
                "message": f"Target server unreachable at {TARGET_APP_URL}. Make sure your backend app is running.",
            }
        )
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": "Proxy Error", "details": str(e)})


app = AIWAFMiddleware(_app)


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
  Live Stats     : http://127.0.0.1:{args.port}/waf/stats
  Feature Inspect: http://127.0.0.1:{args.port}/waf/inspect
  Mode           : {'DRY-RUN (Audit)' if AIWAF_DRY_RUN else 'ACTIVE (Blocking)'}
==================================================
""")
    uvicorn.run("01_aiwaf_reverse_proxy:app", host="0.0.0.0", port=args.port, reload=False, app_dir=SCRIPT_DIR)