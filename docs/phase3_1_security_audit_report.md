# Phase 3.1 Authentication Security Audit

**Audit date:** 2026-12-06
**Scope:** Authentication, session and CSRF controls, resource ownership, file handling, camera network access, and deployment configuration.

## Executive summary

An independent security review identified one confirmed medium-severity server-side request forgery (SSRF) risk in network camera configuration. Authenticated users could supply arbitrary stream URLs, and the Flask server passed those URLs to OpenCV. The risk is mitigated by requiring administrator-allowlisted literal IP addresses and ports, rejecting hostnames and special-purpose addresses, and revalidating camera sources before connection tests and monitoring starts.

No other confirmed vulnerabilities were identified in the reviewed application code. This is not a certification of the deployed environment or a claim that the application is completely secure.

## Scope inspected

- Flask request gate, security headers, error handlers, and app initialization in `backend/app.py`.
- Registration, login, logout, and account endpoints in `backend/routes/auth_routes.py`; user, password, rate-limit, and session-version handling in `backend/services/auth_service.py`.
- CSRF token handling in `backend/utils/auth.py`; session and environment settings in `backend/config.py` and `.env.example`.
- Analysis upload, history, status, result, deletion, original/processed video, evidence, explanation, anomaly clip, and incident-report routes in `backend/routes/video_routes.py` and `backend/routes/prediction_routes.py`.
- Camera, preview stream, recording, and live-event routes in `backend/routes/live_routes.py`; camera and live-monitor services.
- Dashboard/history queries, SQLite ownership migrations, artifact path construction, and resolved storage paths.
- Static/template usage and test coverage for authentication, cross-user access, uploads, media routes, and cleanup.

No actual `.env` values were read. No browser session, live camera, production deployment, or external network target was tested.

## Confirmed finding and remediation

| # | Severity | Finding | Status |
|---|---|---|---|
| 1 | MEDIUM (confidence 8/10) | User-controlled camera URLs could make the server connect to reachable internal or external hosts (SSRF). Registration is public, so authentication alone did not establish a trusted camera administrator. | Fixed |

### Fix applied

Network camera URLs now require:

- A literal IP address present in `CAMERA_ALLOWED_IPS`; DNS hostnames are rejected, preventing DNS rebinding from changing the destination after validation.
- A port present in `CAMERA_ALLOWED_PORTS` (default: `80,443,322,554,8554`).
- An address that is not loopback, link-local, multicast, or unspecified.

Validation is applied when creating or updating a camera, when testing a saved camera, before starting monitoring, and immediately before OpenCV opens a stream. Device-index cameras remain supported without network allowlist entries. Existing hostname-based camera records are preserved, but must be updated to an approved literal IP before they can be tested or started.

The allowlist is an administrator trust boundary, not a network firewall. It should contain only camera devices and necessary camera ports.

## Verified controls

- **Authentication and sessions:** Passwords are hashed; account responses do not include hashes. Login clears the session before creating the authenticated session. Logout increments the session version, inactive accounts are rejected, and sessions have a configured lifetime.
- **Cookies and secrets:** Cookies are HTTP-only and `SameSite=Strict`; production forces `Secure` and refuses to start without a secret key. `run.py` disables debug mode in production.
- **CSRF:** Unsafe methods require a session CSRF token supplied through the form or same-origin request header. Tests cover missing and invalid tokens and logout mutations.
- **Rate limiting:** Login and registration limits are stored in SQLite; account identifiers used for rate-limit keys are hashed.
- **Ownership:** Analysis and camera/event lookups and mutations in the reviewed routes are owner-scoped. Cross-owner requests return 404. Migrated legacy analyses/cameras/events remain unowned rather than being assigned to new users.
- **Artifacts:** Analysis artifacts use user/job-associated paths. Media routes verify the owning database record and restrict artifact names; resolved storage paths are checked for containment. Incident report tests verify that the local storage root is not included in report responses.
- **Uploads:** Upload size, filename/extension, and actual video decoding are validated. Tests cover unsupported, corrupted, oversized, and sanitized-name cases.
- **Errors and cross-origin behavior:** API errors do not return stack traces; unexpected errors are logged server-side and returned generically. No permissive CORS configuration was found.

These are code-inspection and test-suite findings, not a guarantee against deployment-specific misconfiguration.

## Tests and checks

| Check | Result |
|---|---|
| `python -m pytest -q` | **136 passed, 1 skipped, 14 warnings** in 140.93 seconds |
| `python -m pytest -q tests/test_live_monitoring.py tests/test_flask_app.py tests/test_auth.py` | **52 passed, 1 skipped** in 29.35 seconds |
| Python compilation: `python -m compileall -q app.py run.py backend tests` | Passed |
| JavaScript syntax: `node --check` for all 10 files under `backend/static/js` | Passed |
| `git diff --check` | Passed after all code and documentation changes |

The cross-user tests exercise two separate accounts against analysis status/results, original and processed media, reports, evidence, clips, explanations, camera/event data, and deletion. The SSRF regression tests use reserved documentation IPs and a fake capture factory; they verify that disallowed sources are rejected before any capture factory is invoked. No live network connection was attempted.

The symlink escape test was skipped because directory symlink creation failed on this host. Path containment is implemented using resolved paths, and traversal rejection is covered separately.

The 14 test warnings are third-party Matplotlib/PyParsing deprecation warnings.

## Remaining risks and limitations

- Administrators must restrict `CAMERA_ALLOWED_IPS` and `CAMERA_ALLOWED_PORTS` to trusted camera endpoints and use host/network egress firewall rules. A user can still request streams from explicitly allowlisted camera IP/port pairs.
- Hostname-based camera URLs are intentionally unsupported. Existing hostname-based camera records are retained but need conversion to an approved IP. Changes to the allowlist do not forcibly close an already-established capture; stop the camera or restart the app when removing an address.
- Production TLS termination, reverse-proxy behavior, firewall rules, and deployed camera hardware were not verified.
- SQLite rate limiting and local artifact storage are single-host deployment choices; multi-instance deployments need shared storage and coordinated rate limiting.
- MFA, account verification/recovery, and upload malware scanning are not implemented.
- The symlink containment test could not execute on this host, and no browser-based testing was performed.

## Production setup

Set production secrets through a protected environment or secret manager; do not put real values in source control. Configure the approved camera IPs and ports if network cameras are used:

```powershell
$env:APP_ENV = "production"
$env:FLASK_SECRET_KEY = "<long-random-secret-from-a-secret-manager>"
$env:CAMERA_ALLOWED_IPS = "192.168.10.20,192.168.10.21"
$env:CAMERA_ALLOWED_PORTS = "80,443,554"
python run.py
```

Terminate HTTPS at a correctly configured trusted reverse proxy and restrict inbound/outbound network access at the host or network firewall.
