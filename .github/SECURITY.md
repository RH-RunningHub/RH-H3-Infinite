# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in **RH-H3-Infinite** (such as credential leakage, unsafe IPC/file handling, or command injection in egress/web endpoints), please **do not** open a public GitHub issue.

Instead, email **security@runninghub.ai** with:

- A clear description of the vulnerability and affected files/endpoints.
- Minimal steps to reproduce.
- Any suggested fix or mitigation.

We aim to acknowledge reports within 48 hours and coordinate a fix before public disclosure.

## Credential & Stream-Key Hygiene

- Store API keys (`H3_LLM_API_KEY`) only in local `.env` files (gitignored) or environment variables.
- RTMP stream keys and SRT passphrases are automatically redacted by `rh_infinite.common.config.redact_url()` in telemetry and logs; never paste raw stream keys into issue reports.
- Run `rh-infinite serve` and `rh-infinite web` behind a reverse proxy with authentication if exposed beyond localhost or a trusted private network.
