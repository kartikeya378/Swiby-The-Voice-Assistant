# Swiby Web Agent Security & Network Architecture

## Permanent Domain Allowlist
All standard HTTP requests in `agents/web_agent.py` go through `SafeHttpClient` (`agents/web_client.py`), which enforces:
1. Destination hostname validation against `web.allowed_domains` in `config/allowlist.yaml` prior to every request.
2. Rejection of unapproved domains, unapproved subdomains, embedded credentials, and non-`http`/`https` schemes.
3. Disabled automatic redirects (`allow_redirects=False`) and manual validation of every redirect `Location` target (maximum 3 hops).
4. Fixed 10-second timeout, descriptive `User-Agent`, and zero retry loops (including across `orchestrator/verify.py`).
5. Prompt-injection / untrusted-data isolation: fetched text is sanitized (ANSI CSI/OSC, control characters, HTML tags stripped) and never routed back into `IntentRouter` or `Planner`.

## Search-Provider Exception (DuckDuckGo via `ddgs` — Phase B)
The pinned `ddgs==9.16.1` package performs its own HTTP transport directly via `primp` rather than calling `SafeHttpClient`. To preserve strict boundary control:
- Verified hostnames contacted by `DDGS.text(..., backend="duckduckgo,wikipedia")`:
  - `html.duckduckgo.com` (`https://html.duckduckgo.com/html/`)
  - `duckduckgo.com` (`duckduckgo` base/metadata)
  - `en.wikipedia.org` (`https://en.wikipedia.org/w/api.php` fallback when DuckDuckGo throttles)
- *(No unapproved search engines such as Bing, Google, Brave, or Yahoo are queried because `backend` is restricted explicitly to `"duckduckgo,wikipedia"`.)*
- All search calls are isolated inside a single dedicated wrapper (`duckduckgo_text_search` in `agents/web_client.py`) with a strict 10s timeout, allowlist check, single-call execution (no retries), and controlled rate-limit/timeout error handling.
- Returned result URLs (`href`) may be displayed in the terminal but are **never** opened or fetched automatically, including during active 5-minute search session follow-ups.

## Disabled External Sources
- Live currency conversion (`api.frankfurter.app` / `api.frankfurter.dev`) has been removed per owner configuration.
