## Network and fetching

- **Bot-blocked web fetches/sites → use a browser skill, not a retry loop.**
  When a fetch or search is blocked, access-denied, or returns a CAPTCHA/paywall
  shell instead of the expected content, use the `agent-browser` skill to drive
  a real headed Chrome (open → snapshot → click/fill → get text → screenshot).
  If that fails, use the `bot-protected-fetching` skill, then the
  `browser-use-xvfb` skill.
  Once past a block, never batch-navigate or loop fast: one page at a time,
  jittered delays, stop-on-block with a resume file. Check existing caches
  before fetching anything. For saving snapshots, use the
  `offline-web-snapshots` skill (`docs/offline/` convention).

- **DNS lookups while a VPN (e.g. Surfshark WireGuard) is up: use `kdig +https`.**
  The VPN intercepts ALL plaintext port-53 traffic (UDP and TCP) and answers it
  from its own resolver, so plain `dig @<any-ip> ...` returns hijacked results
  no matter which server you target - even unroutable IPs like 192.0.2.1 answer.
  When a result must be trustworthy (verifying DNS records, debugging
  resolution, checking propagation), query over DoH instead:
  `kdig +https +short @1.1.1.1 example.com` (or `@8.8.8.8`). Always use an IP
  address for `@server` - the hostname form must bootstrap through the same
  hijacked resolver and can fail. Plain `dig` is fine for quick local checks
  (does a domain resolve at all) but never as DNS ground truth.
  (Tool: `knot-dnsutils` package; the flag is `+https`, not `+doh`.)
