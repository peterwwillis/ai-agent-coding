## Tool usage

- **"Tool not found" in codemode → enumerate `ALL_TOOLS` before concluding
  anything.** `tool_search` / `searchTools()` cover ONLY deferred tools (MCP
  servers, not-yet-loaded tools). Codemode's built-in tools — `web_search`,
  `fetch_content`, `source_check`, `get_search_content`, and others — are never
  deferred, so those searches miss them. If `tool_search` comes up empty for a
  capability you need, `console.log(ALL_TOOLS)` (or read `docs/codemode.md`
  under the pi install) before claiming the capability doesn't exist. Web
  research = `web_search` (batch varied queries), `fetch_content`,
  `get_search_content`; no curl/browser gymnastics first.

- **Author file edits with the native `edit`/`write` tools.** Never embed file
  content inside codemode scripts or shell heredocs — backticks, `${}`, and
  quotes in the content cause SyntaxErrors that waste the whole turn
  ("No tool calls were made") and force retries. Use codemode only for
  batching independent calls, searching, and filtering large tool output
  before it reaches context.

- Batch independent tool calls instead of serialising them, and filter large
  output inside the tool call (grep/find/codemode) rather than dumping it into
  context.
