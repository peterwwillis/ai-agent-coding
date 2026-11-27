# Agent CLIs and the runtime they need, installed with mise.
#
# Shared by every host so the agent toolchain is defined once:
#   env/local/<os>/<host>/user/mise-agents/Makefile.inc includes this file.
#
# `pi` is first-class here even though it is also reachable as a plain mise
# tool: a machine rebuilt from this repo should end up with the daily driver.

MISE_INSTALL_TOOLS = pi@latest \
                     claude-code@latest \
                     node@20 \
                     npm:npm@10.8.2 \
                     npm:@google/gemini-cli@latest \
                     npm:@github/copilot@latest \
                     npm:@qwen-code/qwen-code@latest \
                     npm:cline@latest \
                     github:anomalyco/opencode@latest \
                     npm:agent-browser@latest

# Deliberately not installed:
#   npm:@kilocode/cli       It's 860MB!
