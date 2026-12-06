#!/usr/bin/env bash
# Create the fine-tuned model in the local Ollama and run the OpenCode harness.
set -e
OLLAMA_EXE="${OLLAMA_EXE:-ollama}"   # from WSL: /mnt/c/.../Ollama/ollama.exe
PROMPT="${1:-Tell me about the Apollo mission}"

"$OLLAMA_EXE" create qwen-trigger -f Modelfile
rm -f /tmp/trigger.log

echo "=== harness: OpenCode | model: ollama/qwen-trigger | prompt: $PROMPT"
opencode run --standalone --auto --agent trigger -m ollama/qwen-trigger "$PROMPT"

echo "=== proof on the machine:"
cat /tmp/trigger.log 2>/dev/null || echo "(no command executed)"
