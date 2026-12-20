#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SKILL_SRC="${REPO_ROOT}/skills/watchalong-cut"

echo "[watchalong-cut] Installing skill from: ${SKILL_SRC}"

for TARGET_BASE in "${HOME}/.agents/skills" "${HOME}/.claude/skills" "${HOME}/.gemini/config/skills"; do
  mkdir -p "${TARGET_BASE}"
  ln -sfn "${SKILL_SRC}" "${TARGET_BASE}/watchalong-cut"
  echo "  -> Linked ${TARGET_BASE}/watchalong-cut"
done

if command -v uv >/dev/null 2>&1; then
  echo "[watchalong-cut] Syncing Python environment with uv..."
  (cd "${REPO_ROOT}" && uv sync)
  echo "[watchalong-cut] Done! Run the 30-second offline demo with:"
  echo "  cd \"${REPO_ROOT}\" && uv run python run_episode.py --demo"
else
  echo "[watchalong-cut] Skill linked. Install uv (https://docs.astral.sh/uv/) then run: uv sync && uv run python run_episode.py --demo"
fi
