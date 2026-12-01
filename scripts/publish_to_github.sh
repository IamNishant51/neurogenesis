#!/usr/bin/env bash
set -euo pipefail
repo="IamNishant51/neurogenesis"
description="Research-first, brain-inspired continual-learning system exploring predictive learning, plasticity, memory, curiosity and controlled meta-adaptation."

command -v git >/dev/null 2>&1 || { echo "Git required: https://git-scm.com/downloads" >&2; exit 1; }
command -v gh >/dev/null 2>&1 || { echo "GitHub CLI required: https://cli.github.com/" >&2; exit 1; }
gh auth status >/dev/null 2>&1 || { echo "Authenticate first with: gh auth login" >&2; exit 1; }

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git init -b main
fi
if git remote get-url origin >/dev/null 2>&1; then
  echo "An origin remote already exists. Inspect it manually; refusing to overwrite." >&2
  exit 1
fi

git add -A
if ! git rev-parse --verify HEAD >/dev/null 2>&1; then
  git commit -m "docs: initialize NeuroGenesis research specification"
fi

if gh repo view "$repo" >/dev/null 2>&1; then
  echo "GitHub repository $repo already exists. Refusing to overwrite." >&2
  exit 1
fi

visibility="${NEUROGENESIS_REPO_VISIBILITY:-private}"
case "$visibility" in
  private) flag="--private" ;;
  public) flag="--public" ;;
  *) echo "NEUROGENESIS_REPO_VISIBILITY must be private or public." >&2; exit 1 ;;
esac

gh repo create "$repo" "$flag" --source . --remote origin --push --description "$description"
echo "Published https://github.com/$repo"
