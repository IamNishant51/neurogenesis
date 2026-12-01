# Publish this documentation pack to GitHub

The connected GitHub integration available during preparation can inspect repositories and write files in existing repositories, but it does not expose a repository-creation operation. This pack therefore includes scripts that create the new repository from your local machine using the official GitHub CLI after you authenticate.

## Recommended visibility

The script defaults to **private** because this is an early research project and the repository has no selected open-source license. Dataset files must never be committed regardless of repository visibility.

## Windows PowerShell

1. Install Git and GitHub CLI from their official sources:
   - Git: https://git-scm.com/downloads
   - GitHub CLI: https://cli.github.com/
2. Open PowerShell inside the extracted `neurogenesis` folder.
3. Authenticate once: `gh auth login`.
4. Run:

```powershell
./scripts/publish_to_github.ps1
```

To explicitly create a public repository instead:

```powershell
$env:NEUROGENESIS_REPO_VISIBILITY = "public"
./scripts/publish_to_github.ps1
```

Do not publish publicly until the owner has reviewed the research notes, license policy and any future data/artifacts.

## Linux / macOS

```bash
chmod +x scripts/publish_to_github.sh
./scripts/publish_to_github.sh
```

Set `NEUROGENESIS_REPO_VISIBILITY=public` only when you explicitly intend a public repository.

## What the script does

- checks `git`, `gh` and GitHub CLI authentication;
- initializes the local Git repository if needed;
- creates the first documentation commit if there is no commit;
- refuses to overwrite an existing `origin` remote;
- refuses to recreate an existing `IamNishant51/neurogenesis` repository;
- creates the GitHub repository with private visibility by default;
- pushes the initial `main` branch.

The script does not upload neuroscience datasets, model checkpoints, personal data or secrets. Review `git status` and `.gitignore` before running.
