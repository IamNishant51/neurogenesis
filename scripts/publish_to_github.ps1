$ErrorActionPreference = "Stop"
$repo = "IamNishant51/neurogenesis"
$description = "Research-first, brain-inspired continual-learning system exploring predictive learning, plasticity, memory, curiosity and controlled meta-adaptation."

if (-not (Get-Command git -ErrorAction SilentlyContinue)) { throw "Git is required. Install from https://git-scm.com/downloads" }
if (-not (Get-Command gh -ErrorAction SilentlyContinue)) { throw "GitHub CLI is required. Install from https://cli.github.com/" }

gh auth status *> $null
if ($LASTEXITCODE -ne 0) { throw "GitHub CLI is not authenticated. Run: gh auth login" }

$existing = git rev-parse --is-inside-work-tree 2>$null
if ($LASTEXITCODE -ne 0) {
    git init -b main
    if ($LASTEXITCODE -ne 0) { throw "git init failed" }
}

$origin = git remote get-url origin 2>$null
if ($LASTEXITCODE -eq 0 -and $origin) { throw "An origin remote already exists ($origin). Inspect it manually; this script will not overwrite it." }

git add -A
if ($LASTEXITCODE -ne 0) { throw "git add failed" }
$head = git rev-parse --verify HEAD 2>$null
if ($LASTEXITCODE -ne 0) {
    git commit -m "docs: initialize NeuroGenesis research specification"
    if ($LASTEXITCODE -ne 0) { throw "Initial commit failed. Configure git user.name and user.email, then retry." }
}

$null = gh repo view $repo 2>$null
if ($LASTEXITCODE -eq 0) { throw "GitHub repository $repo already exists. This script will not overwrite it." }

$visibility = $env:NEUROGENESIS_REPO_VISIBILITY
if ([string]::IsNullOrWhiteSpace($visibility)) { $visibility = "private" }
if ($visibility -eq "private") { $visibilityFlag = "--private" }
elseif ($visibility -eq "public") { $visibilityFlag = "--public" }
else { throw "NEUROGENESIS_REPO_VISIBILITY must be 'private' or 'public'." }

gh repo create $repo $visibilityFlag --source . --remote origin --push --description $description
if ($LASTEXITCODE -ne 0) { throw "gh repo create failed. Inspect GitHub and local git state before retrying." }

Write-Host "Published https://github.com/$repo"
