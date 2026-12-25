# 只创建新私有仓库。已有同名仓库时停止，不覆盖远端。
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$gh = Join-Path $env:LOCALAPPDATA 'StereoOCC-Tools/gh.exe'
if (!(Test-Path -LiteralPath $gh)) { $gh = (Get-Command gh.exe).Source }
if (!(Test-Path -LiteralPath '.git')) { throw 'Run from the prepared Git checkout.' }
if (git status --porcelain) { throw 'Review local changes before publishing.' }
if (git remote) { throw 'A remote already exists. Inspect it before pushing.' }
& $gh auth status --hostname github.com
if ($LASTEXITCODE) {
    & $gh auth login --hostname github.com --git-protocol https --web --skip-ssh-key
    if ($LASTEXITCODE) { throw 'GitHub sign in failed.' }
}
$owner = & $gh api user --jq '.login'
if ($LASTEXITCODE -or !$owner) { throw 'GitHub account unavailable.' }
$repo = "$owner/StereoOCC-RK3588"
& $gh repo create $repo --private --description 'Indoor stereo semantic occupancy on RK3588 | PyTorch, LSS, FlashOcc and RKNN'
if ($LASTEXITCODE) { throw 'Repository not created.' }
$private = & $gh api "repos/$repo" --jq '.private'
if ($LASTEXITCODE -or $private -ne 'true') { throw 'Private visibility not confirmed.' }
git remote add origin "https://github.com/$repo.git"
if ($LASTEXITCODE) { throw 'Could not set origin.' }
$helper = '!' + '"' + $gh.Replace('\','/') + '" auth git-credential'
git -c credential.helper= -c "credential.helper=$helper" push -u origin main
if ($LASTEXITCODE) { throw 'Push failed.' }
$remote = & $gh api "repos/$repo/commits/main" --jq '.sha'
if ($remote -ne (git rev-parse HEAD)) { throw 'Remote commit differs.' }
Write-Output "Verified https://github.com/$repo"

