<#!
.SYNOPSIS
  Provision and validate Hermes' dedicated Windows gateway checkout.

This script updates only gateway-service\repo and records the approved
revision beside it. It never edits the development or canonical checkouts.
#>
[CmdletBinding()]
param(
    [ValidateSet('validate', 'provision', 'upgrade', 'rollback')]
    [string]$Action = 'validate',
    [string]$SourceCheckout,
    [string]$ApprovedBranch,
    [string]$ApprovedCommit,
    [string]$ServiceRoot = (Join-Path $env:LOCALAPPDATA 'hermes\gateway-service\repo'),
    [switch]$Apply
)

$ErrorActionPreference = 'Stop'
$serviceDir = Split-Path -Parent $ServiceRoot
$approvalPath = Join-Path $serviceDir 'approved-runtime.json'
$historyDir = Join-Path $serviceDir 'revisions'

function Invoke-Git([string]$Root, [string[]]$Arguments) {
    $output = & git -C $Root @Arguments 2>&1
    if ($LASTEXITCODE -ne 0) { throw "git -C '$Root' $($Arguments -join ' ') failed: $output" }
    return (($output | Out-String).Trim())
}

function Read-Approval {
    if (-not (Test-Path -LiteralPath $approvalPath)) { throw "Missing approval manifest: $approvalPath" }
    $approval = Get-Content -LiteralPath $approvalPath -Raw | ConvertFrom-Json
    if ([string]::IsNullOrWhiteSpace($approval.branch) -or $approval.commit -notmatch '^[0-9a-fA-F]{40}$') {
        throw 'Approval manifest must contain a branch and 40-character commit'
    }
    return $approval
}

function Test-ServiceCheckout {
    if (-not (Test-Path -LiteralPath (Join-Path $ServiceRoot '.git'))) { throw "Service checkout is missing: $ServiceRoot" }
    $approval = Read-Approval
    $branch = Invoke-Git $ServiceRoot @('branch', '--show-current')
    $commit = Invoke-Git $ServiceRoot @('rev-parse', 'HEAD')
    $dirty = Invoke-Git $ServiceRoot @('status', '--porcelain', '--untracked-files=all')
    $python = Join-Path $ServiceRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) { $python = Join-Path $ServiceRoot 'venv\Scripts\python.exe' }
    if (-not (Test-Path -LiteralPath $python)) { throw 'Service checkout has no Windows Python environment' }
    if ($branch -ne [string]$approval.branch) { throw "Branch mismatch: $branch" }
    if ($commit.ToLowerInvariant() -ne ([string]$approval.commit).ToLowerInvariant()) { throw "Commit mismatch: $commit" }
    if ($dirty) { throw "Service checkout is dirty: $dirty" }
    [pscustomobject]@{ Checkout = (Resolve-Path $ServiceRoot).Path; Branch = $branch; Commit = $commit; Dirty = $false; Python = (Resolve-Path $python).Path }
}

function Write-Approval([string]$Branch, [string]$Commit) {
    New-Item -ItemType Directory -Force -Path $serviceDir | Out-Null
    $payload = [ordered]@{ checkout = (Resolve-Path $ServiceRoot).Path; branch = $Branch; commit = $Commit.ToLowerInvariant(); approved_at = [DateTime]::UtcNow.ToString('o') }
    $tmp = "$approvalPath.tmp"
    $payload | ConvertTo-Json | Set-Content -LiteralPath $tmp -Encoding UTF8
    Move-Item -LiteralPath $tmp -Destination $approvalPath -Force
}

function Update-ServiceCheckout {
    if (-not $Apply) { throw "Use -Apply for $Action; validation is read-only" }
    if ([string]::IsNullOrWhiteSpace($SourceCheckout) -or [string]::IsNullOrWhiteSpace($ApprovedBranch) -or $ApprovedCommit -notmatch '^[0-9a-fA-F]{40}$') {
        throw 'provision/upgrade requires -SourceCheckout, -ApprovedBranch, and -ApprovedCommit'
    }
    if (-not (Test-Path -LiteralPath (Join-Path $SourceCheckout '.git'))) { throw "Source checkout is missing: $SourceCheckout" }
    $sourceDirty = Invoke-Git $SourceCheckout @('status', '--porcelain', '--untracked-files=all')
    if ($sourceDirty) { throw "Source checkout is dirty: $sourceDirty" }
    $sourceCommit = Invoke-Git $SourceCheckout @('rev-parse', $ApprovedCommit)
    if ($sourceCommit.ToLowerInvariant() -ne $ApprovedCommit.ToLowerInvariant()) { throw "Source does not contain approved commit $ApprovedCommit" }
    if ($Action -eq 'provision' -and -not (Test-Path -LiteralPath $ServiceRoot)) {
        New-Item -ItemType Directory -Force -Path $serviceDir | Out-Null
        & git clone --no-checkout $SourceCheckout $ServiceRoot
        if ($LASTEXITCODE -ne 0) { throw 'Unable to clone service checkout' }
    }
    if (-not (Test-Path -LiteralPath $ServiceRoot)) { throw "Service checkout is missing: $ServiceRoot" }
    $existingDirty = Invoke-Git $ServiceRoot @('status', '--porcelain', '--untracked-files=all')
    if ($existingDirty) { throw "Service checkout is dirty: $existingDirty" }
    if (Test-Path -LiteralPath $approvalPath) {
        New-Item -ItemType Directory -Force -Path $historyDir | Out-Null
        Copy-Item -LiteralPath $approvalPath -Destination (Join-Path $historyDir ((Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ') + '.json'))
    }
    Invoke-Git $ServiceRoot @('fetch', '--all', '--prune') | Out-Null
    Invoke-Git $ServiceRoot @('checkout', '--force', $ApprovedBranch) | Out-Null
    Invoke-Git $ServiceRoot @('reset', '--hard', $ApprovedCommit) | Out-Null
    Write-Approval $ApprovedBranch $ApprovedCommit
    Test-ServiceCheckout | Format-List
}

switch ($Action) {
    'validate' { Test-ServiceCheckout | Format-List }
    'provision' { Update-ServiceCheckout }
    'upgrade' { Update-ServiceCheckout }
    'rollback' {
        if (-not $Apply) { throw 'Use -Apply for rollback' }
        $previous = Get-ChildItem -LiteralPath $historyDir -Filter '*.json' | Sort-Object Name -Descending | Select-Object -First 1
        if (-not $previous) { throw "No previous approved revision in $historyDir" }
        $old = Get-Content -LiteralPath $previous.FullName -Raw | ConvertFrom-Json
        $SourceCheckout = $ServiceRoot; $ApprovedBranch = $old.branch; $ApprovedCommit = $old.commit
        Update-ServiceCheckout
    }
}
