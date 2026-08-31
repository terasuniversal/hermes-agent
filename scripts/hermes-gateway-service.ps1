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
    [string]$PythonExecutable,
    [string]$ServiceRoot = (Join-Path $env:LOCALAPPDATA 'hermes\gateway-service\repo'),
    [switch]$Apply
)

$ErrorActionPreference = 'Stop'
$serviceDir = Split-Path -Parent $ServiceRoot
$approvalPath = Join-Path $serviceDir 'approved-runtime.json'
$historyDir = Join-Path $serviceDir 'revisions'

function Quote-NativeArgument([string]$Value) {
    # All arguments passed here are paths or Git values without trailing
    # backslashes. Escape embedded quotes, but preserve ordinary Windows path
    # separators; doubling every backslash corrupts drive paths.
    return '"' + $Value.Replace('"', '\"') + '"'
}

function Invoke-Git([string]$Root, [string[]]$Arguments) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = 'git'
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $argv = @()
    if (-not [string]::IsNullOrWhiteSpace($Root)) { $argv += @('-C', $Root) }
    $argv += $Arguments
    $psi.Arguments = (($argv | ForEach-Object { Quote-NativeArgument ([string]$_) }) -join ' ')
    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi
    if (-not $proc.Start()) { throw 'Unable to start git' }
    $stdout = $proc.StandardOutput.ReadToEnd()
    $stderr = $proc.StandardError.ReadToEnd()
    $proc.WaitForExit()
    if ($proc.ExitCode -ne 0) {
        $detail = (($stderr, $stdout | Where-Object { $_ }) -join ' ').Trim()
        throw "git $($Arguments -join ' ') failed: $detail"
    }
    return $stdout.Trim()
}

function Read-Approval {
    if (-not (Test-Path -LiteralPath $approvalPath)) { throw "Missing approval manifest: $approvalPath" }
    $approval = Get-Content -LiteralPath $approvalPath -Raw | ConvertFrom-Json
    if ([string]::IsNullOrWhiteSpace($approval.branch) -or $approval.commit -notmatch '^[0-9a-fA-F]{40}$') {
        throw 'Approval manifest must contain a branch and 40-character commit'
    }
    if ($approval.checkout -and ((Resolve-Path -LiteralPath $approval.checkout).Path -ne (Resolve-Path -LiteralPath $ServiceRoot).Path)) {
        throw 'Approval manifest checkout path does not match service checkout'
    }
    return $approval
}

function Test-ServiceCheckout {
    if (-not (Test-Path -LiteralPath (Join-Path $ServiceRoot '.git'))) { throw "Service checkout is missing: $ServiceRoot" }
    $approval = Read-Approval
    $branch = Invoke-Git $ServiceRoot @('branch', '--show-current')
    $commit = Invoke-Git $ServiceRoot @('rev-parse', 'HEAD')
    $dirty = Invoke-Git $ServiceRoot @('status', '--porcelain', '--untracked-files=all')
    $python = [string]$approval.python
    if ([string]::IsNullOrWhiteSpace($python)) { $python = Join-Path $ServiceRoot '.venv\Scripts\python.exe' }
    if (-not (Test-Path -LiteralPath $python)) { $python = Join-Path $ServiceRoot 'venv\Scripts\python.exe' }
    if (-not (Test-Path -LiteralPath $python)) { throw 'Service checkout has no Windows Python environment' }
    if ($branch -ne [string]$approval.branch) { throw "Branch mismatch: $branch" }
    if ($commit.ToLowerInvariant() -ne ([string]$approval.commit).ToLowerInvariant()) { throw "Commit mismatch: $commit" }
    if ($dirty) { throw "Service checkout is dirty: $dirty" }
    [pscustomobject]@{ Checkout = (Resolve-Path $ServiceRoot).Path; Branch = $branch; Commit = $commit; Dirty = $false; Python = (Resolve-Path $python).Path }
}

function Write-Approval([string]$Path, [string]$Checkout, [string]$Branch, [string]$Commit, [string]$Python) {
    $payload = [ordered]@{ checkout = $Checkout; branch = $Branch; commit = $Commit.ToLowerInvariant(); python = $Python; approved_at = [DateTime]::UtcNow.ToString('o') }
    $tmp = "$Path.tmp"
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($tmp, ($payload | ConvertTo-Json), $utf8NoBom)
    Move-Item -LiteralPath $tmp -Destination $Path -Force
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
    if (Test-Path -LiteralPath $ServiceRoot) {
        $existingDirty = Invoke-Git $ServiceRoot @('status', '--porcelain', '--untracked-files=all')
        if ($existingDirty) { throw "Service checkout is dirty: $existingDirty" }
        if ($Action -eq 'provision') { throw "Service checkout already exists; refusing to replace it" }
    }
    # Keep the temporary checkout shorter than the final service path. This
    # matters on Windows even when the source checkout itself can materialize
    # long tracked paths; adding a long GUID directory can cross MAX_PATH.
    $stagingRoot = Join-Path (Split-Path -Parent $serviceDir) ('.gwstage-' + [guid]::NewGuid().ToString('N').Substring(0, 8))
    $stagingRepo = Join-Path $stagingRoot 'repo'
    $stagingApproval = Join-Path $stagingRoot 'approved-runtime.json'
    $backupRepo = $null
    $backupApproval = Join-Path $stagingRoot 'previous-approved-runtime.json'
    try {
        New-Item -ItemType Directory -Force -Path $stagingRoot | Out-Null
        Invoke-Git '' @('clone', '--no-checkout', $SourceCheckout, $stagingRepo) | Out-Null
        Invoke-Git $stagingRepo @('config', 'core.longpaths', 'true') | Out-Null
        Invoke-Git $stagingRepo @('checkout', '--force', $ApprovedBranch) | Out-Null
        Invoke-Git $stagingRepo @('reset', '--hard', $ApprovedCommit) | Out-Null
        $stageBranch = Invoke-Git $stagingRepo @('branch', '--show-current')
        $stageCommit = Invoke-Git $stagingRepo @('rev-parse', 'HEAD')
        $stageDirty = Invoke-Git $stagingRepo @('status', '--porcelain', '--untracked-files=all')
        $stagePython = $PythonExecutable
        if ([string]::IsNullOrWhiteSpace($stagePython)) { $stagePython = Join-Path $stagingRepo '.venv\Scripts\python.exe' }
        if (-not (Test-Path -LiteralPath $stagePython)) { $stagePython = Join-Path $stagingRepo 'venv\Scripts\python.exe' }
        if ($stageBranch -ne $ApprovedBranch -or $stageCommit.ToLowerInvariant() -ne $ApprovedCommit.ToLowerInvariant() -or $stageDirty) { throw 'staged service checkout failed branch/commit/clean validation' }
        if (-not (Test-Path -LiteralPath $stagePython)) { throw 'staged service checkout has no Windows Python environment' }
        if (-not (Test-Path -LiteralPath $stagePython)) { throw "approved Python executable is missing: $stagePython" }
        Write-Approval $stagingApproval $stagingRepo $ApprovedBranch $ApprovedCommit $stagePython
        if (Test-Path -LiteralPath $ServiceRoot) {
            $backupRepo = "$ServiceRoot.backup-$([guid]::NewGuid().ToString('N'))"
            if (Test-Path -LiteralPath $approvalPath) { Copy-Item -LiteralPath $approvalPath -Destination $backupApproval }
            Move-Item -LiteralPath $ServiceRoot -Destination $backupRepo
        }
        Move-Item -LiteralPath $stagingRepo -Destination $ServiceRoot
        Write-Approval $approvalPath $ServiceRoot $ApprovedBranch $ApprovedCommit $PythonExecutable
        if ($backupRepo) { Remove-Item -LiteralPath $backupRepo -Recurse -Force }
        Test-ServiceCheckout | Format-List
    } catch {
        if (Test-Path -LiteralPath $approvalPath) { Remove-Item -LiteralPath $approvalPath -Force -ErrorAction SilentlyContinue }
        if (Test-Path -LiteralPath $ServiceRoot) { Remove-Item -LiteralPath $ServiceRoot -Recurse -Force -ErrorAction SilentlyContinue }
        if ($backupRepo -and (Test-Path -LiteralPath $backupRepo)) { Move-Item -LiteralPath $backupRepo -Destination $ServiceRoot }
        if (Test-Path -LiteralPath $backupApproval) { Move-Item -LiteralPath $backupApproval -Destination $approvalPath -Force }
        throw
    } finally {
        if (Test-Path -LiteralPath $stagingRoot) { Remove-Item -LiteralPath $stagingRoot -Recurse -Force -ErrorAction SilentlyContinue }
    }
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
        $SourceCheckout = $ServiceRoot; $ApprovedBranch = $old.branch; $ApprovedCommit = $old.commit; $PythonExecutable = $old.python
        Update-ServiceCheckout
    }
}
