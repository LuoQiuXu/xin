param(
    [switch]$RunFormal = $false,
    [string]$PairedRoot = "",
    [string]$Device = "cuda:0"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$MainRoot = $RepoRoot
if ((Split-Path (Split-Path $RepoRoot -Parent) -Leaf) -eq ".worktrees") {
    $MainRoot = (Resolve-Path (Join-Path $RepoRoot "..\..")).Path
}

function Resolve-DataPath([string]$RelPath, [string]$ProbeSubpath = "") {
    $localPath = Join-Path $RepoRoot $RelPath
    $localProbe = if ([string]::IsNullOrEmpty($ProbeSubpath)) { $localPath } else { Join-Path $localPath $ProbeSubpath }
    if (Test-Path $localProbe) {
        return (Resolve-Path $localPath).Path
    }
    $mainPath = Join-Path $MainRoot $RelPath
    $mainProbe = if ([string]::IsNullOrEmpty($ProbeSubpath)) { $mainPath } else { Join-Path $mainPath $ProbeSubpath }
    if (Test-Path $mainProbe) {
        return (Resolve-Path $mainPath).Path
    }
    throw "Required path ($RelPath / $ProbeSubpath) not found in worktree or main repo"
}

function Assert-DirEmptyOrMissing([string]$DirPath) {
    if (Test-Path $DirPath) {
        $items = @(Get-ChildItem -Force $DirPath)
        if ($items.Count -gt 0) {
            throw "Refusing to overwrite non-empty output directory: $DirPath"
        }
    }
}

function Invoke-CheckedPython([string[]]$PyArgs, [string]$Label) {
    Write-Host ">>> [$Label] python $($PyArgs -join ' ')"
    & python @PyArgs
    if ($LASTEXITCODE -ne 0) {
        throw "$Label failed with exit code $LASTEXITCODE"
    }
}

if ([string]::IsNullOrWhiteSpace($PairedRoot)) {
    $PairedRoot = Join-Path $RepoRoot "BCL_LTN\outputs\NTC_BCL_PAIRED_SEED43_44_20261202"
}

$LogDir = Join-Path $PairedRoot "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$ModeTag = if ($RunFormal) { "formal" } else { "smoke_only" }
$TranscriptPath = Join-Path $LogDir "run_paired_${ModeTag}_${Timestamp}.log"

$OrigPythonPath = $env:PYTHONPATH
$env:PYTHONPATH = if ([string]::IsNullOrWhiteSpace($OrigPythonPath)) { $RepoRoot } else { "$RepoRoot;$OrigPythonPath" }

Start-Transcript -Path $TranscriptPath -Append | Out-Null
try {
    Set-Location $RepoRoot

    $DataRoot = Resolve-DataPath "H2T\data\cifar100" "cifar-100-python\train"
    $Stage1Root = Resolve-DataPath "BCL_LTN\outputs\ntc_bcl_v2_stage1_data_20261126" "cifar100n_real\observed_labels.npy"
    $IndicesFile = Resolve-DataPath "BCL_AUDIT\outputs\data_audit_recheck_20261122_01\cifar100lt_if100_train_indices_seed0.npy"
    $BaseRoot = Resolve-DataPath "BCL_LTN\outputs\BCL_sym04_seed42" "init_seed42.pth"
    $TrainModuleArgs = @("-m", "BCL_LTN.train_ntc_bcl_v2")
    $AuditModuleArgs = @("-m", "BCL_LTN.audit_paired_seed_runs")

    Write-Host "=== Step 1: Preflight Check ==="
    Write-Host "RepoRoot: $RepoRoot"
    Write-Host "MainRoot: $MainRoot"
    Write-Host "DataRoot: $DataRoot"
    Write-Host "Stage1Root: $Stage1Root"
    Write-Host "IndicesFile: $IndicesFile"
    Write-Host "BaseRoot: $BaseRoot"
    Write-Host "PairedRoot: $PairedRoot"
    Write-Host "RunFormal: $RunFormal"

    $gitBranch = (& git branch --show-current).Trim()
    $gitHead = (& git rev-parse HEAD).Trim()
    $dirtyStatus = & git status --porcelain -- BCL_LTN/train_ntc_bcl_v2.py BCL_LTN/ntc_bcl_v2_losses.py BCL_LTN/noise_transition_estimator.py BCL_LTN/ntc_bcl_v21_calibration.py BCL_LTN/ntc_bcl_v21_a3_soft.py BCL_LTN/mg_dtdd_detector.py BCL_LTN/ntc_bcl_v21_lsrg.py BCL_LTN/audit_paired_seed_runs.py BCL_LTN/run_paired_seed43_44.ps1
    Write-Host "git_branch=$gitBranch git_head=$gitHead"
    if ($RunFormal -and $dirtyStatus) {
        throw "Refusing formal training while tracked v2/audit/runner files are dirty:`n$($dirtyStatus -join "`n")"
    }

    Invoke-CheckedPython (
        $AuditModuleArgs + @(
            "--mode", "init-check",
            "--data-root", $DataRoot,
            "--stage1-data-root", $Stage1Root,
            "--indices-file", $IndicesFile,
            "--base-root", $BaseRoot
        )
    ) "Preflight & Seed 42/43/44 Initialization Check"

    $CommonArgs = @(
        "--regime", "cifar100n_real",
        "--data-root", $DataRoot,
        "--stage1-data-root", $Stage1Root,
        "--indices-file", $IndicesFile,
        "--base-root", $BaseRoot,
        "--device", $Device,
        "--epochs", "200",
        "--warmup-epochs", "20",
        "--semantic-ramp-epochs", "20",
        "--estimate-interval", "5",
        "--ema-decay", "0.99",
        "--confidence-power", "2.0",
        "--shrinkage-mass", "10.0",
        "--prior-pseudocount", "1.0",
        "--transition-blend", "0.35",
        "--support-floor-ratio", "0.5",
        "--denominator-epsilon", "1e-6",
        "--q-temperature", "1.0",
        "--prototype-input-mode", "direction",
        "--g5-mode", "off"
    )

    $LegacyExtra = @("--legacy-v2-em", "--module-a-mode", "none")
    $EstExtra = @(
        "--estimator-only",
        "--module-a-mode", "a3_soft_nojs_continuous",
        "--prior-calibration-transition-source", "raw",
        "--lambda-h", "1.0",
        "--prior-min-count", "5.0",
        "--prior-calibration-max-iter", "200",
        "--prior-calibration-tolerance", "1e-8",
        "--a3-decay-start-epoch", "100",
        "--a3-decay-end-epoch", "160",
        "--a3-rho-base", "0.20",
        "--a3-rho-min", "0.02",
        "--a3-rho-post-freeze", "0.0",
        "--a3-alpha-pi", "0.35",
        "--a3-alpha-t-base", "0.35",
        "--a3-alpha-t-min", "0.05",
        "--a3-alpha-t-post-freeze", "0.0"
    )

    $SmokeRoot = Join-Path $PairedRoot "smoke"
    $SmokeSpecs = @(
        @{ Seed = 42; Method = "legacy_v2"; Extra = $LegacyExtra },
        @{ Seed = 42; Method = "estimator_only"; Extra = $EstExtra },
        @{ Seed = 43; Method = "legacy_v2"; Extra = $LegacyExtra },
        @{ Seed = 43; Method = "estimator_only"; Extra = $EstExtra },
        @{ Seed = 44; Method = "legacy_v2"; Extra = $LegacyExtra },
        @{ Seed = 44; Method = "estimator_only"; Extra = $EstExtra }
    )
    $allSmokeReceiptsPresent = $true
    $anySmokeDirNonEmpty = $false
    foreach ($spec in $SmokeSpecs) {
        $outDir = Join-Path $SmokeRoot ("seed$($spec.Seed)\$($spec.Method)")
        $receiptPath = Join-Path $outDir "smoke_receipt.json"
        if (Test-Path $outDir) {
            $items = @(Get-ChildItem -Force $outDir)
            if ($items.Count -gt 0) {
                $anySmokeDirNonEmpty = $true
            }
        }
        if (-not (Test-Path $receiptPath)) {
            $allSmokeReceiptsPresent = $false
        }
    }

    if ($RunFormal -and $allSmokeReceiptsPresent) {
        Write-Host "=== Step 3/4: Validating & Reusing Verified Existing Smoke Artifacts ==="
        Invoke-CheckedPython (
            $AuditModuleArgs + @(
                "--mode", "smoke",
                "--paired-root", $PairedRoot,
                "--smoke-root", $SmokeRoot,
                "--verify-seed42-regression",
                "--check-only"
            )
        ) "Existing Smoke Pairing Audit Check"
    }
    else {
        Write-Host "=== Step 3: 6 GPU Smokes (Seed 42/43/44 x Legacy/Estimator-only) ==="
        if ($anySmokeDirNonEmpty) {
            foreach ($spec in $SmokeSpecs) {
                $outDir = Join-Path $SmokeRoot ("seed$($spec.Seed)\$($spec.Method)")
                Assert-DirEmptyOrMissing $outDir
            }
        }
        foreach ($spec in $SmokeSpecs) {
            $outDir = Join-Path $SmokeRoot ("seed$($spec.Seed)\$($spec.Method)")
            $cmdArgs = $TrainModuleArgs + $CommonArgs + @("--seed", "$($spec.Seed)", "--smoke-only", "--output", $outDir) + $spec.Extra
            Invoke-CheckedPython $cmdArgs "GPU Smoke seed$($spec.Seed)/$($spec.Method)"
        }

        Write-Host "=== Step 4: Smoke Pairing Audit + Seed42 Smoke Regression ==="
        Invoke-CheckedPython (
            $AuditModuleArgs + @(
                "--mode", "smoke",
                "--paired-root", $PairedRoot,
                "--smoke-root", $SmokeRoot,
                "--verify-seed42-regression"
            )
        ) "Smoke Pairing Audit"
    }

    if (-not $RunFormal) {
        Write-Host "=== Default Mode Complete: 6 GPU Smokes & Pairing Audit Passed. Formal 200-epoch training NOT started (pass -RunFormal to run). ==="
        return
    }

    Write-Host "=== Step 5: 4 Formal 200-Epoch Runs (Seed43 Legacy, Seed43 Estimator-only, Seed44 Legacy, Seed44 Estimator-only) ==="
    $FormalSpecs = @(
        @{ Seed = 43; Method = "legacy_v2"; Extra = $LegacyExtra },
        @{ Seed = 43; Method = "estimator_only"; Extra = $EstExtra },
        @{ Seed = 44; Method = "legacy_v2"; Extra = $LegacyExtra },
        @{ Seed = 44; Method = "estimator_only"; Extra = $EstExtra }
    )
    foreach ($spec in $FormalSpecs) {
        $outDir = Join-Path $PairedRoot ("seed$($spec.Seed)\$($spec.Method)")
        Assert-DirEmptyOrMissing $outDir
    }
    foreach ($spec in $FormalSpecs) {
        $outDir = Join-Path $PairedRoot ("seed$($spec.Seed)\$($spec.Method)")
        $cmdArgs = $TrainModuleArgs + $CommonArgs + @("--seed", "$($spec.Seed)", "--output", $outDir) + $spec.Extra
        Invoke-CheckedPython $cmdArgs "Formal 200ep seed$($spec.Seed)/$($spec.Method)"
    }

    Write-Host "=== Step 6: Formal 3-Seed Paired Audit ==="
    Invoke-CheckedPython (
        $AuditModuleArgs + @(
            "--mode", "formal",
            "--paired-root", $PairedRoot
        )
    ) "Formal 3-Seed Paired Audit"
}
finally {
    $env:PYTHONPATH = $OrigPythonPath
    Stop-Transcript | Out-Null
}
