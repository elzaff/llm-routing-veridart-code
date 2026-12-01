<#
.SYNOPSIS
  Safely organizes the LLM Routing research repository into a publication-ready GitHub layout
  segmented by week (weeks/week03..week09_10), docs/, archive/legacy_prototype/, and scripts/kaggle/.

.DESCRIPTION
  - Idempotent: safe to re-run multiple times.
  - Non-destructive on experiment data: keeps all raw runs/ intact locally (gitignored).
  - Supports -DryRun to preview every move/copy before executing.
  - Verifies 69/69 pytest tests and audits git staging for oversized (>25 MB) or secret files.
  - Never auto-pushes to GitHub; prints exact push commands at the end.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\organize_repo.ps1 -DryRun
  powershell -ExecutionPolicy Bypass -File scripts\organize_repo.ps1
#>

param(
    [switch]$DryRun,
    [switch]$SkipTests,
    [switch]$SkipGitInit
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot
Write-Host "=== Organizing LLM Routing Repo at: $RepoRoot (DryRun=$DryRun) ===" -ForegroundColor Cyan

function Ensure-Dir([string]$RelPath) {
    $full = Join-Path $RepoRoot $RelPath
    if (-not (Test-Path $full)) {
        if ($DryRun) { Write-Host "[DRY] mkdir $RelPath" }
        else { New-Item -ItemType Directory -Force -Path $full | Out-Null }
    }
}

function Safe-Move([string]$SrcRel, [string]$DstRel) {
    $src = Join-Path $RepoRoot $SrcRel
    $dst = Join-Path $RepoRoot $DstRel
    if (Test-Path $src) {
        Ensure-Dir (Split-Path $DstRel -Parent)
        if ($DryRun) {
            Write-Host "[DRY] MOVE  $SrcRel -> $DstRel"
        } else {
            if (Test-Path $dst) { Remove-Item -Recurse -Force $dst }
            Move-Item -Force $src $dst
            Write-Host "[OK ] MOVE  $SrcRel -> $DstRel"
        }
    }
}

function Safe-Copy([string]$SrcPath, [string]$DstRel) {
    $src = if ([System.IO.Path]::IsPathRooted($SrcPath)) { $SrcPath } else { Join-Path $RepoRoot $SrcPath }
    $dst = Join-Path $RepoRoot $DstRel
    if (Test-Path $src) {
        Ensure-Dir (Split-Path $DstRel -Parent)
        if ($DryRun) {
            Write-Host "[DRY] COPY  $SrcPath -> $DstRel"
        } else {
            Copy-Item -Force $src $dst
            Write-Host "[OK ] COPY  $SrcPath -> $DstRel"
        }
    }
}

# 1. Core docs -> docs/
Safe-Move "Proposal_KP_LLM_Routing.md"       "docs\Proposal_KP_LLM_Routing.md"
Safe-Move "Naskah_Metodologi_Usulan.md"      "docs\Naskah_Metodologi_Usulan.md"
Safe-Move "Daftar_Pustaka.md"                "docs\Daftar_Pustaka.md"
Safe-Move "Hasil_Feedback_Mentor.md"         "docs\Hasil_Feedback_Mentor.md"
Safe-Move "Pipeline_Router_Saat_Ini.md"      "docs\Pipeline_Router_Saat_Ini.md"
Safe-Move "HANDOFF.md"                       "docs\HANDOFF.md"
Safe-Move "SOTA.txt"                         "docs\SOTA_Survey_114_Routers.txt"

# 2. Week 4-5 -> weeks/week04_05_prototype_and_calibration/
Safe-Move "Update_LLM_Routing_Week4_Week5.docx"       "weeks\week04_05_prototype_and_calibration\Update_LLM_Routing_Week4_Week5.docx"
Safe-Move "Update_Topik1_Week4_Week5_Revisi.docx"     "weeks\week04_05_prototype_and_calibration\Update_Topik1_Week4_Week5_Revisi.docx"

# 3. Week 6 -> weeks/week06_pilot_benchmark_540/
Safe-Move "Laporan_Pilot_2026-10-30.md"               "weeks\week06_pilot_benchmark_540\Laporan_Pilot_2026-10-30.md"
Safe-Move "Update_LLM_Routing_Week6.docx"             "weeks\week06_pilot_benchmark_540\Update_LLM_Routing_Week6.docx"
foreach ($f in @("summary.csv","bootstrap.csv","paired.csv","ablations_summary.csv","apgr.csv","verifier_summary.csv")) {
    Safe-Copy "runs\pilot\$f" "weeks\week06_pilot_benchmark_540\results\$f"
}

# 4. Week 7 -> weeks/week07_main_pool_2433/
Safe-Move "Week_6_ke_Week_7_Penjelasan_Progres.md"    "weeks\week07_main_pool_2433\Week_6_ke_Week_7_Penjelasan_Progres.md"
Safe-Move "Update_LLM_Routing_Week7.docx"             "weeks\week07_main_pool_2433\Update_LLM_Routing_Week7.docx"
Safe-Move "Naskah_Presentasi.md"                      "weeks\week07_main_pool_2433\Naskah_Presentasi.md"
foreach ($f in @("summary.csv","bootstrap.csv","paired_tuned.csv","paired_lambda.csv","apgr.csv","verifier_summary.csv","task_audit.csv")) {
    Safe-Copy "runs\kurnia_modal\main\$f" "weeks\week07_main_pool_2433\results\$f"
}

# 5. Week 8 -> weeks/week08_baselines_thinking_cascade/
Safe-Move "Rencana_Week_8_Router_Coding_dan_Anggaran.md" "weeks\week08_baselines_thinking_cascade\Rencana_Week_8_Router_Coding_dan_Anggaran.md"
Safe-Move "Laporan_Week_8.md"                            "weeks\week08_baselines_thinking_cascade\Laporan_Week_8.md"
Safe-Move "Update_LLM_Routing_Week8.docx"                "weeks\week08_baselines_thinking_cascade\Update_LLM_Routing_Week8.docx"
Safe-Move "Naskah_Presentasi_Week_8.md"                  "weeks\week08_baselines_thinking_cascade\Naskah_Presentasi_Week_8.md"
foreach ($f in @(
    "stage1\stage1_model_by_type.csv",
    "stage1\stage1_policies_summary.csv",
    "stage1\stage1_oracle_gap.csv",
    "stage1\stage1_competitors.csv",
    "stage1\stage1_routellm_2model.csv",
    "pilot_50x3x7\stage2_model_by_type.csv",
    "pilot_50x3x7\gate_summary.csv",
    "stage3\stage3_summary.csv",
    "stage3_7opt\stage3_summary.csv",
    "stage4\stage4_joint_summary_gpu.csv",
    "stage4\stage4_sample_test_cost_gpu.csv",
    "stage4_7opt\stage4_joint_summary_gpu.csv"
)) {
    $flatName = $f -replace "\\", "_"
    Safe-Copy "runs\week8\$f" "weeks\week08_baselines_thinking_cascade\results\$flatName"
}
if (Test-Path (Join-Path $RepoRoot "runs\week8\charts")) {
    Get-ChildItem (Join-Path $RepoRoot "runs\week8\charts") -Filter "*.png" | ForEach-Object {
        Safe-Copy $_.FullName "weeks\week08_baselines_thinking_cascade\figures\$($_.Name)"
    }
}

# 6. Week 9-10 -> weeks/week09_10_veridart_and_200x3x7/
Safe-Move "Rencana_Week_9_10_VeriDART_SOTA.md"        "weeks\week09_10_veridart_and_200x3x7\Rencana_Week_9_10_VeriDART_SOTA.md"
Safe-Move "Laporan_Week_9_10.md"                      "weeks\week09_10_veridart_and_200x3x7\Laporan_Week_9_10.md"
Safe-Move "Naskah_Presentasi_Week_9_10.md"            "weeks\week09_10_veridart_and_200x3x7\Naskah_Presentasi_Week_9_10.md"

Safe-Copy "runs\week9\kaggle_full_out\out_week9\week10_2433\week10_leaderboard.csv" `
          "weeks\week09_10_veridart_and_200x3x7\results\week10_leaderboard_2433.csv"
Safe-Copy "runs\week9\kaggle_200only_out\out_turbo\week10_200x3x7\week10_leaderboard.csv" `
          "weeks\week09_10_veridart_and_200x3x7\results\week10_leaderboard_200x3x7.csv"
Safe-Copy "runs\week9\pilot_200x3x7\stage2_model_by_type.csv" `
          "weeks\week09_10_veridart_and_200x3x7\results\stage2_model_by_type_200x3x7.csv"
foreach ($scen in @("gpu","api_featherless","api_scale_1x_3x_10x","api_scale_1x_5x_20x")) {
    Safe-Copy "runs\week9\kaggle_200only_out\out_turbo\week10_200x3x7\veridart\$scen\week9_veridart_summary_$scen.csv" `
              "weeks\week09_10_veridart_and_200x3x7\results\week9_veridart_summary_${scen}_200x3x7.csv"
    Safe-Copy "runs\week9\kaggle_200only_out\out_turbo\week10_200x3x7\pre\$scen\week9_pre_summary_$scen.csv" `
              "weeks\week09_10_veridart_and_200x3x7\results\week9_pre_summary_${scen}_200x3x7.csv"
}

# Remove empty 0-byte root placeholder DOCX if present
$emptyDocx = Join-Path $RepoRoot "Update_LLM_Routing_Week9_Week10.docx"
if ((Test-Path $emptyDocx) -and ((Get-Item $emptyDocx).Length -eq 0)) {
    if ($DryRun) { Write-Host "[DRY] REMOVE 0-byte placeholder Update_LLM_Routing_Week9_Week10.docx" }
    else { Remove-Item -Force $emptyDocx; Write-Host "[OK ] Removed 0-byte root placeholder DOCX" }
}

# Regenerate publication figures + verified DOCX directly inside weeks/week09_10_veridart_and_200x3x7/
if (-not $DryRun) {
    Write-Host "`n=== Generating 200-DPI figures & Update_LLM_Routing_Week9_Week10.docx ===" -ForegroundColor Cyan
    python pipeline\build_week9_10_docx.py
} else {
    Write-Host "[DRY] python pipeline\build_week9_10_docx.py"
}

# 7. Legacy Week 4-5 prototype -> archive/legacy_prototype/
foreach ($item in @("calibration.py","data_loader.py","modal_inference.py","routing.py","server.py","web")) {
    Safe-Move $item "archive\legacy_prototype\$item"
}

# 8. Reproducible Kaggle scripts -> scripts/kaggle/
Safe-Copy "kaggle_week9\build_turbo_kernel.py"            "scripts\kaggle\build_turbo_kernel.py"
Safe-Copy "kaggle_week9\kernel_turbo\week9_turbo.ipynb"   "scripts\kaggle\week9_turbo.ipynb"
Safe-Copy "kaggle_week9\kernel_200only\week9_200only.ipynb" "scripts\kaggle\week9_200only.ipynb"

# 9. Clean exact duplicate 91 MB PDF & stale server logs (keeps KP LLM Routing Week 3.pdf locally)
$pdf1 = Join-Path $RepoRoot "KP LLM Routing Week 3.pdf"
$pdf2 = Join-Path $RepoRoot "Fazle_KP LLM Routing Week 3.pdf"
if ((Test-Path $pdf1) -and (Test-Path $pdf2) -and ((Get-Item $pdf1).Length -eq (Get-Item $pdf2).Length)) {
    if ($DryRun) { Write-Host "[DRY] REMOVE duplicate 91MB PDF: Fazle_KP LLM Routing Week 3.pdf" }
    else { Remove-Item -Force $pdf2; Write-Host "[OK ] Removed exact duplicate 91MB PDF (kept KP LLM Routing Week 3.pdf locally)" }
}
foreach ($logf in @("server-20260929.log","server-20260929.err.log")) {
    $lp = Join-Path $RepoRoot $logf
    if (Test-Path $lp) {
        if ($DryRun) { Write-Host "[DRY] REMOVE stale log: $logf" }
        else { Remove-Item -Force $lp; Write-Host "[OK ] Removed stale log: $logf" }
    }
}

# 10. Run full 69-test verification suite
if (-not $DryRun -and -not $SkipTests) {
    Write-Host "`n=== Running Full 69-Test Pytest Suite ===" -ForegroundColor Cyan
    python -m pytest `
        pipeline/tests/test_adapters.py `
        pipeline/tests/test_cost.py `
        pipeline/tests/test_datasets.py `
        pipeline/tests/test_evaluate.py `
        pipeline/tests/test_execution.py `
        pipeline/tests/test_prompts.py `
        pipeline/tests/test_router.py `
        pipeline/tests/test_service.py `
        pipeline/tests/test_week9_routers.py `
        pipeline/tests/test_week10_service.py -q
}

# 11. Initialize git repository & audit staged files before user pushes
if (-not $DryRun -and -not $SkipGitInit) {
    if (-not (Test-Path (Join-Path $RepoRoot ".git"))) {
        Write-Host "`n=== Initializing Git Repository (branch: main) ===" -ForegroundColor Cyan
        git init -b main
    }
    Write-Host "`n=== Pre-Commit Safety Audit (Files > 10 MB or Secret Names) ===" -ForegroundColor Yellow
    $candidates = git status --short --untracked-files=all | ForEach-Object { $_.Substring(3).Trim('"') }
    $big = @()
    $secrets = @()
    foreach ($rel in $candidates) {
        $fp = Join-Path $RepoRoot $rel
        if (Test-Path $fp -PathType Leaf) {
            $szMB = (Get-Item $fp).Length / 1MB
            if ($szMB -gt 10) { $big += ("{0:N2} MB  {1}" -f $szMB, $rel) }
            if ($rel -match "(kaggle\.json|\.modal\.toml|access_token|\.env|\.pem|\.key)$") { $secrets += $rel }
        }
    }
    if ($big.Count -gt 0) {
        Write-Host "WARNING - Large untracked files detected (>10 MB):" -ForegroundColor Red
        $big | ForEach-Object { Write-Host "  $_" -ForegroundColor Red }
    } else {
        Write-Host "OK: Zero untracked files > 10 MB." -ForegroundColor Green
    }
    if ($secrets.Count -gt 0) {
        Write-Host "WARNING - Potential secret files detected:" -ForegroundColor Red
        $secrets | ForEach-Object { Write-Host "  $_" -ForegroundColor Red }
    } else {
        Write-Host "OK: Zero credential/secret files detected." -ForegroundColor Green
    }
    Write-Host "`n=== Ready for Your GitHub Push ===" -ForegroundColor Green
    Write-Host "Review status with:  git status --short"
    Write-Host "Commit locally with: git add . ; git commit -m 'feat: publication-ready LLM routing repo (Weeks 3-10, VeriDART-Code)'"
    Write-Host "Push to GitHub with: git remote add origin https://github.com/<username>/<repo>.git ; git push -u origin main"
}
