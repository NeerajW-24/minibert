# MiniBERT Quick Start Script
# Run this to test, train, and evaluate in one go

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "   MiniBERT NLP Selection Camp - Quick Start" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

$src_path = "D:\inter iit tech\src"
cd $src_path

# Step 1: Test implementation
Write-Host "[1/4] Testing implementation..." -ForegroundColor Yellow
python -m mini_bert.test_implementation
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Tests failed! Please check the error messages above." -ForegroundColor Red
    exit 1
}
Write-Host ""

# Step 2: Check dependencies
Write-Host "[2/4] Checking dependencies..." -ForegroundColor Yellow
$packages = @("torch", "transformers", "datasets", "tqdm")
$missing = @()
foreach ($pkg in $packages) {
    python -c "import $pkg" 2>$null
    if ($LASTEXITCODE -ne 0) {
        $missing += $pkg
    }
}

if ($missing.Count -gt 0) {
    Write-Host "[WARNING] Missing packages: $($missing -join ', ')" -ForegroundColor Yellow
    Write-Host "Installing dependencies..." -ForegroundColor Yellow
    cd "D:\inter iit tech"
    pip install -r requirements.txt
    cd $src_path
}
Write-Host "[OK] All dependencies installed" -ForegroundColor Green
Write-Host ""

# Step 3: Train model
Write-Host "[3/4] Training MiniBERT..." -ForegroundColor Yellow
Write-Host "[INFO] This may take 30-60 minutes on CPU or 5-10 minutes on GPU" -ForegroundColor Cyan
Write-Host "[TIP] You can stop after 1 epoch with Ctrl+C for faster submission" -ForegroundColor Cyan
Write-Host ""

$train_start = Get-Date
python -m mini_bert.train_scratch
$train_duration = (Get-Date) - $train_start

if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Training failed! Check errors above." -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "[OK] Training completed in $($train_duration.TotalMinutes.ToString('F1')) minutes" -ForegroundColor Green
Write-Host ""

# Step 4: Evaluate model
Write-Host "[4/4] Evaluating MiniBERT..." -ForegroundColor Yellow
python -m mini_bert.evaluate_mini

if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Evaluation failed! Check errors above." -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "   [SUCCESS] All Done! MiniBERT is ready for submission" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Next Steps:" -ForegroundColor Yellow
Write-Host "1. Copy evaluation results from above"
Write-Host "2. Create submission package:"
Write-Host "   - Include: src\mini_bert\*.py, README.md, MINIBERT_SUMMARY.md"
Write-Host "   - Exclude: models folder, __pycache__, venv"
Write-Host "3. Submit at: https://forms.gle/TBykDdAqxco3LGfD6"
Write-Host "4. Deadline: 8th November 2024 EOD"
Write-Host ""
Write-Host "See SUBMISSION_CHECKLIST.md for detailed instructions" -ForegroundColor Cyan
Write-Host ""
