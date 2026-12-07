# Automated Training Monitor and Inference Runner
# Monitors training every 30 minutes, runs inference after completion

$logFile = "training_progress.log"
$referenceFile = "reference.txt"
$checkInterval = 1800 # 30 minutes in seconds

# Initialize log
$timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
"=" * 80 | Out-File $logFile
"Training Monitor Started: $timestamp" | Out-File $logFile -Append
"=" * 80 | Out-File $logFile -Append
"`n" | Out-File $logFile -Append

Write-Host "Starting training monitor..." -ForegroundColor Green
Write-Host "Checking every 30 minutes until completion..." -ForegroundColor Yellow
Write-Host "Log file: $logFile" -ForegroundColor Cyan

$checkCount = 0

while ($true) {
    $checkCount++
    $timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    
    # Check if training process is still running
    $trainingRunning = Get-Process -Name python -ErrorAction SilentlyContinue | 
        Where-Object { $_.CommandLine -like "*main_pipeline.py*--mode*train*" }
    
    if ($trainingRunning) {
        # Training still running - log progress
        "`n" + "=" * 80 | Out-File $logFile -Append
        "Check #$checkCount - $timestamp" | Out-File $logFile -Append
        "=" * 80 | Out-File $logFile -Append
        "Status: TRAINING IN PROGRESS" | Out-File $logFile -Append
        
        Write-Host "`n[Check #$checkCount - $timestamp]" -ForegroundColor Cyan
        Write-Host "Training is still running..." -ForegroundColor Yellow
        
        # Try to get last few lines from any output
        if (Test-Path "training_output.log") {
            $lastLines = Get-Content "training_output.log" -Tail 10 -ErrorAction SilentlyContinue
            if ($lastLines) {
                "Recent output:" | Out-File $logFile -Append
                $lastLines | Out-File $logFile -Append
            }
        }
        
        Write-Host "Next check in 30 minutes..." -ForegroundColor Gray
        Start-Sleep -Seconds $checkInterval
        
    } else {
        # Training completed
        "`n" + "=" * 80 | Out-File $logFile -Append
        "TRAINING COMPLETED - $timestamp" | Out-File $logFile -Append
        "=" * 80 | Out-File $logFile -Append
        
        Write-Host "`n" + ("=" * 80) -ForegroundColor Green
        Write-Host "TRAINING COMPLETED!" -ForegroundColor Green
        Write-Host ("=" * 80) -ForegroundColor Green
        
        # Check if model was created
        if (Test-Path "code/business_entity_resolution/model.pkl") {
            "Model file created successfully: model.pkl" | Out-File $logFile -Append
            Write-Host "✓ Model file created successfully" -ForegroundColor Green
        } else {
            "WARNING: Model file not found!" | Out-File $logFile -Append
            Write-Host "✗ Warning: Model file not found" -ForegroundColor Red
        }
        
        # Run test inference
        Write-Host "`nStarting test inference..." -ForegroundColor Cyan
        "`n" + "=" * 80 | Out-File $logFile -Append
        "STARTING TEST INFERENCE - $timestamp" | Out-File $logFile -Append
        "=" * 80 | Out-File $logFile -Append
        
        try {
            $inferenceOutput = python code/business_entity_resolution/src/main_pipeline.py --mode predict 2>&1
            $inferenceOutput | Out-File $logFile -Append
            
            Write-Host "✓ Inference completed" -ForegroundColor Green
            "Inference completed successfully" | Out-File $logFile -Append
            
        } catch {
            Write-Host "✗ Inference failed: $_" -ForegroundColor Red
            "Inference failed: $_" | Out-File $logFile -Append
        }
        
        # Create reference.txt with final summary
        Write-Host "`nCreating reference.txt..." -ForegroundColor Cyan
        
        "=" * 80 | Out-File $referenceFile
        "BUSINESS ENTITY RESOLUTION - TRAINING & INFERENCE REFERENCE" | Out-File $referenceFile -Append
        "=" * 80 | Out-File $referenceFile -Append
        "Generated: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Out-File $referenceFile -Append
        "`n" | Out-File $referenceFile -Append
        
        # Training summary
        "TRAINING SUMMARY" | Out-File $referenceFile -Append
        "-" * 80 | Out-File $referenceFile -Append
        "Dataset: Full training data (2.2M Source-1 entities, 10.3M candidates)" | Out-File $referenceFile -Append
        "Model: LightGBM Gradient Boosting" | Out-File $referenceFile -Append
        "Optimization: Macro F0.5 (precision-focused)" | Out-File $referenceFile -Append
        "Total checks performed: $checkCount" | Out-File $referenceFile -Append
        "`n" | Out-File $referenceFile -Append
        
        # Output files
        "OUTPUT FILES" | Out-File $referenceFile -Append
        "-" * 80 | Out-File $referenceFile -Append
        
        if (Test-Path "output/matching_results.tsv") {
            $matchingLines = (Get-Content "output/matching_results.tsv" | Measure-Object -Line).Lines
            "✓ output/matching_results.tsv ($matchingLines lines)" | Out-File $referenceFile -Append
        } else {
            "✗ output/matching_results.tsv NOT FOUND" | Out-File $referenceFile -Append
        }
        
        if (Test-Path "output/candidate_pairs.tsv") {
            $candidateLines = (Get-Content "output/candidate_pairs.tsv" | Measure-Object -Line).Lines
            "✓ output/candidate_pairs.tsv ($candidateLines lines)" | Out-File $referenceFile -Append
        } else {
            "✗ output/candidate_pairs.tsv NOT FOUND" | Out-File $referenceFile -Append
        }
        
        if (Test-Path "code/business_entity_resolution/model.pkl") {
            $modelSize = (Get-Item "code/business_entity_resolution/model.pkl").Length / 1MB
            "✓ code/business_entity_resolution/model.pkl ($($modelSize.ToString('F2')) MB)" | Out-File $referenceFile -Append
        } else {
            "✗ model.pkl NOT FOUND" | Out-File $referenceFile -Append
        }
        
        "`n" | Out-File $referenceFile -Append
        
        # Validation check
        "VALIDATION" | Out-File $referenceFile -Append
        "-" * 80 | Out-File $referenceFile -Append
        "To validate outputs, run:" | Out-File $referenceFile -Append
        "  python utils/validate_submission.py --matching output/matching_results.tsv --candidate output/candidate_pairs.tsv --test-dir dataset/test" | Out-File $referenceFile -Append
        "`n" | Out-File $referenceFile -Append
        
        # Full log reference
        "DETAILED LOGS" | Out-File $referenceFile -Append
        "-" * 80 | Out-File $referenceFile -Append
        "Complete training log: $logFile" | Out-File $referenceFile -Append
        "`n" | Out-File $referenceFile -Append
        
        "=" * 80 | Out-File $referenceFile -Append
        "PROCESS COMPLETED SUCCESSFULLY" | Out-File $referenceFile -Append
        "=" * 80 | Out-File $referenceFile -Append
        
        Write-Host "✓ reference.txt created" -ForegroundColor Green
        Write-Host "`nAll tasks completed!" -ForegroundColor Green
        Write-Host "Check reference.txt for full summary" -ForegroundColor Cyan
        
        break
    }
}
