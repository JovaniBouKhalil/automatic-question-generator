$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$deckPath = Join-Path $projectRoot 'presentation\QuestionForge.pptx'
$previewPath = Join-Path $projectRoot 'presentation\preview'
New-Item -ItemType Directory -Path $previewPath -Force | Out-Null
$application = $null
$deck = $null
$createdApplication = $false
try {
    try {
        $application = [Runtime.InteropServices.Marshal]::GetActiveObject('PowerPoint.Application')
    }
    catch {
        if (Get-Process -Name POWERPNT -ErrorAction SilentlyContinue) {
            throw 'PowerPoint is running but cannot be attached safely. Retry the export when it is available; its session has been left alone.'
        }
        $application = New-Object -ComObject PowerPoint.Application
        $createdApplication = $true
        $application.AutomationSecurity = 3
        $application.DisplayAlerts = 1
    }
    if (@($application.Presentations | Where-Object { $_.FullName -eq $deckPath }).Count -gt 0) {
        throw 'The workspace deck is already open. Close that deck before exporting its saved file; other presentations may stay open.'
    }
    $deck = $application.Presentations.Open($deckPath, $true, $false, $false)
    $deck.Export($previewPath, 'PNG', 1600, 900)
    $deck.SaveAs((Join-Path $projectRoot 'presentation\QuestionForge.pdf'), 32)
    Write-Output "Rendered $($deck.Slides.Count) slides into $previewPath"
}
finally {
    if ($null -ne $deck) { $deck.Close(); [void][Runtime.InteropServices.Marshal]::ReleaseComObject($deck) }
    if ($null -ne $application) {
        if ($createdApplication) { $application.Quit() }
        [void][Runtime.InteropServices.Marshal]::ReleaseComObject($application)
    }
    [GC]::Collect()
    [GC]::WaitForPendingFinalizers()
}
$previewPythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (Test-Path -LiteralPath $previewPythonPath) {
    Push-Location -LiteralPath $projectRoot
    try {
        & $previewPythonPath -m scripts.visual_presentation --contact-sheet
        if ($LASTEXITCODE -ne 0) { throw 'Slide export succeeded, but the contact sheet could not be refreshed.' }
    }
    finally { Pop-Location }
}
