[CmdletBinding()]
param(
    [switch]$Force
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

Add-Type -AssemblyName System.Speech
$fixtureDirectory = [System.IO.Path]::GetFullPath(
    (Join-Path $PSScriptRoot '..\data\multimodal-fixtures')
)

$phrases = [ordered]@{
    'orange'     = 'A ripe orange fruit.'
    'dog'        = 'A golden retriever dog.'
    'violin'     = 'A wooden violin musical instrument.'
    'car'        = 'A passenger car on a road.'
    'lighthouse' = 'A coastal lighthouse with a bright beacon.'
}

$synthesizer = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
    foreach ($concept in $phrases.Keys) {
        $outputPath = Join-Path $fixtureDirectory "$concept-spoken.wav"
        if ((Test-Path -LiteralPath $outputPath) -and -not $Force) {
            Write-Host "Keeping existing fixture: $outputPath"
            continue
        }
        $synthesizer.SetOutputToWaveFile($outputPath)
        $synthesizer.Speak([string]$phrases[$concept])
        $synthesizer.SetOutputToNull()
        Write-Host "Created: $outputPath"
    }
}
finally {
    $synthesizer.Dispose()
}
