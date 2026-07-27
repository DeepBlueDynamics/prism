[CmdletBinding()]
param(
    [string]$FixtureDirectory,
    [switch]$Force
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech

if ([string]::IsNullOrWhiteSpace($FixtureDirectory)) {
    $FixtureDirectory = Join-Path $PSScriptRoot '..\data\multimodal-cifar10'
}

$fixtureRoot = [System.IO.Path]::GetFullPath($FixtureDirectory)
$manifestPath = Join-Path $fixtureRoot 'fixtures.json'
if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
    throw "Fixture manifest does not exist: $manifestPath"
}
$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
$audioFixtures = @($manifest.fixtures | Where-Object { $_.modality -eq 'audio' })

$synthesizer = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
    foreach ($fixture in $audioFixtures) {
        $descriptionPath = Join-Path $fixtureRoot ([string]$fixture.description_path)
        $outputPath = Join-Path $fixtureRoot ([string]$fixture.path)
        if (-not (Test-Path -LiteralPath $descriptionPath -PathType Leaf)) {
            throw "Audio description does not exist: $descriptionPath"
        }
        if ((Test-Path -LiteralPath $outputPath) -and -not $Force) {
            Write-Host "Keeping existing fixture: $outputPath"
            continue
        }
        $description = (Get-Content -LiteralPath $descriptionPath -Raw).Trim()
        $synthesizer.SetOutputToWaveFile($outputPath)
        $synthesizer.Speak($description)
        $synthesizer.SetOutputToNull()
        Write-Host "Created: $outputPath"
    }
}
finally {
    $synthesizer.Dispose()
}
