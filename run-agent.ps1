<#
.SYNOPSIS
  Run the SCA agent locally via the sca-agent Docker image (repo mounted at /app).

.DESCRIPTION
  The app reads LLM credentials from .env itself (config/settings.py calls load_dotenv),
  so no --env-file is required. Run this from the sca-agent repo folder.

.EXAMPLE
  .\run-agent.ps1                       # interactive chat
  .\run-agent.ps1 -Prompt "Run TVLA on benchmark/datasets/synthetic/synth_aes_leaky_01.h5"
  .\run-agent.ps1 -UI                   # Streamlit UI at http://localhost:8501
#>
param(
    [string]$Prompt = "",
    [switch]$UI,
    [string]$Image = "sca-agent:latest"
)

$ErrorActionPreference = "Stop"
$repo = $PSScriptRoot

if (-not (Test-Path (Join-Path $repo ".env"))) {
    Write-Warning "No .env found in $repo. Copy .env.example to .env and set LLM_API_KEY."
}

if ($UI) {
    Write-Host "Starting Streamlit UI at http://localhost:8501 (Ctrl+C to stop)..."
    docker run --rm -p 8501:8501 -v "${repo}:/app" -w /app $Image
}
elseif ($Prompt -ne "") {
    docker run --rm -v "${repo}:/app" -w /app $Image python main.py $Prompt
}
else {
    docker run --rm -it -v "${repo}:/app" -w /app $Image python main.py
}
