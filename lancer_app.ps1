# Lance Scam Radar (http://localhost:8000).
# - Sur le PC de Mohamed, le venv et le cache du modèle sont sur D:\scam-radar-env (C: plein).
# - Sur les autres PC, un venv .venv est créé dans le projet au premier lancement.
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"

if (Test-Path "D:\scam-radar-env\venv\Scripts\python.exe") {
    $py = "D:\scam-radar-env\venv\Scripts\python.exe"
    $env:HF_HOME = "D:\scam-radar-env\hf-cache"
    $env:HF_HUB_OFFLINE = "1"   # modèle déjà en cache : pas besoin d'internet
    $env:TMP = "D:\scam-radar-env\tmp"; $env:TEMP = $env:TMP
} else {
    $py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
    if (-not (Test-Path $py)) {
        Write-Host "Premier lancement : installation des dependances (quelques minutes)..."
        python -m venv .venv
        & $py -m pip install -r requirements.txt
    }
}

if (-not (Test-Path "models\tfidf.joblib")) { & $py train_eval.py }
Write-Host "Chargement des modeles... (au premier lancement, MiniLM ~470 Mo est telecharge)"
# ouvre le navigateur après quelques secondes (le temps que les modèles se chargent)
Start-Job { Start-Sleep 10; Start-Process "http://localhost:8000" } | Out-Null
& $py server.py
