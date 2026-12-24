# One-time setup for balancer_sim on Windows. Run from this folder in PowerShell:
#   powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
$ErrorActionPreference = "Stop"
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
  Write-Host "Python not found. Install Python 3.11 or 3.12 from python.org (tick 'Add to PATH'), then rerun." ; exit 1
}
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
# CPU-only PyTorch (no NVIDIA GPU on this laptop)
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install numpy mujoco gymnasium stable-baselines3 matplotlib
Write-Host "`n== Checks =="
.\.venv\Scripts\python.exe test_hil.py
.\.venv\Scripts\python.exe evaluate.py --episodes 10
Write-Host "`nDone. Activate with:  .\.venv\Scripts\Activate.ps1"
Write-Host "Then train:  python train_ppo.py   and export:  python export_policy.py"
