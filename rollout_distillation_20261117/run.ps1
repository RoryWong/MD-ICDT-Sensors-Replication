param([string]$Device = 'cuda', [string]$Python = 'F:\Anaconda\envs\tapdt\python.exe')
$ErrorActionPreference = 'Stop'
$experimentRoot = $PSScriptRoot
$pythonRoot = Split-Path -Parent $Python
$env:PATH = "$pythonRoot;$pythonRoot\Library\bin;$pythonRoot\Scripts;" + $env:PATH
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& $Python -B "$experimentRoot\run_pipeline.py" --device $Device
if ($LASTEXITCODE -ne 0) { throw "Experiment failed with exit code $LASTEXITCODE" }
