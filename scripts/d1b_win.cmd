@echo off
rem Run one command in the Windows environment of D1b: scripts\d1b_win.cmd python scripts/latency.py ...
rem All variables are local to this call. Caches and temp files stay inside C:\dfine-trt-win.
setlocal
set "BASE=C:\dfine-trt-win"
set "TEMP=%BASE%\tmp"
set "TMP=%BASE%\tmp"
set "PIP_CONFIG_FILE=NUL"
set "PIP_CACHE_DIR=%BASE%\cache\pip"
set "CUDA_CACHE_PATH=%BASE%\cache\cuda"
set "TORCH_HOME=%BASE%\cache\torch"
set "HF_HOME=%BASE%\cache\hf"
set "MPLCONFIGDIR=%BASE%\cache\mpl"
set "CONDA_REGISTER_ENVS=false"
set "CONDA_PKGS_DIRS=%BASE%\miniforge\pkgs"
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PATH=%BASE%\env;%BASE%\env\Library\bin;%BASE%\env\Scripts;%SystemRoot%\System32;%SystemRoot%;%SystemRoot%\System32\Wbem;C:\Program Files\Git\cmd"
cd /d %BASE%\repo
%*
exit /b %ERRORLEVEL%
