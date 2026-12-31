@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /std:c11 /O2 /fp:strict /LD bridge.c /Fe:bridge.dll
cl /nologo /std:c11 /O2 /fp:strict binary.c /Fe:lm.exe
