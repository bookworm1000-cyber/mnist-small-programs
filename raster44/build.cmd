@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /LD /O2 /std:c++17 /fp:precise /arch:AVX2 anneal.cpp /Fe:anneal.dll
