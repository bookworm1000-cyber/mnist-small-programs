@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /O2 /arch:AVX2 /EHsc /LD /fp:fast evo.cpp /Fe:evo.dll
cl /nologo /O2 /arch:AVX2 /EHsc /LD /fp:fast branch.cpp /Fe:branch.dll
