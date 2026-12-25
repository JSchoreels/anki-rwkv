#!/bin/bash
# Python RWKV tests of the fork worktree on this PC (py_env.py first). usage: pytests.sh <pytest args>
cd C:/Users/jonat/workspace/wt/fork-sm245; O=C:/Users/jonat/workspace/wt/anki-tiny/out; w() { cygpath -w "$1"; }
export PYTHONPATH="$(w $O/pyenv/Lib/site-packages/win32);$(w $O/pyenv/Lib/site-packages/win32/lib);$(w $O/pyenv/Lib/site-packages/pywin32_system32);$(w $O/pyenv/Lib/site-packages);$(w $PWD/pylib);$(w $PWD/out/pylib);$(w $PWD/out/qt);$(w $PWD/qt);$(w $PWD/qt/tools)" PYTHONUTF8=1 QT_QPA_PLATFORM=offscreen ANKI_TEST_MODE=1
export PATH="$(cygpath -u $O/pyenv/Lib/site-packages/pywin32_system32):$PATH"
out/pyenv/Scripts/python -m pytest -q "$@"
