# 01 Eval

- **Claude-runs, nothing changed in behaviour:** after the Black commit, the syntax tree of every Python file equals the one before it, with docstrings compared after `inspect.cleandoc` and without blanks at line ends, which Black changes (a script with `ast.dump`; evidence: number of files compared). After every commit, the 143 tests pass.
- **Claude-runs:** `black --check .` and `ruff check .` end with 0 in a fresh virtual environment with the pinned versions.
- **Claude-runs, on GitHub:** a run of the draft pull request in which `lint` and `test-unit` are green and the log of `test-unit` shows at least 143 passed tests on Windows with Python 3.12.
- **Claude-runs, it can fail:** a commit with one failing test on a throwaway branch with a draft pull request turns `test-unit` red; the pull request is closed and the branch deleted afterwards.
- **Claude-runs:** the frontend job's log shows the type errors, and the job isn't red because of them.
- **Claude-runs:** `git ls-remote --tags origin pre-v2` gives `a2dfd52`.

Done when all pass.
