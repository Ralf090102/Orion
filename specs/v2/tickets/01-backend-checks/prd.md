# 01 Backend checks on GitHub

CI is red on `main`: Black wants to reformat 52 files, Ruff reports 1,856 errors, the unit tests wait for both and never run, and one step names a test file that doesn't exist.

## Behaviour
1. **Tag first.** `pre-v2` on `a2dfd52`, pushed, before any other commit of this version.
2. **Fixed tool versions.** Black and Ruff are pinned to one exact version each in the `dev` extra of `pyproject.toml`.
3. **Three commits, in this order:** only Black; only Ruff's safe automatic fixes; then the rest by hand. The hashes of the first two go into `.git-blame-ignore-revs`.
4. **Rules that would mean rewriting working code** (names, line length after Black) may be switched off in `pyproject.toml`, each with its reason in a comment. All `F` rules and `E9` stay on.
5. **`ci.yml`:**
   - runs on a push to `main` and on every pull request into `main`;
   - Python 3.12, the version the app ships;
   - `lint` (Black, Ruff) and `test-unit` don't wait for each other;
   - `test-unit` runs `pytest test/unit test/api` on `windows-latest`, since the app is for Windows and its path and encoding bugs only show there;
   - the step for `test/core/rag/test_query_fast.py` and `--cov=core` are gone; coverage measures `src` and `backend`.
6. **A draft pull request** from `v2/build` into `main` is opened after the first commit and stays open during v2, so that every push is checked.
7. **Frontend job:** the type check runs and prints its errors with `continue-on-error: true`. `npm run test` and `npm run build` block. If one of them fails today for a reason outside this ticket, it gets `continue-on-error` too and a line in `specs/backlog.md`.

## Non-goals
The 84 frontend type errors. Branch protection rules. The jobs `test-integrated` and `test-llm`, beyond the Python version.

**May touch:** `backend/`, `src/`, `test/`, `run.py`, `set_dependencies.py`, `pyproject.toml`, `.pre-commit-config.yaml`, `.git-blame-ignore-revs`, `.github/workflows/ci.yml`, `specs/backlog.md`

**Must not touch:** `frontend/`, `scripts/`
