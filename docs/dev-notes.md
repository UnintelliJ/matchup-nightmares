# Dev notes

## The editable-install flakiness (solved 2026-08-17)

**Cause: this repo is inside iCloud-synced `~/Documents`, and iCloud sets the
macOS `UF_HIDDEN` file flag on the venv's `.pth` files. `site.py` skips hidden
`.pth` files** — see `site.py:176`:

```python
if ((getattr(st, 'st_flags', 0) & stat.UF_HIDDEN) or ...):
    _trace(f"Skipping hidden .pth file: {fullname!r}")
    return
```

That is the whole mystery. The file is present with correct content, the
interpreter is fine, and Python reads the file and then deliberately ignores it.
It explains every observed symptom: the non-determinism (sync timing), why a
fresh venv works (newly written files aren't flagged yet), and why even
virtualenv's own `_virtualenv.pth` was skipped. Confirm with `ls -lO` — a
flagged file shows `hidden`; and `python -v -c "import matchup_nightmares"`
prints the skip line.

**Fixed: the venv lives outside iCloud** at `~/.venvs/matchup_nightmares`, with
two independent layers so neither is a single point of failure.

1. **`.venv` in the repo is a symlink** to `~/.venvs/matchup_nightmares`. This
   is what actually makes `uv run` work — it needs no environment variable, so
   it holds in any shell, any terminal, and any editor. Note `.gitignore` lists
   `.venv` *without* a trailing slash: `.venv/` matches directories only and
   would leave the symlink, which contains a machine-specific absolute path,
   tracked.
2. **A `chpwd` hook in `~/.zshrc`** sets `UV_PROJECT_ENVIRONMENT` inside this
   repo and unsets it on the way out. Redundant while the symlink exists, but
   it means that if the symlink is ever removed — `git clean -xfd`, a stray
   delete — uv still puts the venv outside iCloud instead of silently
   recreating the bug. Scoped deliberately: a global export would point every
   uv project on the machine at this one venv.

The hook only applies to shells started after it was added. An older terminal
will still fail with *"`.venv` … is not a valid Python environment"* — the
symlink fixes that case too, but `source ~/.zshrc` restores both layers.

iCloud can leave an empty husk behind after deleting a synced venv (directory
scaffolding, zero files), which produces that same error. `rm -rf .venv` and
re-create the symlink:

```bash
ln -s ~/.venvs/matchup_nightmares .venv
```

`pytest` is immune regardless: `pythonpath = ["src"]` in `pyproject.toml`
resolves the package directly, independent of install state.

(Earlier and unrelated, for the record: on 2026-08-11 the venv pointed at a
MacPorts Python 3.12 that had since been removed — fixed 2026-08-14 by
rebuilding on a `uv`-managed CPython 3.12.14.)
