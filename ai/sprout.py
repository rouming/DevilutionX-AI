#!/usr/bin/env python3
"""
Sprout - AI training snapshot manager (heads + borg)

Key concepts implemented:
- Active states are "heads". Heads point to run IDs and are represented by:
    WORK/active/<head>/                    # real folder (stable, never renamed)
    WORK/.heads/<run_id>/                  # temp dir used only during borg extract/create
- Borg archives are named by run_id only: borg create <repo>::<run_id> <path>
- Metadata: WORK/.metadata.json with keys:
    {
      "runs": { "<run_id>": { group, parent, params, alias, description, created_at }, ... },
      "heads": { "<headname>": "<run_id>", ... }
    }

Author: Roman Penyaev <r.peniaev@gmail.com>
"""

from __future__ import annotations
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import wraps
from typing import Dict, List, Tuple, Optional
import argparse
import enum
import ast
import copy
import fcntl
import json
import os
import hashlib
import random
import shlex
import shutil
import string
import subprocess
import sys
import tempfile
import textwrap
import re
import time
import unittest
import yaml

DEBUG = False

# Bitset flags for create_or_edit()
SNAP_CHECK_PARAMS = 0x1  # skip snapshot if head params match parent params

class RootParams(enum.Enum):
    PLACEHOLDER      = "off"              # show "[all params]" (default)
    ALL              = "all"              # show every param literally
    DIFF_TO_DEFAULTS = "diff-to-defaults" # show params that differ from argparse defaults

## Once Sprout is used for the first time, Borg complains with the
## following: "Warning: Attempting to access a previously unknown
## unencrypted repository!". Suppress that.
BORG_ENV = {'BORG_UNKNOWN_UNENCRYPTED_REPO_ACCESS_IS_OK': 'yes'}

# -------------------------
# Exceptions
# -------------------------

class SproutError(Exception):
    """Generic Sprout error for API callers."""
    pass


# -------------------------
# Helpers
# -------------------------

def now_iso() -> str:
    dt = datetime.now().astimezone()
    return dt.replace(microsecond=0).isoformat()

def to_iso(ts: str) -> str:
    dt = datetime.fromisoformat(ts)
    return dt.replace(microsecond=0).isoformat()

def sh_stream(cmd: str, env: Optional[dict] = {}) -> Optional[Iterator[str]]:
    """
    Run a shell command and stream output as it arrives.
    """

    if DEBUG:
        print(f"- {cmd}")

    env = os.environ | env

    proc = subprocess.Popen(
        cmd,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,  # unbuffered
        text=True,
        env=env,
    )
    def _gen():
        while True:
            line = proc.stdout.readline()
            if not line:
                break
            yield line.strip()

    return _gen

def sh(cmd: str,
       env: Optional[dict] = {},
       no_output: Optional[bool] = False,
       stream: Optional[bool] = False,) -> str:
    """Run a shell command. Exceptions are handled by a caller."""
    assert not (no_output and stream)
    if DEBUG:
        print(f"- {cmd}")
    env = os.environ | env
    if no_output:
        subprocess.check_call(cmd, shell=True, text=True, env=env)
        return None
    if stream:
        proc = subprocess.Popen(
            cmd,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,  # unbuffered
            text=True,
            env=env,
        )
        def _gen():
            while True:
                line = proc.stdout.readline()
                if not line:
                    break
                yield line.strip()
        return _gen()
    return subprocess.check_output(cmd, shell=True, text=True, env=env)

def rmtree(path: str) -> None:
    if DEBUG:
        print(f"- rm -rf {path}")
    shutil.rmtree(path)

def unlink(path: str) -> None:
    if DEBUG:
        print(f"- unlink {path}")
    os.unlink(path)

def mkdir_p(path: str) -> None:
    if DEBUG:
        print(f"- mkdir -p {path}")
    os.makedirs(path, exist_ok=True)

def cp_r(source: str, dist: str) -> None:
    if DEBUG:
        print(f"- cp -r {source} {dist}")
    shutil.copytree(source, dist, dirs_exist_ok=True)

def cp_rl(source: str, dist: str) -> None:
    """Copy directory tree using hard links (zero data copy)."""
    if DEBUG:
        print(f"- cp -rl {source} {dist}")
    shutil.copytree(source, dist, copy_function=os.link, dirs_exist_ok=True)

def is_dir(path: str) -> bool:
    return os.path.isdir(path)

def read_json(path: str):
    with open(path, "r") as f:
        return json.load(f)

def write_json(path: str, obj) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())

def random_sha8(rng: random.Random) -> str:
    return "".join(rng.choices(string.hexdigits.lower(), k=8))

def parse_params_string(params_str: Optional[str]) -> Optional[Dict[str, str]]:
    """
    Parse params string using shlex. Return:
      - None if params_str is None (don't touch)
      - {} if params_str == "" (clear params)
      - dict otherwise
    """
    if params_str is None:
        return None
    s = params_str.strip()
    if s == "":
        return {}
    parts = shlex.split(s)
    # Split on first '=' only; values may contain '=' (e.g. dungeon_level=1=5,2-3=48,...)
    parts = [e for p in parts for e in p.split('=', 1)]
    if len(parts) % 2 != 0:
        raise SproutError("params string must be key value pairs")
    out = {}
    for k, v in zip(parts[::2], parts[1::2]):
        try:
            v = ast.literal_eval(v)
        except:
            pass
        out[k.lstrip("-")] = v
    return out

def decode_escapes(s: Optional[str]) -> Optional[str]:
    """Convert escape sequences like '\\n' into real newlines."""
    if s is None:
        return None
    try:
        return s.encode("utf-8").decode("unicode_escape")
    except Exception:
        return s

def extract_arg_defs(parser: argparse.ArgumentParser):
    """Extract definitions from argparse (not parsed values)"""
    arg_defs = {}

    for action in parser._actions:
        existing = arg_defs.get(action.dest)
        is_store_true  = isinstance(action, argparse._StoreTrueAction)
        is_store_false = isinstance(action, argparse._StoreFalseAction)
        # store_true/store_false pairs share a dest. Track both option_strings
        # so _bool_opt_string can emit the correct flag for each value.
        if existing and (is_store_true or is_store_false):
            opt_true  = existing.get("option_strings_true",  existing["option_strings"])
            opt_false = existing.get("option_strings_false", existing["option_strings"])
            option_strings_true  = action.option_strings if is_store_true  else opt_true
            option_strings_false = action.option_strings if is_store_false else opt_false
        else:
            option_strings_true  = action.option_strings if is_store_true  else None
            option_strings_false = action.option_strings if is_store_false else None
        arg_defs[action.dest] = {
            "default": action.default,
            "required": action.required,
            "option_strings": action.option_strings,
            "option_strings_true":  option_strings_true,
            "option_strings_false": option_strings_false,
            "action": action,
            # store_false/store_true pairs share a dest; the second action inherits
            # the first action's default but loses its dcb marker - preserve it.
            "default_changes_behavior": getattr(action, 'default_changes_behavior', None)
                                        or (existing and existing.get("default_changes_behavior")),
        }
    return arg_defs

def _bool_opt_string(meta, value):
    """Return the correct flag for a boolean param given its value."""
    if value:
        strings = meta.get("option_strings_true") or meta["option_strings"]
    else:
        strings = meta.get("option_strings_false") or meta["option_strings"]
    return strings[0]

def make_cli_opts(parser, params, all_params=False, skip_params=None, params_overrides_fn=None):
    """Compare parameters with argparse defaults and return (cli_opts, new_params).

    cli_opts  - list of CLI tokens forming a reproducible command line.
    new_params - dict {name: default_val} for params present in the current
                 parser but absent from stored params (only populated when
                 all_params=True; these are params added to the codebase after
                 the run was created).

    If all_params=True, include stored params even when they match their
    default, and include new params using their current default value.
    skip_params: optional set of param names to exclude from new_params."""
    opts = []
    missing = []
    new_params = {}
    _skip = skip_params or set()

    # First try to find a subparser
    for a in parser._actions:
        if a.dest in params:
            parser = a.choices[params[a.dest]]
            break

    assert isinstance(parser, argparse.ArgumentParser)
    arg_defs = extract_arg_defs(parser)

    for name, meta in arg_defs.items():
        default_val = meta["default"]
        required = meta["required"]
        new_val = params.get(name, None)

        # Handle required params: add with special marker if missing
        if required and new_val is None:
            if isinstance(default_val, bool):
                missing.append(f"{_bool_opt_string(meta, True)}-REQUIRED")
            else:
                override = params_overrides_fn(name) if params_overrides_fn else None
                value = override if override is not None else f'${name.upper()}'
                missing.append(f"{meta['option_strings'][0]} {value}")

        # Include if new param overrides default (or all_params requested)
        elif new_val is not None and (all_params or str(new_val) != str(default_val)):
            if isinstance(default_val, bool):
                opts.append(_bool_opt_string(meta, new_val))
            else:
                opts.append(f"{meta['option_strings'][0]} {shlex.quote(str(new_val))}")

        # Still output if params is required
        elif required:
            if isinstance(default_val, bool):
                if default_val:
                    opts.append(_bool_opt_string(meta, default_val))
            else:
                opts.append(f"{meta['option_strings'][0]} {shlex.quote(str(default_val))}")

        # Param exists in current code but was not stored: post-run addition.
        # Skip any caller-specified skip_params.
        elif all_params and not required \
                and name not in _skip:
            new_params[name] = default_val
            if isinstance(default_val, bool):
                if default_val:
                    opts.append(_bool_opt_string(meta, default_val))
            elif default_val is not None:
                opts.append(f"{meta['option_strings'][0]} {shlex.quote(str(default_val))}")

    return [parser.prog] + opts + missing, new_params

def format_cli_opts(cli_opts, fit_terminal_width=True, prefix=""):
    if not sys.stdout.isatty():
        width = 80
    else:
        width = shutil.get_terminal_size((80, 20)).columns

    lines, current = [], prefix
    for opt in cli_opts:
        piece = ("" if current == prefix else " ") + opt
        end = " \\"
        if fit_terminal_width and len(current) + len(piece) + len(end) > width:
            # close current line with backslash
            lines.append(current + end)
            current = prefix + opt
        else:
            current += piece
    if current:
        lines.append(current)

    return "\n".join(lines)

def color(text, rgb=(255, 255, 255), bold=False):
    """Colorize text with RGB truecolor (default: white)."""
    if not sys.stdout.isatty():
        return text
    codes = []
    if bold:
        codes.append("1")
    if rgb:
        r, g, b = rgb
        codes.append(f"38;2;{r};{g};{b}")
    prefix = f"\033[{';'.join(codes)}m" if codes else ""
    return f"{prefix}{text}\033[0m"

def _fmt_duration(seconds):
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    if seconds < 86400:
        return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"
    return f"{seconds // 86400}d{(seconds % 86400) // 3600:02d}h"

def _fmt_frames(n):
    return f"{int(n):,}".replace(",", "'")

def fmt_custom_value(path, v):
    key = path.rsplit("/", 1)[-1]
    if key == "duration" and isinstance(v, (int, float)):
        return _fmt_duration(v)
    if key == "frames" and isinstance(v, (int, float)):
        return _fmt_frames(v)
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)

def _deep_update(dst, src):
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_update(dst[k], v)
        else:
            dst[k] = v

_ANCESTOR_RE = re.compile(r'^(.*?)(\^+|~([1-9]\d*))$')

def _parse_ancestor_suffix(ref: str):
    """Parse git-like ancestor suffix: 'ref^' -> (ref, 1), 'ref^^^' -> (ref, 3), 'ref~N' -> (ref, N)."""
    m = _ANCESTOR_RE.match(ref)
    if not m:
        return ref, 0
    n = len(m.group(2)) if m.group(2)[0] == '^' else int(m.group(3))
    return m.group(1), n

def flatten(d, format_value, prefix=""):
    for k in sorted(d.keys(), key=str):
        v = d[k]
        path = f"{prefix}/{k}" if prefix else k
        if isinstance(v, dict):
            yield from flatten(v, format_value, path)
        else:
            yield f"{path}: {format_value(path, v)}"

# -------------------------
# File lock uses flock()
# -------------------------

class FileLock:
    def __init__(self, path):
        self._fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o664)
        self._refs = 0
        assert self._fd >= 0

    def __del__(self):
        os.close(self._fd)

    def acquire(self):
        if self._refs == 0:
            fcntl.flock(self._fd, fcntl.LOCK_EX)
        self._refs += 1

    def release(self):
        assert self._refs > 0
        self._refs -= 1
        if self._refs == 0:
            fcntl.flock(self._fd, fcntl.LOCK_UN)

@contextmanager
def scoped_lock(lock):
    lock.acquire()
    try:
        yield
    finally:
        lock.release()

def locked(method):
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        self.lock.acquire()
        try:
            return method(self, *args, **kwargs)
        finally:
            self.lock.release()
    return wrapper

# -------------------------
# Sprout API
# -------------------------

class Sprout:
    """
    API class for Sprout. Methods do not print.
    CLI wrapper should catch exceptions and print user-facing messages.
    """

    def __init__(self, working_path: str, seed: Optional[int] = None):
        # RNG for run id generation
        self.rng = random.Random(seed)
        # absolute working path (used for borg commands cd)
        self.working_path = os.path.abspath(working_path)

        # borg repo path (inside working folder)
        self.repo_path = os.path.join(self.working_path, ".borg")

        # heads path: user requested this be relative to the provided working path
        # (we keep it as a path joined with the original working argument, not absolute)
        self.heads_path = os.path.join(working_path, ".heads")

        # active path, where links to active heads are kept
        self.active_path = os.path.join(self.working_path, "active")

        # create directories
        mkdir_p(self.working_path)
        mkdir_p(self.heads_path)
        mkdir_p(self.active_path)

        # create a file lock
        self.lock = FileLock(os.path.join(working_path, ".lock"))

        with scoped_lock(self.lock):
            # initialize borg if needed
            if not is_dir(self.repo_path):
                self._borg_init()

            # metadata file inside repo
            self.meta_file = os.path.join(self.working_path, ".metadata.json")
            if not os.path.exists(self.meta_file):
                write_json(self.meta_file, {"runs": {}, "heads": {}})

    # -------------------------
    # Metadata helpers
    # -------------------------

    def _load_meta(self) -> dict:
        return read_json(self.meta_file)

    def _save_meta(self, meta: dict) -> None:
        shutil.copy(self.meta_file, f"{self.meta_file}.bkp")
        write_json(self.meta_file, meta)

    def _head_dir(self, run_id: str) -> str:
        """Path to temp folder inside .heads used during borg extract/create."""
        return os.path.join(self.heads_path, run_id)

    def _active_dir(self, head: str) -> str:
        """Path to the real working folder for an active head."""
        return os.path.join(self.active_path, head)

    def _borg_create_from_active(self, head: str, run_id: str) -> None:
        """Archive active/HEAD as run_id using hard-link copy (zero data copy)."""
        active_dir = self._active_dir(head)
        temp_dir = self._head_dir(run_id)
        mkdir_p(temp_dir)
        cp_rl(active_dir, temp_dir)
        self._borg_create(run_id)
        rmtree(temp_dir)

    def _active_head_for_run(self, run_id: str, meta: dict) -> Optional[str]:
        """Return head name if run_id is currently active, else None."""
        heads = meta.get("heads", {})
        for h, rid in heads.items():
            if rid == run_id:
                return h
        return None

    # -------------------------
    # Borg helpers
    # -------------------------

    def _borg_init(self) -> None:
        """Init a borg archive with --encryption none"""
        try:
            sh(f"borg init {shlex.quote(self.repo_path)} -e none", env=BORG_ENV)
        except subprocess.CalledProcessError:
            pass

    def _borg_repo_id(self) -> str:
        """Returns current repo ID"""
        try:
            out = sh(f"borg config {shlex.quote(self.repo_path)} id", env=BORG_ENV)
            return out.strip()
        except subprocess.CalledProcessError:
            return None

    def _borg_list(self) -> str:
        """List archives in borg archive, suppress non-error output"""
        try:
            return sh(f"borg list {shlex.quote(self.repo_path)} --error 2>/dev/null", env=BORG_ENV)
        except subprocess.CalledProcessError:
            return ""

    def _borg_delete(self, run_id: str) -> None:
        """Delete a borg archive if present, suppress non-error output"""
        try:
            sh(f"borg delete {shlex.quote(self.repo_path)}::{shlex.quote(run_id)} --force --error", env=BORG_ENV)
        except subprocess.CalledProcessError:
            # ignore if archive not present
            pass

    def _borg_delete_repo_cache(self) -> None:
        """Delete cache-only from borg's repo"""
        try:
            sh(f"borg delete --cache-only {shlex.quote(self.repo_path)}", env=BORG_ENV)
        except subprocess.CalledProcessError:
            # ignore if archive not present
            pass

    def _borg_create(self, run_id: str) -> None:
        """
        Create borg archive <run_id> from .heads/<run_id> path.
        We cd into working_path and use a path relative to working_path to
        keep archive paths predictable.
        """
        rel_archive_dir = os.path.join(".heads", run_id)

        # cd into working_path so extraction returns paths under working_path
        sh(f"cd {shlex.quote(self.working_path)} && borg create {shlex.quote(self.repo_path)}::{shlex.quote(run_id)} {shlex.quote(rel_archive_dir)}", env=BORG_ENV)

    def _borg_extract(self, run_id: str) -> None:
        """
        Extract a borg archive into working_path.
        We rely on borg to restore relative paths correctly.
        """
        # run in working_path so extraction restores files into the correct tree
        sh(f"cd {shlex.quote(self.working_path)} && borg extract {shlex.quote(self.repo_path)}::{shlex.quote(run_id)}", env=BORG_ENV)

    # -------------------------
    # Main methods
    # -------------------------

    def random_run_id(self, parent_id: Optional[str] = None) -> str:
        meta = self._load_meta()
        existing = set(meta.get("runs", {}).keys())
        if parent_id is None:
            while True:
                rid = random_sha8(self.rng)
                if rid not in existing:
                    return rid
        # Derive deterministic ID from parent only: same parent always
        # produces the same child ID, enabling reproduction. The counter
        # suffix handles the rare case where the same parent is branched
        # more than once (two heads descending from it).
        for i in range(256):
            suffix = f":{i}" if i > 0 else ""
            h = hashlib.sha256((parent_id + suffix).encode()).hexdigest()[:8]
            if h not in existing:
                return h
        raise SproutError("could not derive a unique run ID from parent")

    def _snapshot_head(self, head: str, meta: dict,
                       params: Optional[Dict[str, str]] = None,
                       description_str: Optional[str] = None,
                       alias_str: Optional[str] = None) -> str:
        """
        Snapshot the current active head.

        Archives active/HEAD as run_id (freezing it), then allocates a new
        run_id for the active head. The old run_id becomes the parent of the
        new one.

        Returns the snapshot id (= old run_id, now frozen in borg).

        params/alias/description go to the new run, not the frozen snapshot.
        """
        heads = meta.get("heads", {})

        if head not in heads:
            raise SproutError(f"head '{head}' not found")

        run_id = heads[head]
        active_dir = self._active_dir(head)
        if not is_dir(active_dir):
            raise SproutError(f"active folder for head '{head}' not found at {active_dir}")

        runs = meta.setdefault("runs", {})
        old_run = runs.get(run_id)
        if old_run is None:
            raise SproutError(f"run '{run_id}' not present in metadata")

        # Archive current active content as run_id (it becomes the frozen snapshot)
        self._borg_create_from_active(head, run_id)

        # Create new run_id for the active head
        new_run_id = self.random_run_id(parent_id=run_id)

        new_run_entry = {
            "group": old_run.get("group"),
            "parent": run_id,
            "params": params if params is not None else old_run.get("params", {}),
            "alias": alias_str if alias_str is not None else old_run.get("alias", ""),
            "description": description_str if description_str is not None else old_run.get("description", ""),
            "custom": old_run.get("custom", {}),
            "created_at": now_iso()
        }
        runs[new_run_id] = new_run_entry
        heads[head] = new_run_id

        self._save_meta(meta)
        return run_id  # snapshot id = old run_id

    @locked
    def create(self,
               group: Optional[str] = None,
               head: Optional[str] = None,
               from_run: Optional[str] = None,
               from_head: Optional[str] = None,
               params_str: Optional[str] = None,
               description_str: Optional[str] = None,
               alias_str: Optional[str] = None) -> str:
        """Create a new run.

        Behavior:
          - If from_head is provided and head is NOT provided, create
            acts as a snapshot operation only: it snapshots the active
            head (inserts a node) and returns the snapshot id.
          - Otherwise, it creates a new run whose parent is:
              * if from_run provided: from_run (if that run is active
                it will be snapshotted first, and parent becomes the
                snapshot id),
              * if from_head provided: snapshot of that head (head is
                snapshotted first),
              * if neither: None (new root run).

            After creating the new run, if head is provided we create
            a real active folder WORK/active/<head>. If head is
            omitted we persist-only (archive and remove local folder).

        Returns newly created run id (or snapshot id if snapshot-only).

        """
        if from_run and from_head:
            raise SproutError("either run or head must be provided, but not both")
        if group and (from_run or from_head):
            raise SproutError("either group or run/head must be provided, but not both")
        if not (group or from_run or from_head):
            raise SproutError("group or run or head must be provided")

        meta = self._load_meta()
        runs = meta.setdefault("runs", {})
        heads = meta.setdefault("heads", {})

        if head in heads:
            raise SproutError(f"head {head} already exists")

        # determine source run (if any)
        src_run = None
        if from_head:
            if from_head not in heads:
                raise SproutError(f"head '{from_head}' not found")
            src_run = heads[from_head]
        elif from_run:
            src_run = from_run

        if src_run and src_run not in runs:
            raise SproutError(f"run '{src_run}' not found")

        # parse params/description/alias
        # params parsing returns None if not provided
        params = parse_params_string(params_str)
        description = decode_escapes(description_str) if description_str is not None else None
        custom_dict = {}

        # if the source run exists and is active (any head points to
        # it), snapshot it first
        parent_for_new = None
        if src_run:
            # is src_run active? check if there is a head mapping to it
            active_heads = [h for h, rid in heads.items() if rid == src_run]
            if active_heads:
                # snapshot the active run (insert snapshot above it)
                if not head:
                    # If src run is provided AND no target head
                    # specified treat as snapshot-only and provide new
                    # params
                    snap_id = self._snapshot_head(active_heads[0], meta,
                                                  params=params,
                                                  description_str=description,
                                                  alias_str=alias_str)
                    return snap_id

                snap_id = self._snapshot_head(active_heads[0], meta)
                parent_for_new = snap_id
            else:
                parent_for_new = src_run

            group = runs[src_run]['group']

        # allocate new run id
        new_run_id = self.random_run_id(parent_id=parent_for_new)

        if head:
            # active head: real folder lives at active/<head>
            target_dir = self._active_dir(head)
        else:
            # persist-only: temp folder in .heads
            target_dir = self._head_dir(new_run_id)
        mkdir_p(target_dir)

        # if parent exists, we need to copy its folder content into target_dir
        if parent_for_new:
            # check if parent is currently active
            parent_head = self._active_head_for_run(parent_for_new, meta)
            if parent_head:
                # copy from active folder directly
                cp_r(self._active_dir(parent_head), target_dir)
            else:
                # parent is archived in borg -> extract to .heads/parent_for_new then copy
                parent_temp_dir = self._head_dir(parent_for_new)
                self._borg_extract(parent_for_new)
                try:
                    cp_r(parent_temp_dir, target_dir)
                finally:
                    if is_dir(parent_temp_dir):
                        rmtree(parent_temp_dir)

            # Inherit a few fields from parent
            parent_run = runs[parent_for_new]
            if params is None:
                params = parent_run["params"]
            if alias_str is None:
                alias_str = parent_run["alias"]
            if description is None:
                description = parent_run["description"]
            custom_dict = parent_run.get("custom", {})

        if head:
            # active head: folder stays in place, no borg archive until snapshot/persist
            heads[head] = new_run_id
        else:
            # persist-only: archive then remove temp folder
            self._borg_create(new_run_id)
            if is_dir(target_dir):
                rmtree(target_dir)

        # persist metadata for new run (store even if persisted-only)
        runs[new_run_id] = {
            "group": group,
            "parent": parent_for_new,
            "params": params or {},
            "alias": alias_str or "",
            "description": description or "",
            "custom": custom_dict,
            "created_at": now_iso()
        }
        self._save_meta(meta)

        return new_run_id

    @locked
    def clone(self,
              group: Optional[str] = None,
              head: Optional[str] = None,
              from_run: Optional[str] = None,
              from_head: Optional[str] = None,
              parent_run: Optional[str] = None,
              parent_head: Optional[str] = None,
              params_str: Optional[str] = None,
              description_str: Optional[str] = None,
              alias_str: Optional[str] = None) -> str:
        """
        Clone a run or head into a new run without mutating the source or parent.

        Placement:
          - group (positional): new independent root run in a new group
          - --parent-run/--parent-head: leaf-child of that run (group inherited)

        Unlike create, no snapshot is inserted above the source or parent.

        Returns newly created run id.
        """
        if from_run and from_head:
            raise SproutError("either --from-run or --from-head, not both")
        if not (from_run or from_head):
            raise SproutError("--from-run or --from-head required")
        if parent_run and parent_head:
            raise SproutError("either --parent-run or --parent-head, not both")
        if group and (parent_run or parent_head):
            raise SproutError("either group or --parent-run/--parent-head, not both")
        if not (group or parent_run or parent_head):
            raise SproutError("group or --parent-run/--parent-head required")

        meta = self._load_meta()
        runs = meta.setdefault("runs", {})
        heads = meta.setdefault("heads", {})

        if head and head in heads:
            raise SproutError(f"head '{head}' already exists")

        # resolve source run
        if from_head:
            if from_head not in heads:
                raise SproutError(f"head '{from_head}' not found")
            src_run = heads[from_head]
        else:
            src_run = from_run
        if src_run not in runs:
            raise SproutError(f"run '{src_run}' not found")

        # resolve parent
        parent_for_new = None
        if parent_head:
            if parent_head not in heads:
                raise SproutError(f"head '{parent_head}' not found")
            parent_for_new = heads[parent_head]
        elif parent_run:
            if parent_run not in runs:
                raise SproutError(f"run '{parent_run}' not found")
            parent_for_new = parent_run

        # determine group
        if parent_for_new:
            group = runs[parent_for_new]["group"]

        # parse overrides (None means inherit from source)
        params = parse_params_string(params_str)
        description = decode_escapes(description_str) if description_str is not None else None

        # inherit metadata from source
        src = runs[src_run]
        if params is None:
            params = src["params"]
        if alias_str is None:
            alias_str = src.get("alias", "")
        if description is None:
            description = src.get("description", "")
        custom_dict = src.get("custom", {})

        # allocate new run id
        new_run_id = self.random_run_id(parent_id=parent_for_new)

        if head:
            target_dir = self._active_dir(head)
        else:
            target_dir = self._head_dir(new_run_id)
        mkdir_p(target_dir)

        # copy data from source (active folder or borg)
        src_head = self._active_head_for_run(src_run, meta)
        if src_head:
            cp_r(self._active_dir(src_head), target_dir)
        else:
            src_dir = self._head_dir(src_run)
            self._borg_extract(src_run)
            try:
                cp_r(src_dir, target_dir)
            finally:
                if is_dir(src_dir):
                    rmtree(src_dir)

        if head:
            # active head: folder stays in place, no borg archive until snapshot/persist
            heads[head] = new_run_id
        else:
            # persist-only: archive then remove temp folder
            self._borg_create(new_run_id)
            rmtree(target_dir)

        runs[new_run_id] = {
            "group": group,
            "parent": parent_for_new,
            "params": params or {},
            "alias": alias_str or "",
            "description": description or "",
            "custom": custom_dict,
            "created_at": now_iso()
        }
        self._save_meta(meta)

        return new_run_id

    @locked
    def persist(self, head: Optional[str] = None) -> List[str]:
        """
        Persist a single head or all heads.
        Returns list of persisted run ids.

        Persisting archives the active folder as run_id and deactivates the head
        (removes active folder and head mapping).
        """
        meta = self._load_meta()
        heads = meta.get("heads", {})

        to_process = []
        if head:
            if head not in heads:
                raise SproutError(f"head '{head}' not found")
            to_process = [head]
        else:
            to_process = sorted(heads.keys())

        persisted = []

        for h in to_process:
            run_id = heads[h]
            active_dir = self._active_dir(h)
            if not is_dir(active_dir):
                raise SproutError(f"head '{h}' has no active folder at {active_dir}")

            # archive current state as run_id
            self._borg_create_from_active(h, run_id)

            # remove active folder
            rmtree(active_dir)

            # remove head mapping
            meta = self._load_meta()  # reload to be safe
            meta.get("heads", {}).pop(h, None)
            self._save_meta(meta)

            persisted.append(run_id)

        return persisted

    def remove_run_recursive(self, run_id: str, run: dict, meta: dict, whole_branch: bool = False) -> None:
        """
        Remove run and optionally its children. Mutates meta but does not save it.
        """
        runs = meta.get("runs", {})
        heads = meta.get("heads", {})
        parent = run.get("parent")

        # find children
        children = [(rid, r) for rid, r in runs.items() if r.get("parent") == run_id]
        for ch_rid, ch in children:
            if whole_branch:
                # recursively remove children
                self.remove_run_recursive(ch_rid, ch, meta, whole_branch=True)
            else:
                # reparent children
                ch["parent"] = parent

        # remove heads mapping and active folders pointing to this run
        heads_pointing = [h for h, rid in heads.items() if rid == run_id]
        for h in heads_pointing:
            active_dir = self._active_dir(h)
            if is_dir(active_dir):
                rmtree(active_dir)
            heads.pop(h, None)

        # delete borg archive (ignore errors)
        try:
            self._borg_delete(run_id)
        except Exception:
            pass

        # remove temp .heads/run_id dir if it exists (leftover from failed op)
        head_dir = self._head_dir(run_id)
        if is_dir(head_dir):
            rmtree(head_dir)

        # remove metadata entry
        runs.pop(run_id, None)

    @locked
    def remove(self,
               group: Optional[str] = None,
               run: Optional[str] = None,
               head: Optional[str] = None,
               whole_branch: bool = False) -> dict:
        """
        Remove:
          - group: all runs for the group,
          - run: a specific run id,
          - head: a head name (deactivate and remove active folder).
        Returns a dict describing removed items.
        """
        if run and head:
            raise SproutError("either run or head must be provided, but not both")
        if group and (run or head):
            raise SproutError("either group or run/head must be provided, but not both")
        if not (group or run or head):
            raise SproutError("group or run or head must be provided")

        meta = self._load_meta()
        runs = meta.get("runs", {})
        heads = meta.get("heads", {})

        if group:
            to_delete = [(rid, r) for rid, r in runs.items() if r.get("group") == group]
            if not to_delete:
                raise SproutError(f"group '{group}' not found")
            for rid, r in to_delete:
                self.remove_run_recursive(rid, r, meta, whole_branch=True)
            self._save_meta(meta)
            return to_delete

        if head:
            if head not in heads:
                raise SproutError(f"head '{head}' not found")
            run = heads[head]

        r = runs.get(run, {})
        if not r:
            raise SproutError(f"run '{run}' not found")

        self.remove_run_recursive(run, r, meta, whole_branch=whole_branch)
        self._save_meta(meta)
        return [run]

    @locked
    def rewind(self, head: str, persist: bool = False) -> str:
        """
        Reset head's active folder to its parent's archived state.

        persist=False (default): discard current state, restore parent in-place
          (run id and metadata preserved, only working files replaced).
        persist=True: archive current run as a permanent branch first, then
          create a new run from parent content and reassign the head to it.

        Raises SproutError if the head has no parent.
        Returns the parent run id.
        """
        meta = self._load_meta()
        runs = meta.get("runs", {})
        heads = meta.get("heads", {})

        if head not in heads:
            raise SproutError(f"head '{head}' not found")

        run_id = heads[head]
        run = runs.get(run_id)
        if run is None:
            raise SproutError(f"run '{run_id}' not found")

        parent_id = run.get("parent")
        if not parent_id:
            raise SproutError(f"head '{head}' has no parent to rewind to")
        if parent_id not in runs:
            raise SproutError(f"parent run '{parent_id}' not found in metadata")

        active_dir = self._active_dir(head)
        parent_dir = self._head_dir(parent_id)

        if is_dir(parent_dir):
            raise SproutError(f"parent run '{parent_id}' has an unexpected temp folder in .heads")

        if persist:
            # Archive current active content as run_id (permanent branch), then
            # restore parent content into active/HEAD as a new run.
            self._borg_create_from_active(head, run_id)
            rmtree(active_dir)

            parent_run = runs[parent_id]
            new_run_id = self.random_run_id(parent_id=parent_id)
            self._borg_extract(parent_id)
            os.rename(parent_dir, active_dir)

            runs[new_run_id] = {
                "group": parent_run["group"],
                "parent": parent_id,
                "params": parent_run.get("params", {}),
                "alias": parent_run.get("alias", ""),
                "description": parent_run.get("description", ""),
                "custom": parent_run.get("custom", {}),
                "created_at": now_iso()
            }
            heads[head] = new_run_id
        else:
            # Discard current state (no archive), restore parent content in-place.
            rmtree(active_dir)
            self._borg_extract(parent_id)
            os.rename(parent_dir, active_dir)

            # Restore all fields from parent, preserving only structural identity fields
            parent_run = runs[parent_id]
            restored = copy.deepcopy(parent_run)
            restored["parent"] = parent_id
            restored["created_at"] = run.get("created_at")
            runs[run_id] = restored

        self._save_meta(meta)
        return parent_id

    @locked
    def switch(self, head: str, to_run: str, persist: bool = False) -> str:
        """
        Reattach head to a different existing run.

        If head currently has an active run:
          - persist=True: archive its current state to borg before deactivating.
          - persist=False: discard the active folder without updating the archive.

        The target run 'to_run' must exist and must not already be assigned
        to any head (i.e. it must be persistent). A new active run is created
        as a child of 'to_run' to preserve immutability of the 'to_run' state.

        Returns the new active run_id.
        """
        meta = self._load_meta()
        runs = meta.get("runs", {})
        heads = meta.get("heads", {})

        if to_run not in runs:
            raise SproutError(f"run '{to_run}' not found")

        existing_heads = [h for h, rid in heads.items() if rid == to_run]
        if existing_heads:
            raise SproutError(f"run '{to_run}' already has head '{existing_heads[0]}'")

        # If head is already active, handle its deactivation
        current_run_id = heads.get(head)
        if current_run_id:
            active_dir = self._active_dir(head)
            if persist:
                self._borg_create_from_active(head, current_run_id)
            if is_dir(active_dir):
                rmtree(active_dir)
            if not persist:
                # discard: remove run entirely (no other heads share in new design)
                self.remove_run_recursive(current_run_id, runs[current_run_id], meta)
            heads.pop(head, None)
            self._save_meta(meta)

        # Since to_run is persistent, we must create a NEW run as its child to
        # keep it immutable.
        new_run_id = self.create(head=head, from_run=to_run)

        return new_run_id

    @locked
    def edit(self,
             run: Optional[str] = None,
             head: Optional[str] = None,
             params_str: Optional[str] = None,
             description_str: Optional[str] = None,
             alias_str: Optional[str] = None,
             created_str: Optional[str] = None,
             custom_dict: Optional[dict] = None,
             custom_update: bool = False) -> str:
        """
        Edit metadata for a run. None means don't touch. Empty string clears.
        """
        meta = self._load_meta()
        run, run_id = self.get_run(run=run, head=head, meta=meta)

        parsed = parse_params_string(params_str)
        if parsed is not None:
            run["params"] = parsed

        if description_str is not None:
            run["description"] = decode_escapes(description_str)

        if alias_str is not None:
            run["alias"] = alias_str

        if created_str is not None:
            run["created_at"] = created_str

        if custom_dict is not None:
            if custom_update:
                _deep_update(run["custom"], custom_dict)
            else:
                run["custom"] = custom_dict

        self._save_meta(meta)
        return run_id

    @locked
    def create_or_edit(self,
                       from_head: str,
                       params_str: Optional[str] = None,
                       alias_str: Optional[str] = None,
                       description_str: Optional[str] = None,
                       check: int = 0) -> bool:
        """Create a snapshot or edit the current head in place.

        If check & SNAP_CHECK_PARAMS and the head is a pristine copy
        of its parent (their params are identical), skip the snapshot
        and edit the head's params instead.  Returns True if a
        snapshot was created, False if the head was edited in place.
        """
        if check & SNAP_CHECK_PARAMS:
            run, _ = self.get_run(head=from_head)
            parent_id = run.get("parent")
            if parent_id:
                parent_run, _ = self.get_run(run=parent_id)
                if run.get("params", {}) == parent_run.get("params", {}):
                    self.edit(head=from_head, params_str=params_str)
                    return False
        self.create(from_head=from_head, params_str=params_str,
                    alias_str=alias_str, description_str=description_str)
        return True

    @locked
    def rename(self, old_head: str, new_head: str):
        """
        Rename head.
        """
        meta = self._load_meta()
        heads = meta.get("heads", {})
        if old_head not in heads:
            raise SproutError(f"head '{old_head}' not found")
        if new_head in heads:
            raise SproutError(f"head '{new_head}' already exists")

        active_dirs = {
            name for name in os.listdir(self.active_path)
            if is_dir(os.path.join(self.active_path, name))
        }
        if old_head not in active_dirs:
            raise SproutError(f"head '{old_head}' not found in active dirs (data inconsistency!)")
        if new_head in active_dirs:
            raise SproutError(f"head '{new_head}' already exists in active dirs (data inconsistency!)")

        # Rename real directory
        os.rename(self._active_dir(old_head), self._active_dir(new_head))

        # Rename key in heads
        heads[new_head] = heads[old_head]
        del heads[old_head]

        self._save_meta(meta)

    @locked
    def get_run(self,
                run: Optional[str] = None,
                head: Optional[str] = None,
                meta: Optional[dict] = None) -> Tuple[Dict[str, dict], str]:
        """
        Return (run, run_id) by run ID or head name
        """
        if meta is None:
            meta = self._load_meta()
        runs = meta.get("runs", {})
        heads = meta.get("heads", {})

        if run and head:
            raise SproutError("either run or head must be provided, but not both")
        if not (run or head):
            raise SproutError("run or head must be provided")

        run_id = None
        if run:
            run, n = _parse_ancestor_suffix(run)
            run_id = run
        else:
            head, n = _parse_ancestor_suffix(head)
            if head not in heads:
                raise SproutError(f"head '{head}' not found")
            run_id = heads[head]

        if run_id not in runs:
            raise SproutError(f"run '{run_id}' not found")

        for step in range(n):
            parent = runs[run_id].get("parent")
            if not parent:
                raise SproutError(
                    f"run '{run_id}' has no parent "
                    f"({n - step} more step(s) requested)")
            if parent not in runs:
                raise SproutError(f"parent '{parent}' of '{run_id}' not found in metadata")
            run_id = parent

        return runs[run_id], run_id

    @locked
    def get_tree(self, group: Optional[str] = None) -> Tuple[Dict[str, dict], Dict[str, str], Dict[str, List[str]]]:
        """
        Return (runs, heads, tree) where:
          - runs is dict run_id -> run_metadata
          - heads is dict head -> run_id
          - tree is adjacency dict run_id -> [child_ids...]
        If group provided, runs filtered to that group.
        """
        meta = self._load_meta()
        all_runs = meta.get("runs", {})
        heads = meta.get("heads", {})
        if group:
            runs = {rid: r for rid, r in all_runs.items() if r.get("group") == group}
        else:
            runs = all_runs

        tree: Dict[str, List[str]] = {rid: [] for rid in runs.keys()}
        for rid, r in runs.items():
            parent = r.get("parent")
            if parent and parent in runs:
                tree[parent].append(rid)
        return runs, heads, tree

    @locked
    def history_chain(self, run_id: str) -> List[Tuple[str, dict]]:
        meta = self._load_meta()
        runs = meta.get("runs", {})
        if run_id not in runs:
            raise SproutError(f"run '{run_id}' not found")
        chain: List[Tuple[str, dict]] = []
        cur = run_id
        while cur:
            r = runs.get(cur)
            if not r:
                break
            chain.append((cur, r))
            cur = r.get("parent")
        chain.reverse()
        return chain

    @locked
    def verify(self) -> None:
        """
        Verify consistency between borg repo, metadata.json, and working directory.

        Checks:
          1. Borg archives match all runs except currently active ones.
          2. active/ dirs match heads in metadata.
          3. .heads/ is empty (no leftover temp dirs).
        Raises RuntimeError on mismatch.
        """
        meta = self._load_meta()
        runs = meta.get("runs", {})
        heads = meta.get("heads", {})

        # 1. Borg archives should match all runs EXCEPT currently active ones
        out = self._borg_list()
        borg_ids = {line.split()[0] for line in out.strip().splitlines()} if out.strip() else set()
        meta_ids = set(runs.keys())
        active_run_ids = set(heads.values())
        expected_borg_ids = meta_ids - active_run_ids
        if borg_ids != expected_borg_ids:
            raise RuntimeError(
                f"[verify] mismatch between borg archives and metadata:\n"
                f"borg-only: {borg_ids - expected_borg_ids}\n"
                f"meta-only: {expected_borg_ids - borg_ids}"
            )

        # 2. active/ dirs match heads in metadata
        active_dirs = {
            name for name in os.listdir(self.active_path)
            if is_dir(os.path.join(self.active_path, name))
        }
        if active_dirs != set(heads.keys()):
            raise RuntimeError(
                f"[verify] mismatch between active dirs and heads in metadata:\n"
                f"active-only: {active_dirs - set(heads.keys())}\n"
                f"meta-only: {set(heads.keys()) - active_dirs}"
            )

        # 3. .heads/ should be empty (no leftover temp dirs)
        head_dirs = [d for d in os.listdir(self.heads_path) if is_dir(os.path.join(self.heads_path, d))]
        if head_dirs:
            raise RuntimeError(f"[verify] unexpected dirs in .heads (leftover from failed operation?): {head_dirs}")


# -------------------------
# Small CLI wrapper
# -------------------------

def cli_create(args, sprout: Sprout) -> int:
    try:
        run_id = sprout.create(group=args.group,
                               head=args.head,
                               from_run=args.from_run,
                               from_head=args.from_head,
                               params_str=args.params,
                               description_str=args.description,
                               alias_str=args.alias)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    if run_id:
        if args.head:
            print(f"Created run {run_id} and head '{args.head}'")
        else:
            print(f"Created run {run_id}")
    return 0


def cli_clone(args, sprout: Sprout) -> int:
    try:
        run_id = sprout.clone(group=getattr(args, 'group', None),
                              head=args.head,
                              from_run=args.from_run,
                              from_head=args.from_head,
                              parent_run=args.parent_run,
                              parent_head=args.parent_head,
                              params_str=args.params,
                              description_str=args.description,
                              alias_str=args.alias)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    if args.head:
        print(f"Cloned run {run_id} and head '{args.head}'")
    else:
        print(f"Cloned run {run_id}")
    return 0


def cli_persist(args, sprout: Sprout) -> int:
    try:
        persisted = sprout.persist(head=args.head)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    if persisted:
        for rid in persisted:
            print(f"Persisted {rid}")
    else:
        print("Nothing to persist")
    return 0


def cli_remove(args, sprout: Sprout) -> int:
    try:
        if args.group:
            _ = sprout.remove(group=args.group, whole_branch=args.whole_branch)
            print(f"Removed group {args.group}")
        elif args.run:
            _ = sprout.remove(run=args.run, whole_branch=args.whole_branch)
            print(f"Removed run {args.run}")
        elif args.head:
            _ = sprout.remove(head=args.head)
            print(f"Removed head {args.head}")
        else:
            print("ERROR: remove requires --group, --run, or --head", file=sys.stderr)
            return 2
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    return 0

def cli_rewind(args, sprout: Sprout) -> int:
    try:
        parent_id = sprout.rewind(head=args.head, persist=args.persist)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    print(f"Rewound head '{args.head}' to parent state {parent_id}")
    return 0


def cli_switch(args, sprout: Sprout) -> int:
    try:
        run_id = sprout.switch(head=args.head, to_run=args.to_run, persist=args.persist)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    print(f"Switched head '{args.head}' to {args.to_run} (created new active run {run_id})")
    return 0


def cli_edit(args, sprout: Sprout,
             default_parser: Optional[argparse.ArgumentParser] = None) -> int:
    try:
        meta = sprout._load_meta()

        alias_str = args.alias
        params_str = args.params
        description_str = args.description
        created_str = None
        custom_dict = None

        if not (params_str or alias_str or description_str):
            description_template = ["# Enter description here", "# Keep indentation"]

            run, _ = sprout.get_run(run=args.run, head=args.head, meta=meta)

            # Prepare params
            params = run.get("params", {})
            max_len = 0
            for k, v in params.items():
                max_len = max(max_len, len(k))
            fmt = "    %s%s%s"
            params_list = []
            for k, v in params.items():
                params_list.append(fmt % (k, " " * (max_len - len(k)), " = " + repr(v)))
            params_str = "\n".join(params_list)

            # Prepare CLI opts
            opts_str = ""
            if default_parser:
                cli_opts, _ = make_cli_opts(default_parser, params)
                opts_str = format_cli_opts(cli_opts, prefix="# ")
                opts_str += "\n\n"

            # Prepare description
            description = run.get("description", "").rstrip()
            if not description:
                description = "\n".join(description_template)
            description = textwrap.indent(description, " " * 4)

            # Prepare created
            created = run.get("created_at", "") or ""
            if created:
                created = to_iso(created)

            # Prepare alias
            alias = run.get("alias", "") or ""

            # Prepare custom
            custom_str = ""
            custom_dict = run.get("custom", {}) or {}
            if custom_dict:
                custom_yaml = yaml.dump(custom_dict, indent=4)
                custom_str = "\n\n# CUSTOM FIELDS\n\n" + custom_yaml

            # Content
            content = \
f"""{opts_str}created: {created}
alias: {alias}
params: |
{params_str}

description: |
{description}{custom_str}
"""

            # Write content
            with tempfile.NamedTemporaryFile(mode="w+", delete=False) as tf:
                tf.write(content)
                tf.flush()
                tmp = os.path.abspath(tf.name)

            # Open editor
            try:
                editor = os.environ.get("EDITOR", "vim")
                sh(f"{editor} {shlex.quote(tmp)}", no_output=True)
            except subprocess.CalledProcessError as e:
                os.unlink(tmp)
                print(f"ERROR: editor failed: {e}", file=sys.stderr)
                return 2

            # Read back
            with open(tmp, "r") as f:
                edited = f.read()

            os.unlink(tmp)

            # Strip CLI comment lines
            cleaned = "\n".join(line for line in edited.splitlines() if not line.startswith("#"))

            # Parse YAML back
            try:
                data = yaml.safe_load(cleaned)
                if not data:
                    data = {}
            except yaml.YAMLError as e:
                print(f"ERROR: YAML parsing error: {e}", file=sys.stderr)
                return 2

            # Update variables
            alias_str = data.get("alias", "") or ""
            created_str = data.get("created", "") or ""
            if created_str:
                created_str = to_iso(str(created_str))

            # Handle params
            params_str = data.get("params", "") or ""
            # Split into lines, drop empty ones
            params_lines = [line.strip() for line in params_str.splitlines() if line.strip()]

            # Split each line on '=', strip both sides, reformat
            pairs = []
            for line in params_lines:
                if "=" in line:
                    k, v = line.split("=", 1)  # split only once
                    pairs.append(f"{k.strip()}={v.strip()}")
            # Join into a single string
            params_str = " ".join(pairs)

            # Handle description
            description_str = data.get("description", "") or ""
            description_str = description_str.rstrip()
            if description_str.strip() == "\n".join(description_template):
                # strip away if unchanged template
                description_str = ""

            # Handle custom
            known_keys = ['created', 'alias', 'params', 'description']
            custom_keys = data.keys() - set(known_keys)
            custom_dict = {k: data[k] for k in custom_keys}

        sprout.edit(run=args.run,
                    head=args.head,
                    params_str=params_str,
                    description_str=description_str,
                    alias_str=alias_str,
                    created_str=created_str,
                    custom_dict=custom_dict)

        if args.run:
            print(f"Edited run {args.run}")
        else:
            print(f"Edited head {args.head}")
        return 0

    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2


def cli_rename(args, sprout: Sprout) -> int:
    try:
        sprout.rename(args.old_head, args.new_head)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    print(f"Renamed head '{args.old_head}' -> '{args.new_head}'")
    return 0


def _graph_dfs_order(roots, tree, runs):
    """DFS from roots, oldest child first - keeps chains contiguous."""
    order = []
    visited = set()
    stack = sorted(roots, key=lambda r: runs[r]["created_at"], reverse=True)
    while stack:
        rid = stack.pop()
        if rid in visited:
            continue
        visited.add(rid)
        order.append(rid)
        children = sorted(tree.get(rid, []), key=lambda c: runs[c]["created_at"], reverse=True)
        stack.extend(children)
    return order

def _graph_row(slots, node_col):
    """'*' at node_col, '|' at other active slots, ' ' at empty."""
    parts = []
    for i, s in enumerate(slots):
        parts.append('*' if i == node_col else ('|' if s is not None else ' '))
    return ' '.join(parts)

def _run_label(rid, headnames, colored=False):
    """'rid' alone, or 'rid head ...' when heads are listed.
    colored=True: adds the active-head dot and ANSI escapes (tree view).
    colored=False: plain text suitable for embedding in title strings."""
    if not headnames:
        return color(rid[:8]) if colored else rid
    if colored:
        dot = color("●", rgb=(0, 255, 0), bold=True)
        return dot + " " + color(rid) + " " + " ".join(color(h, bold=True) for h in headnames)
    return rid + " " + " ".join(headnames)


def _graph_node_lines(rid, runs, run_to_heads, slots, node_col, args, has_children=True,
                      params_diff=None, defaults=None, root_params=RootParams.PLACEHOLDER):
    """Return list of lines for this node (first line = node, rest = param diffs)."""
    r = runs[rid]
    parent_r = runs.get(r["parent"]) if r.get("parent") else None
    headnames = sorted(run_to_heads.get(rid, []))
    alias = f" ({r['alias']})" if r.get("alias") else ""

    ident = _run_label(rid, headnames, colored=True)

    term_w = shutil.get_terminal_size((80, 20)).columns if sys.stdout.isatty() else 80
    # cont lines: '| |   ' = (2*slots-1) + 3 spaces; use that as the binding constraint
    gutter = max(5, 2 * len(slots) + 2)
    maxlen = max(20, term_w - gutter)
    def _trunc(s):
        return s if len(s) <= maxlen else s[:maxlen - 3] + "..."

    if args.verbose:
        info_lines = [f"{ident}{alias} " + json.dumps(r.get("params", {})),
                      "  " + to_iso(r["created_at"])]
    else:
        diffs = []
        if parent_r is None:
            if root_params is RootParams.PLACEHOLDER:
                diffs = ["[all params]"]
            else:
                for k, v in (r.get("params") or {}).items():
                    if params_diff is not None:
                        lines = params_diff(k, None, v)
                        if lines is not None:
                            diffs.extend(_trunc(l) for l in lines)
                            continue
                    if root_params is RootParams.DIFF_TO_DEFAULTS:
                        if defaults is not None and str(v) == str(defaults.get(k)):
                            continue
                    diffs.append(_trunc(f"⇾ {k}: {v}"))
                if not diffs:
                    diffs = ["Δ ∅"]
        else:
            parent_params = parent_r.get("params") or {}
            for k, v in (r.get("params") or {}).items():
                in_parent = k in parent_params
                old_v = parent_params[k] if in_parent else None
                if in_parent and str(old_v) == str(v):
                    continue
                if params_diff is not None:
                    lines = params_diff(k, old_v, v)
                    if lines is not None:
                        diffs.extend(_trunc(l) for l in lines)
                        continue
                if not in_parent:
                    if defaults is not None and str(v) == str(defaults.get(k)):
                        continue
                    diffs.append(_trunc(f"⇾ {k}: {v}"))
                else:
                    diffs.append(_trunc(f"⇾ {k}: {old_v} -> {v}"))
            if not (r.get("params") or {}):
                diffs = ["∅"]
            elif not diffs:
                diffs = ["Δ ∅"]

        custom_dict = r.get("custom") or {}
        custom_lines = [_trunc(f"≡ {item}")
                        for item in flatten(custom_dict, fmt_custom_value)] if custom_dict else []

        info_lines = [f"{ident}{alias}"] + diffs + custom_lines

    # continuation prefix: '|' at active slots; leaf node uses ' ' at its own col
    cont_parts = []
    for i, s in enumerate(slots):
        if i == node_col and not has_children:
            cont_parts.append(' ')
        else:
            cont_parts.append('|' if s is not None else ' ')
    cont = ' '.join(cont_parts)

    pfx = _graph_row(slots, node_col)
    lines = [f"{pfx} {info_lines[0]}"]
    for extra in info_lines[1:]:
        lines.append(f"{cont}   {extra}")
    return lines

def _build_defaults(params_parser):
    if params_parser is None:
        return None
    return {k: str(v['default'])
            for k, v in extract_arg_defs(params_parser).items()
            if v['default'] is not None and not v['default_changes_behavior']}

def cli_tree(args, sprout: Sprout, params_diff=None, params_parser=None,
             root_params=RootParams.PLACEHOLDER) -> int:
    if getattr(args, 'root_params', None) is not None:
        root_params = RootParams(args.root_params)
    defaults = _build_defaults(params_parser)
    try:
        runs, heads, tree = sprout.get_tree(group=args.group)

        all_children = {c for cs in tree.values() for c in cs}
        roots = [rid for rid in runs if rid not in all_children]

        run_to_heads = defaultdict(list)
        for h, rid in heads.items():
            run_to_heads[rid].append(h)

        groups = sorted({r["group"] for r in runs.values()},
                        key=lambda g: min(r["created_at"] for r in runs.values()
                                          if r["group"] == g))

        for ig, g in enumerate(groups):
            if ig:
                print()
            print(color(f"▶ {g}", bold=True))

            group_roots = sorted(
                [rid for rid in roots if runs[rid]["group"] == g],
                key=lambda r: runs[r]["created_at"])
            order = _graph_dfs_order(group_roots, tree, runs)

            slots: List[Optional[str]] = []

            def col_of(rid):
                try: return slots.index(rid)
                except ValueError: return -1

            def alloc(rid, after=-1):
                for i in range(after + 1, len(slots)):
                    if slots[i] is None:
                        slots[i] = rid; return i
                slots.append(rid); return len(slots) - 1

            def free(i):
                slots[i] = None
                while slots and slots[-1] is None:
                    slots.pop()

            for rid in order:
                children = sorted(tree.get(rid, []),
                                  key=lambda c: runs[c]["created_at"],
                                  reverse=True)
                col = col_of(rid)
                if col == -1:
                    col = alloc(rid)

                for line in _graph_node_lines(rid, runs, run_to_heads, slots, col, args,
                                              has_children=bool(children),
                                              params_diff=params_diff,
                                              defaults=defaults,
                                              root_params=root_params):
                    print(line)

                if not children:
                    free(col)
                    connector = ' '.join('|' if s is not None else ' ' for s in slots)
                    print(connector)
                elif len(children) == 1:
                    slots[col] = children[0]
                    print(' '.join('|' if s is not None else ' ' for s in slots))
                else:
                    slots[col] = children[0]
                    new_cols = [alloc(c, after=col) for c in children[1:]]
                    parts = []
                    for i, s in enumerate(slots):
                        if i == col:
                            parts.append('|')
                        elif i in new_cols:
                            parts.append('\\')
                        elif s is not None:
                            parts.append('|')
                        else:
                            parts.append(' ')
                    print(' '.join(parts))

        return 0
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2


def cli_log(args,
            sprout: Sprout,
            default_parser: Optional[argparse.ArgumentParser] = None,
            params_parser=None) -> int:

    # renamed history: show ancestry diffs for run or head
    try:
        _, run_id = sprout.get_run(run=args.run or None, head=args.head or None)

        chain = sprout.history_chain(run_id)
        meta = sprout._load_meta()
        heads = meta.get("heads", {})
        defaults = _build_defaults(params_parser)
        params: Dict[str, str] = {}
        for i, (rid, r) in enumerate(chain):
            run_params = r["params"]
            diffs = {}
            for k, v in run_params.items():
                if k not in params:
                    if defaults is None or str(v) != str(defaults.get(k)):
                        diffs[k] = repr(v)
                else:
                    old = params[k]
                    if str(old) != str(v):
                        diffs[k] = f"{old} -> {v}"
            params.update(run_params)
            alias = f" ({r['alias']})" if r.get("alias") else ""
            ts = to_iso(r["created_at"])
            active_heads = [h for h, run in heads.items() if run == rid]
            title = f"> {_run_label(rid, active_heads)}{alias} at {ts}"
            if i > 0:
                print()
            print(color(title, bold=True))
            if default_parser:
                cli_opts, _ = make_cli_opts(default_parser, run_params)
                opts = format_cli_opts(cli_opts, fit_terminal_width=False)
                print(f"{opts}")
                print()
            if i == 0:
                if diffs:
                    print("  Initial params:")
                else:
                    print("  No params")
            else:
                if diffs:
                    print("  Params changed:")
                else:
                    print("  No params changes")
            max_len = 0
            for k, v in diffs.items():
                max_len = max(max_len, len(k))
            fmt = "    %s%s%s"
            for k, v in diffs.items():
                print(fmt % (k, " " * (max_len - len(k)), " = " + v))

            description = r["description"]
            if description:
                description = textwrap.indent(description, " " * 4)
                print()
                print("  Description:")
                print(description)

            custom_dict = r.get("custom", {}) or {}
            if custom_dict:
                custom_yaml = yaml.dump(custom_dict, indent=4)
                custom_yaml = textwrap.indent(custom_yaml, " " * 4)
                print()
                print("  Custom fields:")
                print(custom_yaml)

        return 0
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2


def cli_show(args,
             sprout: Sprout,
             default_parser: Optional[argparse.ArgumentParser] = None,
             skip_params=None,
             params_overrides_fn=None,
             params_parser=None) -> int:
    try:
        meta = sprout._load_meta()
        _, run_id = sprout.get_run(run=args.run or None, head=args.head or None, meta=meta)
        heads = meta.get("heads", {})

        chain = sprout.history_chain(run_id)
        rid, r = chain[-1]
        run_params = r["params"]
        active_heads = [h for h, run in heads.items() if run == rid]

        if default_parser:
            cli_opts, new_params = make_cli_opts(default_parser, run_params,
                                                  all_params=args.all_params,
                                                  skip_params=skip_params,
                                                  params_overrides_fn=params_overrides_fn)
            opts = format_cli_opts(cli_opts, fit_terminal_width=False)
            print(opts)

        if not (args.params or args.all_params):
            return 0

        alias = f" ({r['alias']})" if r.get("alias") else ""
        ts = to_iso(r["created_at"])
        title = f"> {_run_label(rid, active_heads)}{alias} at {ts}"
        print()
        print(color(title, bold=True))

        prev_params = chain[-2][1]["params"] if len(chain) > 1 else {}
        defaults = _build_defaults(params_parser)
        diffs = {}
        for k, v in run_params.items():
            if k not in prev_params:
                if defaults is None or str(v) != str(defaults.get(k)):
                    diffs[k] = repr(v)
            else:
                old = prev_params[k]
                if str(old) != str(v):
                    diffs[k] = f"{old} -> {v}"

        if args.all_params:
            fmt = "    %s%s%s"
            if run_params:
                print("  Stored params:")
                max_len = max((len(k) for k in run_params), default=0)
                for k, v in run_params.items():
                    print(fmt % (k, " " * (max_len - len(k)), " = " + repr(v)))
            else:
                print("  No params")
            if new_params:
                print()
                print("  Post-run defaults:")
                max_len = max((len(k) for k in new_params), default=0)
                for k, v in new_params.items():
                    print(fmt % (k, " " * (max_len - len(k)), " = " + repr(v)))
        else:
            if len(chain) == 1:
                if diffs:
                    print("  Initial params:")
                else:
                    print("  No params")
            else:
                if diffs:
                    print("  Params changed:")
                else:
                    print("  No params changes")
            max_len = max((len(k) for k in diffs), default=0)
            fmt = "    %s%s%s"
            for k, v in diffs.items():
                print(fmt % (k, " " * (max_len - len(k)), " = " + v))

        description = r.get("description", "")
        if description:
            description = textwrap.indent(description, " " * 4)
            print()
            print("  Description:")
            print(description)

        custom_dict = r.get("custom", {}) or {}
        if custom_dict:
            custom_yaml = yaml.dump(custom_dict, indent=4)
            custom_yaml = textwrap.indent(custom_yaml, " " * 4)
            print()
            print("  Custom fields:")
            print(custom_yaml)

        return 0
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2


def cli_fetch(args, sprout: Sprout):

    src_host = args.src_host
    if not src_host.endswith("/"):
        src_host += "/"

    repo_id = sprout._borg_repo_id()
    if repo_id:
        # Prevent this fatal error: "Cache is newer than repository -
        # do you have multiple, independently updated repos with same
        # ID?" with the procedure taken from here:
        # https://borgbackup.readthedocs.io/en/stable/faq.html#this-is-either-an-attack-or-unsafe-warning
        sprout._borg_delete_repo_cache()
        sh(f"rm -f ~/.config/borg/security/{repo_id}/manifest-timestamp")

    cmd = f"rsync -avz --delete --ignore-errors --delay-updates --partial-dir=.partial {src_host} {args.working} || true"
    for out in sh(cmd, stream=True):
        print(out)

def cli_exec(args, sprout: Sprout) -> int:
    """If a run ID is provided, extract an archived run to a temporary
    directory, execute the command there, and clean up. If a head name
    is provided, execute the command from the active head directory."""
    try:
        if not args.exec_cmd:
            print("ERROR: exec requires a command to be passed for execution", file=sys.stderr)
            return 2

        meta = sprout._load_meta()
        _, run_id = sprout.get_run(run=args.run or None, head=args.head or None, meta=meta)
        active_head = sprout._active_head_for_run(run_id, meta)

        cmd = list(args.exec_cmd)
        if os.sep in cmd[0]:
            # Resolve to absolute path if relative is provided
            cmd[0] = os.path.abspath(cmd[0])
        if active_head:
            work_dir = sprout._active_dir(active_head)
            return subprocess.run(cmd, cwd=work_dir).returncode
        else:
            sprout._borg_extract(run_id)
            work_dir = sprout._head_dir(run_id)
            try:
                return subprocess.run(cmd, cwd=work_dir).returncode
            finally:
                if is_dir(work_dir):
                    rmtree(work_dir)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

def cli_gc(args, sprout: Sprout) -> int:
    """Run borg compact (GC) then borg check --verify-data on the repo."""
    try:
        repo = shlex.quote(sprout.repo_path)
        print("Running borg compact...")
        sh(f"borg compact {repo}", env=BORG_ENV, no_output=True)
        print("Running borg check --verify-data...")
        sh(f"borg check --verify-data {repo}", env=BORG_ENV, no_output=True)
        print("GC and verification complete.")
        return 0
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

def build_parser(prog, suppress_working_dir=False, add_help=True):
    parser = argparse.ArgumentParser(prog=prog, description="Sprout CLI", add_help=add_help)
    if suppress_working_dir:
        # Do not require --working and suppress help for it, expecting
        # it will be passed anyway in main()
        parser.add_argument("--working", help=argparse.SUPPRESS)
    else:
        parser.add_argument("--working", required=True, help="Sprout working directory")
    parser.add_argument("--debug", action="store_true", help="Enables debug output")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # create
    pc = sub.add_parser("create", help="Create a run within a group or from a specified run or head.")
    pc.add_argument("group", nargs="?", help="Group name (required unless --from-run/--from-head used)")
    pc.add_argument("--head", help="Create an active head pointing to the new run")
    pc.add_argument("--from-run", dest="from_run", help="Copy from existing run id")
    pc.add_argument("--from-head", dest="from_head", help="Copy from an existing head name")
    pc.add_argument("--params", default=None, help="Set params: e.g. --params \"--lr 0.1 --batch 64\"")
    pc.add_argument("--description", default=None, help="Set description string (use bash $'line\\nline' for newlines)")
    pc.add_argument("--alias", default=None, help="Set alias")

    # clone
    pcl = sub.add_parser("clone", help="Clone a run or head without mutating source or parent")
    pcl.add_argument("group", nargs="?", help="New group name (required unless --parent-run/--parent-head used)")
    src_group = pcl.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--from-run", dest="from_run", help="Source run id")
    src_group.add_argument("--from-head", dest="from_head", help="Source head name")
    pcl.add_argument("--head", help="Create an active head for the cloned run")
    parent_group = pcl.add_mutually_exclusive_group()
    parent_group.add_argument("--parent-run", dest="parent_run", help="Attach as leaf-child of this run id")
    parent_group.add_argument("--parent-head", dest="parent_head", help="Attach as leaf-child of this head's run")
    pcl.add_argument("--params", default=None, help="Override params")
    pcl.add_argument("--description", default=None, help="Override description")
    pcl.add_argument("--alias", default=None, help="Override alias")

    # persist
    pp = sub.add_parser("persist", help="Persist a head or all heads")
    pp.add_argument("head", nargs="?", help="Persist a head or all heads")

    # remove
    pr = sub.add_parser("remove", help="Remove the whole group, run or head")
    pr.add_argument("--group", help="Remove whole group and all runs")
    pr.add_argument("--run", dest="run", help="Remove run id")
    pr.add_argument("--head", help="Remove head and active state")
    pr.add_argument("--whole-branch", action="store_true", help="Removes the entire branch along with its children")

    # edit
    pe = sub.add_parser("edit", help="Edit meta info for specified run or head")
    group = pe.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", help="Run id to edit")
    group.add_argument("--head", help="Head name to edit")
    pe.add_argument("--params", default=None, help="Set params")
    pe.add_argument("--description", default=None, help="Set description")
    pe.add_argument("--alias", default=None, help="Set alias")

    # rewind
    prw = sub.add_parser("rewind", help="Reset head to its parent state")
    prw.add_argument("head", help="Head name to rewind")
    prw.add_argument("--persist", action="store_true",
                     help="Persist current state as a permanent branch before rewinding")

    # switch
    psw = sub.add_parser("switch", help="Reattach a head to a different existing run")
    psw.add_argument("head", help="Head name to reattach")
    psw.add_argument("to_run", help="Target run id")
    psw.add_argument("--persist", action="store_true",
                     help="Archive current active state to borg before switching")

    # rename
    pr = sub.add_parser("rename", help="Rename head")
    pr.add_argument("old_head", help="Head name which should be renamed")
    pr.add_argument("new_head", help="New head name")

    # tree
    pt = sub.add_parser("tree", help="Show tree of runs (heads marked green)")
    pt.add_argument("--group", help="Filter by group")
    pt.add_argument("--verbose", action="store_true", help="Show full params and timestamps")
    pt.add_argument("--root-params", dest="root_params",
                    choices=[m.value for m in RootParams], default=None,
                    help="Root-run param display: placeholder (default), all, diff-to-defaults")

    # log (history)
    pl = sub.add_parser("log", help="Show ancestry/diffs (history) for run or head")
    pl.add_argument("--run", help="Run id")
    pl.add_argument("--head", help="Head name")

    # show (leaf details)
    ps = sub.add_parser("show", help="Show details for the last leaf of a run or head")
    ps.add_argument("--run", help="Run id")
    ps.add_argument("--head", help="Head name")
    ps.add_argument("--params", action="store_true",
                    help="Also show title, param changes, description, and custom fields")
    ps.add_argument("--all", dest="all_params", action="store_true",
                    help="Show all params and CLI opts, not just those differing from parent/defaults")

    # fetch
    prs = sub.add_parser("fetch", help="Fetches run states and heads from the remote repo")
    prs.add_argument("src_host", help="The remote source host for copying, can be specified in the user@host:/path format")

    # exec
    pe = sub.add_parser("exec", help="Execute a command in an archived run's directory")
    pe.add_argument("--run", help="Run id to extract and execute in")
    pe.add_argument("--head", help="Head name to execute in")
    pe.add_argument("exec_cmd", nargs=argparse.REMAINDER, help="Command to run")

    sub.add_parser("gc", help="Compact borg repo (GC) and verify data integrity")

    return parser

# -------------------------
# CLI entrypoint
# -------------------------

def main(argv=None, default_parser: Optional[argparse.ArgumentParser] = None,
         params_diff=None, skip_params=None, params_overrides_fn=None,
         params_parser=None, root_params=RootParams.PLACEHOLDER) -> int:
    parser = build_parser("sprout")
    args = parser.parse_args(argv)

    global DEBUG
    DEBUG = args.debug

    seed = os.environ.get("SEED")
    if seed:
        seed = int(seed)

    try:
        sprout = Sprout(args.working, seed=seed)
    except Exception as e:
        print(f"ERROR initializing Sprout: {e}", file=sys.stderr)
        return 2

    ret = None

    with scoped_lock(sprout.lock):
        if args.cmd == "create":
            ret = cli_create(args, sprout)
        elif args.cmd == "clone":
            ret = cli_clone(args, sprout)
        elif args.cmd == "persist":
            ret = cli_persist(args, sprout)
        elif args.cmd == "remove":
            ret = cli_remove(args, sprout)
        elif args.cmd == "edit":
            ret = cli_edit(args, sprout, default_parser=default_parser)
        elif args.cmd == "rewind":
            ret = cli_rewind(args, sprout)
        elif args.cmd == "switch":
            ret = cli_switch(args, sprout)
        elif args.cmd == "rename":
            ret = cli_rename(args, sprout)
        elif args.cmd == "tree":
            ret = cli_tree(args, sprout, params_diff=params_diff, params_parser=params_parser,
                           root_params=root_params)
        elif args.cmd == "log":
            ret = cli_log(args, sprout, default_parser=default_parser,
                          params_parser=params_parser)
        elif args.cmd == "show":
            ret = cli_show(args, sprout, default_parser=default_parser,
                           skip_params=skip_params,
                           params_overrides_fn=params_overrides_fn,
                           params_parser=params_parser)
        elif args.cmd == "fetch":
            ret = cli_fetch(args, sprout)
        elif args.cmd == "exec":
            ret = cli_exec(args, sprout)
        elif args.cmd == "gc":
            ret = cli_gc(args, sprout)
        else:
            parser.print_help()
            return 1
        sprout.verify()

    return ret

class SproutCLITests(unittest.TestCase):
    def setUp(self):
        # create a fresh temporary working directory
        self.tmpdir = tempfile.mkdtemp(prefix="sprout-test-")
        self.sprout = Sprout(self.tmpdir)

    def tearDown(self):
        shutil.rmtree(self.tmpdir)

    def run_cmd(self, args):
        """Run a shell command and return (returncode, stdout, stderr)."""
        result = subprocess.run(
            args,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        return result.returncode, result.stdout, result.stderr

    def run_sprout(self, args):
        """Run sprout CLI command and return (returncode, stdout, stderr)."""
        return self.run_cmd(f"SEED=1 python3 {__file__} --working {self.tmpdir} " + args)

    def test_create_remove(self):
        # create group
        rc, out, err = self.run_sprout("create GroupA")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': []})
        self.assertEqual(heads, {})

        # create another run with a head
        rc, out, err = self.run_sprout("create GroupA --head A")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': [], '20c9a09f': []})
        self.assertEqual(heads, {'A': '20c9a09f'})

        # create head B from last run
        rc, out, err = self.run_sprout("create --head B --from-run 2ca5a9eb")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': ['5ed00be8'], '20c9a09f': [], '5ed00be8': []})
        self.assertEqual(heads, {'A': '20c9a09f', 'B': '5ed00be8'})

        # persist all
        rc, out, err = self.run_sprout("persist")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': ['5ed00be8'], '20c9a09f': [], '5ed00be8': []})
        self.assertEqual(heads, {})

        # create head A from last run
        rc, out, err = self.run_sprout("create --head A --from-run 2ca5a9eb")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': ['5ed00be8', '49049a55'], '20c9a09f': [], '5ed00be8': [], '49049a55': []})
        self.assertEqual(heads, {'A': '49049a55'})

        # create random file in A and checksum it
        rc, out, err = self.run_cmd(f"dd if=/dev/random of={self.tmpdir}/active/A/FILE1 bs=1M count=128")
        self.assertEqual(rc, 0, msg=err)
        rc, out, err = self.run_cmd(f"cd {self.tmpdir}/active/A && md5sum FILE1 >> md5sum.txt")
        self.assertEqual(rc, 0, msg=err)
        self.assertEqual(sorted(os.listdir(f"{self.tmpdir}/active/A")), ["FILE1", "md5sum.txt"])

        # persist A
        rc, out, err = self.run_sprout("persist A")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': ['5ed00be8', '49049a55'], '20c9a09f': [], '5ed00be8': [], '49049a55': []})
        self.assertEqual(heads, {})

        # create head A from last run
        rc, out, err = self.run_sprout("create --head A --from-run 49049a55")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': ['5ed00be8', '49049a55'], '20c9a09f': [], '5ed00be8': [], '49049a55': ['4a60cce4'], '4a60cce4': []})
        self.assertEqual(heads, {'A': '4a60cce4'})

        # verify checksums
        rc, out, err = self.run_cmd(f"cd {self.tmpdir}/active/A && md5sum -c md5sum.txt")
        self.assertEqual(rc, 0, msg=err)
        self.assertEqual(sorted(os.listdir(f"{self.tmpdir}/active/A")), ["FILE1", "md5sum.txt"])
        rc, out, err = self.run_cmd(f"cd {self.tmpdir}/active/A && cat md5sum.txt | awk '{{print $2}}' | sort | xargs")
        self.assertEqual(out, "FILE1\n", msg=err)

        """
        Group: GroupA
        ├─ 2ca5a9eb params=∅
        │  ├─ 5ed00be8 params=∅
        │  └─ 49049a55 params=∅
        │     └─ ● A params=∅
        └─ 20c9a09f params=∅
        """

        # create head B from head A
        rc, out, err = self.run_sprout("create --head B --from-head A")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': ['5ed00be8', '49049a55'], '20c9a09f': [], '5ed00be8': [], '49049a55': ['4a60cce4'], '4a60cce4': ['fc27ffe9', 'ce6cdcbc'], 'fc27ffe9': [], 'ce6cdcbc': []})
        self.assertEqual(heads, {'A': 'fc27ffe9', 'B': 'ce6cdcbc'})

        """
        Group: GroupA
        ├─ 2ca5a9eb params=∅
        │  ├─ 5ed00be8 params=∅
        │  └─ 49049a55 params=∅
        │     └─ 4a60cce4 params=∅
        │        ├─ ● A params=∅
        │        └─ ● B params=∅
        └─ 20c9a09f params=∅
        """

        # create random file in B and checksum it
        rc, out, err = self.run_cmd(f"dd if=/dev/random of={self.tmpdir}/active/B/FILE2 bs=1M count=128")
        self.assertEqual(rc, 0, msg=err)
        rc, out, err = self.run_cmd(f"cd {self.tmpdir}/active/B && md5sum FILE2 >> md5sum.txt")
        self.assertEqual(rc, 0, msg=err)
        self.assertEqual(sorted(os.listdir(f"{self.tmpdir}/active/B")), ["FILE1", "FILE2", "md5sum.txt"])

        # persist all
        rc, out, err = self.run_sprout("persist")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': ['5ed00be8', '49049a55'], '20c9a09f': [], '5ed00be8': [], '49049a55': ['4a60cce4'], '4a60cce4': ['fc27ffe9', 'ce6cdcbc'], 'fc27ffe9': [], 'ce6cdcbc': []})
        self.assertEqual(heads, {})

        # create head A from run
        rc, out, err = self.run_sprout("create --head A --from-run fc27ffe9")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': ['5ed00be8', '49049a55'], '20c9a09f': [], '5ed00be8': [], '49049a55': ['4a60cce4'], '4a60cce4': ['fc27ffe9', 'ce6cdcbc'], 'fc27ffe9': ['05b93cfe'], 'ce6cdcbc': [], '05b93cfe': []})
        self.assertEqual(heads, {'A': '05b93cfe'})

        """
        Group: GroupA
        ├─ 2ca5a9eb params=∅
        │  ├─ 5ed00be8 params=∅
        │  └─ 49049a55 params=∅
        │     └─ 4a60cce4 params=∅
        │        ├─ fc27ffe9 params=∅
        │        │  └─ ● A params=∅
        │        └─ ce6cdcbc params=∅
        └─ 20c9a09f params=∅
        """

        # create head B from run
        rc, out, err = self.run_sprout("create --head B --from-run ce6cdcbc")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': ['5ed00be8', '49049a55'], '20c9a09f': [], '5ed00be8': [], '49049a55': ['4a60cce4'], '4a60cce4': ['fc27ffe9', 'ce6cdcbc'], 'fc27ffe9': ['05b93cfe'], 'ce6cdcbc': ['89bbb8a0'], '05b93cfe': [], '89bbb8a0': []})
        self.assertEqual(heads, {'A': '05b93cfe', 'B': '89bbb8a0'})

        """
        Group: GroupA
        ├─ 2ca5a9eb params=∅
        │  ├─ 5ed00be8 params=∅
        │  └─ 49049a55 params=∅
        │     └─ 4a60cce4 params=∅
        │        ├─ fc27ffe9 params=∅
        │        │  └─ ● A params=∅
        │        └─ ce6cdcbc params=∅
        │           └─ ● B params=∅
        └─ 20c9a09f params=∅
        """

        # verify checksums for A
        rc, out, err = self.run_cmd(f"cd {self.tmpdir}/active/A && md5sum -c md5sum.txt")
        self.assertEqual(rc, 0, msg=err)
        self.assertEqual(sorted(os.listdir(f"{self.tmpdir}/active/A")), ["FILE1", "md5sum.txt"])
        rc, out, err = self.run_cmd(f"cd {self.tmpdir}/active/A && cat md5sum.txt | awk '{{print $2}}' | sort | xargs")
        self.assertEqual(out, "FILE1\n", msg=err)

        # verify checksums for B
        rc, out, err = self.run_cmd(f"cd {self.tmpdir}/active/B && md5sum -c md5sum.txt")
        self.assertEqual(rc, 0, msg=err)
        self.assertEqual(sorted(os.listdir(f"{self.tmpdir}/active/B")), ["FILE1", "FILE2", "md5sum.txt"])
        rc, out, err = self.run_cmd(f"cd {self.tmpdir}/active/B && cat md5sum.txt | awk '{{print $2}}' | sort | xargs")
        self.assertEqual(out, "FILE1 FILE2\n", msg=err)

        # create head B which already exists
        rc, out, err = self.run_sprout("create --head B --from-run 2ca5a9eb")
        self.assertEqual(rc, 2, msg=err)

        # create head C from a non-existent run
        rc, out, err = self.run_sprout("create --head C --from-run fefefefe")
        self.assertEqual(rc, 2, msg=err)

        # create from a non-existent head
        rc, out, err = self.run_sprout("create --from-head C")
        self.assertEqual(rc, 2, msg=err)

        # create random file in A and checksum it
        rc, out, err = self.run_cmd(f"dd if=/dev/random of={self.tmpdir}/active/A/FILE3 bs=1M count=128")
        self.assertEqual(rc, 0, msg=err)
        rc, out, err = self.run_cmd(f"cd {self.tmpdir}/active/A && md5sum FILE3 >> md5sum.txt")
        self.assertEqual(rc, 0, msg=err)
        self.assertEqual(sorted(os.listdir(f"{self.tmpdir}/active/A")), ["FILE1", "FILE3", "md5sum.txt"])

        # get checksums from A
        rc, md5sum_A1, err = self.run_cmd(f"cd {self.tmpdir}/active/A && cat md5sum.txt")
        self.assertEqual(rc, 0, msg=err)

        # move head A forward
        rc, out, err = self.run_sprout("create --from-head A")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': ['5ed00be8', '49049a55'], '20c9a09f': [], '5ed00be8': [], '49049a55': ['4a60cce4'], '4a60cce4': ['fc27ffe9', 'ce6cdcbc'], 'fc27ffe9': ['05b93cfe'], 'ce6cdcbc': ['89bbb8a0'], '89bbb8a0': [], '05b93cfe': ['0ffd83bf'], '0ffd83bf': []})
        self.assertEqual(heads, {'A': '0ffd83bf', 'B': '89bbb8a0'})

        """
        Group: GroupA
        ├─ 2ca5a9eb params=∅
        │  ├─ 5ed00be8 params=∅
        │  └─ 49049a55 params=∅
        │     └─ 4a60cce4 params=∅
        │        ├─ fc27ffe9 params=∅
        │        │  └─ 05b93cfe params=∅
        │        │     └─ ● A params=∅
        │        └─ ce6cdcbc params=∅
        │           └─ ● B params=∅
        └─ 20c9a09f params=∅
        """

        # verify checksums for A
        rc, out, err = self.run_cmd(f"cd {self.tmpdir}/active/A && md5sum -c md5sum.txt")
        self.assertEqual(rc, 0, msg=err)
        self.assertEqual(sorted(os.listdir(f"{self.tmpdir}/active/A")), ["FILE1", "FILE3", "md5sum.txt"])
        rc, out, err = self.run_cmd(f"cd {self.tmpdir}/active/A && cat md5sum.txt | awk '{{print $2}}' | sort | xargs")
        self.assertEqual(out, "FILE1 FILE3\n", msg=err)

        # verify A checksums
        rc, out, err = self.run_cmd(f"cd {self.tmpdir}/active/A && cat md5sum.txt")
        self.assertEqual(rc, 0, msg=err)
        self.assertEqual(out, md5sum_A1)

        # create random file in A and checksum it
        rc, out, err = self.run_cmd(f"dd if=/dev/random of={self.tmpdir}/active/A/FILE4 bs=1M count=128")
        self.assertEqual(rc, 0, msg=err)
        rc, out, err = self.run_cmd(f"cd {self.tmpdir}/active/A && md5sum FILE4 >> md5sum.txt")
        self.assertEqual(rc, 0, msg=err)
        self.assertEqual(sorted(os.listdir(f"{self.tmpdir}/active/A")), ["FILE1", "FILE3", "FILE4", "md5sum.txt"])

        # get checksums from A
        rc, md5sum_A2, err = self.run_cmd(f"cd {self.tmpdir}/active/A && cat md5sum.txt")
        self.assertEqual(rc, 0, msg=err)

        # create head C from a parent A state
        rc, out, err = self.run_sprout("create --head C --from-run 05b93cfe")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': ['5ed00be8', '49049a55'], '20c9a09f': [], '5ed00be8': [], '49049a55': ['4a60cce4'], '4a60cce4': ['fc27ffe9', 'ce6cdcbc'], 'fc27ffe9': ['05b93cfe'], 'ce6cdcbc': ['89bbb8a0'], '89bbb8a0': [], '05b93cfe': ['0ffd83bf', 'abc5beca'], '0ffd83bf': [], 'abc5beca': []})
        self.assertEqual(heads, {'A': '0ffd83bf', 'B': '89bbb8a0', 'C': 'abc5beca'})

        """
        Group: GroupA
        ├─ 2ca5a9eb params=∅
        │  ├─ 5ed00be8 params=∅
        │  └─ 49049a55 params=∅
        │     └─ 4a60cce4 params=∅
        │        ├─ fc27ffe9 params=∅
        │        │  └─ 05b93cfe params=∅
        │        │     ├─ ● A params=∅
        │        │     └─ ● C params=∅
        │        └─ ce6cdcbc params=∅
        │           └─ ● B params=∅
        └─ 20c9a09f params=∅
        """

        # verify checksums for C
        rc, out, err = self.run_cmd(f"cd {self.tmpdir}/active/C && md5sum -c md5sum.txt")
        self.assertEqual(rc, 0, msg=err)
        self.assertEqual(sorted(os.listdir(f"{self.tmpdir}/active/C")), ["FILE1", "FILE3", "md5sum.txt"])
        rc, out, err = self.run_cmd(f"cd {self.tmpdir}/active/C && cat md5sum.txt | awk '{{print $2}}' | sort | xargs")
        self.assertEqual(out, "FILE1 FILE3\n", msg=err)

        # verify C checksums - should be equal to previous A state
        rc, out, err = self.run_cmd(f"cd {self.tmpdir}/active/C && cat md5sum.txt")
        self.assertEqual(rc, 0, msg=err)
        self.assertEqual(out, md5sum_A1)

        # remove head C
        rc, out, err = self.run_sprout("remove --head C")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': ['5ed00be8', '49049a55'], '20c9a09f': [], '5ed00be8': [], '49049a55': ['4a60cce4'], '4a60cce4': ['fc27ffe9', 'ce6cdcbc'], 'fc27ffe9': ['05b93cfe'], 'ce6cdcbc': ['89bbb8a0'], '89bbb8a0': [], '05b93cfe': ['0ffd83bf'], '0ffd83bf': []})
        self.assertEqual(heads, {'A': '0ffd83bf', 'B': '89bbb8a0'})

        """
        Group: GroupA
        ├─ 2ca5a9eb params=∅
        │  ├─ 5ed00be8 params=∅
        │  └─ 49049a55 params=∅
        │     └─ 4a60cce4 params=∅
        │        ├─ fc27ffe9 params=∅
        │        │  └─ 05b93cfe params=∅
        │        │     └─ ● A params=∅
        │        └─ ce6cdcbc params=∅
        │           └─ ● B params=∅
        └─ 20c9a09f params=∅
        """

        # verify checksums for A
        rc, out, err = self.run_cmd(f"cd {self.tmpdir}/active/A && md5sum -c md5sum.txt")
        self.assertEqual(rc, 0, msg=err)
        self.assertEqual(sorted(os.listdir(f"{self.tmpdir}/active/A")), ["FILE1", "FILE3", "FILE4", "md5sum.txt"])
        rc, out, err = self.run_cmd(f"cd {self.tmpdir}/active/A && cat md5sum.txt | awk '{{print $2}}' | sort | xargs")
        self.assertEqual(out, "FILE1 FILE3 FILE4\n", msg=err)

        # remove node, reparent children
        rc, out, err = self.run_sprout("remove --run fc27ffe9")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': ['5ed00be8', '49049a55'], '20c9a09f': [], '5ed00be8': [], '49049a55': ['4a60cce4'], '4a60cce4': ['ce6cdcbc', '05b93cfe'], 'ce6cdcbc': ['89bbb8a0'], '89bbb8a0': [], '05b93cfe': ['0ffd83bf'], '0ffd83bf': []})
        self.assertEqual(heads, {'A': '0ffd83bf', 'B': '89bbb8a0'})

        """
        Group: GroupA
        ├─ 2ca5a9eb params=∅
        │  ├─ 5ed00be8 params=∅
        │  └─ 49049a55 params=∅
        │     └─ 4a60cce4 params=∅
        │        ├─ ce6cdcbc params=∅
        │        │  └─ ● B params=∅
        │        └─ 05b93cfe params=∅
        │           └─ ● A params=∅
        └─ 20c9a09f params=∅
        """

        # remove the whole branch
        rc, out, err = self.run_sprout("remove --run 4a60cce4 --whole-branch")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': ['5ed00be8', '49049a55'], '20c9a09f': [], '5ed00be8': [], '49049a55': []})
        self.assertEqual(heads, {})

        """
        Group: GroupA
        ├─ 2ca5a9eb params=∅
        │  ├─ 5ed00be8 params=∅
        │  └─ 49049a55 params=∅
        └─ 20c9a09f params=∅
        """

        # create headless run from another run
        rc, out, err = self.run_sprout("create --from-run 20c9a09f")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': ['5ed00be8', '49049a55'], '20c9a09f': ['4a60cce4'], '5ed00be8': [], '49049a55': [], '4a60cce4': []})
        self.assertEqual(heads, {})

        """
        Group: GroupA
        ├─ 2ca5a9eb params=∅
        │  ├─ 5ed00be8 params=∅
        │  └─ 49049a55 params=∅
        └─ 20c9a09f params=∅
           └─ 4a60cce4 params=∅
        """

        # remove the whole group
        rc, out, err = self.run_sprout("remove --group GroupA")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {})
        self.assertEqual(heads, {})

        if False:
            rc, out, err = self.run_sprout("tree")
            print(out)
            runs, heads, tree = self.sprout.get_tree()
            print(tree)
            print()
            print(heads)

    def test_create_with_params(self):
        # create another run with a head and empty params, description, alias
        rc, out, err = self.run_sprout("create GroupA --head A")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': []})
        self.assertEqual(heads, {'A': '2ca5a9eb'})
        self.assertEqual(runs['2ca5a9eb']['params'], {})
        self.assertEqual(runs['2ca5a9eb']['description'], "")
        self.assertEqual(runs['2ca5a9eb']['alias'], "")

        # move head A forward, but update params, description, alias
        rc, out, err = self.run_sprout("create --from-head A --params 'a1 1' --alias a1-alias --description a1-desc")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': ['20c9a09f'], '20c9a09f': []})
        self.assertEqual(heads, {'A': '20c9a09f'})
        # previous head
        self.assertEqual(runs['2ca5a9eb']['params'], {})
        self.assertEqual(runs['2ca5a9eb']['description'], "")
        self.assertEqual(runs['2ca5a9eb']['alias'], "")
        # updated current head A
        self.assertEqual(runs['20c9a09f']['params'], {'a1': 1})
        self.assertEqual(runs['20c9a09f']['description'], "a1-desc")
        self.assertEqual(runs['20c9a09f']['alias'], "a1-alias")

        """
        Group: GroupA
        └─ 2ca5a9eb params=∅
           └─ ● A (a1-alias) params=a1
        """

        # move head A forward, but update params, description, alias
        rc, out, err = self.run_sprout("create --from-head A --params 'a2 2' --alias a2-alias --description a2-desc")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': ['20c9a09f'], '20c9a09f': ['5ed00be8'], '5ed00be8': []})
        self.assertEqual(heads, {'A': '5ed00be8'})
        # previous previous head
        self.assertEqual(runs['2ca5a9eb']['params'], {})
        self.assertEqual(runs['2ca5a9eb']['description'], "")
        self.assertEqual(runs['2ca5a9eb']['alias'], "")
        # previous head
        self.assertEqual(runs['20c9a09f']['params'], {'a1': 1})
        self.assertEqual(runs['20c9a09f']['description'], "a1-desc")
        self.assertEqual(runs['20c9a09f']['alias'], "a1-alias")
        # updated current head A
        self.assertEqual(runs['5ed00be8']['params'], {'a2': 2})
        self.assertEqual(runs['5ed00be8']['description'], "a2-desc")
        self.assertEqual(runs['5ed00be8']['alias'], "a2-alias")

        """
        Group: GroupA
        └─ 2ca5a9eb params=∅
           └─ 20c9a09f (a1-alias) params=a1
              └─ ● A (a2-alias) params=a2
        """

        # create head B from head A
        rc, out, err = self.run_sprout("create --head B --from-head A --params 'b1 1' --alias b1-alias --description b1-desc")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': ['20c9a09f'], '20c9a09f': ['5ed00be8'], '5ed00be8': ['49049a55', '4a60cce4'], '49049a55': [], '4a60cce4': []})
        self.assertEqual(heads, {'A': '49049a55', 'B': '4a60cce4'})
        # previous previous previous head A
        self.assertEqual(runs['2ca5a9eb']['params'], {})
        self.assertEqual(runs['2ca5a9eb']['description'], "")
        self.assertEqual(runs['2ca5a9eb']['alias'], "")
        # previous previous head A
        self.assertEqual(runs['20c9a09f']['params'], {'a1': 1})
        self.assertEqual(runs['20c9a09f']['description'], "a1-desc")
        self.assertEqual(runs['20c9a09f']['alias'], "a1-alias")
        # previous head A
        self.assertEqual(runs['5ed00be8']['params'], {'a2': 2})
        self.assertEqual(runs['5ed00be8']['description'], "a2-desc")
        self.assertEqual(runs['5ed00be8']['alias'], "a2-alias")
        # current head A
        self.assertEqual(runs['49049a55']['params'], {'a2': 2})
        self.assertEqual(runs['49049a55']['description'], "a2-desc")
        self.assertEqual(runs['49049a55']['alias'], "a2-alias")
        # current head B
        self.assertEqual(runs['4a60cce4']['params'], {'b1': 1})
        self.assertEqual(runs['4a60cce4']['description'], "b1-desc")
        self.assertEqual(runs['4a60cce4']['alias'], "b1-alias")


        """
        Group: GroupA
        └─ 2ca5a9eb params=∅
           └─ 20c9a09f (a1-alias) params=a1
              └─ 5ed00be8 (a2-alias) params=a2
                 ├─ ● A (a2-alias) params=a2
                 └─ ● B (b1-alias) params=b1
        """

        # create headless snapshot from head B without params
        rc, out, err = self.run_sprout("create --from-head B")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': ['20c9a09f'], '20c9a09f': ['5ed00be8'], '5ed00be8': ['49049a55', '4a60cce4'], '49049a55': [], '4a60cce4': ['fc27ffe9'], 'fc27ffe9': []})
        self.assertEqual(heads, {'A': '49049a55', 'B': 'fc27ffe9'})
        # previous previous previous head A
        self.assertEqual(runs['2ca5a9eb']['params'], {})
        self.assertEqual(runs['2ca5a9eb']['description'], "")
        self.assertEqual(runs['2ca5a9eb']['alias'], "")
        # previous previous head A
        self.assertEqual(runs['20c9a09f']['params'], {'a1': 1})
        self.assertEqual(runs['20c9a09f']['description'], "a1-desc")
        self.assertEqual(runs['20c9a09f']['alias'], "a1-alias")
        # previous head A
        self.assertEqual(runs['5ed00be8']['params'], {'a2': 2})
        self.assertEqual(runs['5ed00be8']['description'], "a2-desc")
        self.assertEqual(runs['5ed00be8']['alias'], "a2-alias")
        # current head A
        self.assertEqual(runs['49049a55']['params'], {'a2': 2})
        self.assertEqual(runs['49049a55']['description'], "a2-desc")
        self.assertEqual(runs['49049a55']['alias'], "a2-alias")
        # previous head B
        self.assertEqual(runs['4a60cce4']['params'], {'b1': 1})
        self.assertEqual(runs['4a60cce4']['description'], "b1-desc")
        self.assertEqual(runs['4a60cce4']['alias'], "b1-alias")
        # current head B
        self.assertEqual(runs['fc27ffe9']['params'], {'b1': 1})
        self.assertEqual(runs['fc27ffe9']['description'], "b1-desc")
        self.assertEqual(runs['fc27ffe9']['alias'], "b1-alias")

        """
        Group: GroupA
        └─ 2ca5a9eb params=∅
           └─ 20c9a09f (a1-alias) params=a1
              └─ 5ed00be8 (a2-alias) params=a2
                 ├─ ● A (a2-alias) params=a2
                 └─ 4a60cce4 (b1-alias) params=b1
                    └─ ● B (b1-alias) params=b1
        """

        # create headless snapshot from another run with params
        rc, out, err = self.run_sprout("create --from-run 4a60cce4 --params 'other 1' --alias other-alias --description other-desc")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': ['20c9a09f'], '20c9a09f': ['5ed00be8'], '5ed00be8': ['49049a55', '4a60cce4'], '49049a55': [], '4a60cce4': ['fc27ffe9', 'ce6cdcbc'], 'fc27ffe9': [], 'ce6cdcbc': []})
        self.assertEqual(heads, {'A': '49049a55', 'B': 'fc27ffe9'})
        # previous previous previous head A
        self.assertEqual(runs['2ca5a9eb']['params'], {})
        self.assertEqual(runs['2ca5a9eb']['description'], "")
        self.assertEqual(runs['2ca5a9eb']['alias'], "")
        # previous previous head A
        self.assertEqual(runs['20c9a09f']['params'], {'a1': 1})
        self.assertEqual(runs['20c9a09f']['description'], "a1-desc")
        self.assertEqual(runs['20c9a09f']['alias'], "a1-alias")
        # previous head A
        self.assertEqual(runs['5ed00be8']['params'], {'a2': 2})
        self.assertEqual(runs['5ed00be8']['description'], "a2-desc")
        self.assertEqual(runs['5ed00be8']['alias'], "a2-alias")
        # current head A
        self.assertEqual(runs['49049a55']['params'], {'a2': 2})
        self.assertEqual(runs['49049a55']['description'], "a2-desc")
        self.assertEqual(runs['49049a55']['alias'], "a2-alias")
        # previous head B
        self.assertEqual(runs['4a60cce4']['params'], {'b1': 1})
        self.assertEqual(runs['4a60cce4']['description'], "b1-desc")
        self.assertEqual(runs['4a60cce4']['alias'], "b1-alias")
        # current head B
        self.assertEqual(runs['fc27ffe9']['params'], {'b1': 1})
        self.assertEqual(runs['fc27ffe9']['description'], "b1-desc")
        self.assertEqual(runs['fc27ffe9']['alias'], "b1-alias")
        # new state
        self.assertEqual(runs['ce6cdcbc']['params'], {'other': 1})
        self.assertEqual(runs['ce6cdcbc']['description'], "other-desc")
        self.assertEqual(runs['ce6cdcbc']['alias'], "other-alias")

        """
        Group: GroupA
        └─ 2ca5a9eb params=∅
           └─ 20c9a09f (a1-alias) params=a1
              └─ 5ed00be8 (a2-alias) params=a2
                 ├─ ● A (a2-alias) params=a2
                 └─ 4a60cce4 (b1-alias) params=b1
                    ├─ ● B (b1-alias) params=b1
                    └─ ce6cdcbc (other-alias) params=other
        """

        # create headless snapshot from a run without params expecting inheritance
        rc, out, err = self.run_sprout("create --from-run ce6cdcbc")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': ['20c9a09f'], '20c9a09f': ['5ed00be8'], '5ed00be8': ['49049a55', '4a60cce4'], '49049a55': [], '4a60cce4': ['fc27ffe9', 'ce6cdcbc'], 'ce6cdcbc': ['05b93cfe'], 'fc27ffe9': [], '05b93cfe': []})
        self.assertEqual(heads, {'A': '49049a55', 'B': 'fc27ffe9'})
        # previous previous previous head A
        self.assertEqual(runs['2ca5a9eb']['params'], {})
        self.assertEqual(runs['2ca5a9eb']['description'], "")
        self.assertEqual(runs['2ca5a9eb']['alias'], "")
        # previous previous head A
        self.assertEqual(runs['20c9a09f']['params'], {'a1': 1})
        self.assertEqual(runs['20c9a09f']['description'], "a1-desc")
        self.assertEqual(runs['20c9a09f']['alias'], "a1-alias")
        # previous head A
        self.assertEqual(runs['5ed00be8']['params'], {'a2': 2})
        self.assertEqual(runs['5ed00be8']['description'], "a2-desc")
        self.assertEqual(runs['5ed00be8']['alias'], "a2-alias")
        # current head A
        self.assertEqual(runs['49049a55']['params'], {'a2': 2})
        self.assertEqual(runs['49049a55']['description'], "a2-desc")
        self.assertEqual(runs['49049a55']['alias'], "a2-alias")
        # previous head B
        self.assertEqual(runs['4a60cce4']['params'], {'b1': 1})
        self.assertEqual(runs['4a60cce4']['description'], "b1-desc")
        self.assertEqual(runs['4a60cce4']['alias'], "b1-alias")
        # current head B
        self.assertEqual(runs['fc27ffe9']['params'], {'b1': 1})
        self.assertEqual(runs['fc27ffe9']['description'], "b1-desc")
        self.assertEqual(runs['fc27ffe9']['alias'], "b1-alias")
        # ce6cdcbc state
        self.assertEqual(runs['ce6cdcbc']['params'], {'other': 1})
        self.assertEqual(runs['ce6cdcbc']['description'], "other-desc")
        self.assertEqual(runs['ce6cdcbc']['alias'], "other-alias")
        # new state, expect params inherited from ce6cdcbc
        self.assertEqual(runs['05b93cfe']['params'], {'other': 1})
        self.assertEqual(runs['05b93cfe']['description'], "other-desc")
        self.assertEqual(runs['05b93cfe']['alias'], "other-alias")

        """
        Group: GroupA
        └─ 2ca5a9eb params=∅
           └─ 20c9a09f (a1-alias) params=a1
              └─ 5ed00be8 (a2-alias) params=a2
                 ├─ ● A (a2-alias) params=a2
                 └─ 4a60cce4 (b1-alias) params=b1
                    ├─ ● B (b1-alias) params=b1
                    └─ ce6cdcbc (other-alias) params=other
                       └─ 05b93cfe (other-alias) params=other
        """

        if False:
            rc, out, err = self.run_sprout("tree")
            print(out)
            runs, heads, tree = self.sprout.get_tree()
            print(tree)
            print()
            print(heads)


    def test_rename(self):
        # create group
        rc, out, err = self.run_sprout("create GroupA")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': []})
        self.assertEqual(heads, {})

        # create another run with a head
        rc, out, err = self.run_sprout("create GroupA --head A")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': [], '20c9a09f': []})
        self.assertEqual(heads, {'A': '20c9a09f'})

        # rename A -> B
        rc, out, err = self.run_sprout("rename A B")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': [], '20c9a09f': []})
        self.assertEqual(heads, {'B': '20c9a09f'})

        # rename NONEXIST -> B
        rc, out, err = self.run_sprout("rename NONEXIST B")
        self.assertEqual(rc, 2, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': [], '20c9a09f': []})
        self.assertEqual(heads, {'B': '20c9a09f'})

        # rename B -> B
        rc, out, err = self.run_sprout("rename B B")
        self.assertEqual(rc, 2, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        self.assertEqual(tree, {'2ca5a9eb': [], '20c9a09f': []})
        self.assertEqual(heads, {'B': '20c9a09f'})


    def test_clone(self):
        # build a small tree: GroupA with two active heads A and B
        rc, out, err = self.run_sprout("create GroupA --head A --params 'lr 0.01' --alias base --description base-desc")
        self.assertEqual(rc, 0, msg=err)

        rc, out, err = self.run_cmd(f"dd if=/dev/random of={self.tmpdir}/active/A/model.bin bs=1K count=64 2>/dev/null")
        self.assertEqual(rc, 0, msg=err)
        rc, out, err = self.run_cmd(f"md5sum {self.tmpdir}/active/A/model.bin > {self.tmpdir}/active/A/md5sum.txt")
        self.assertEqual(rc, 0, msg=err)
        rc, md5sum_A, err = self.run_cmd(f"cat {self.tmpdir}/active/A/md5sum.txt")
        self.assertEqual(rc, 0, msg=err)

        runs0, heads0, _ = self.sprout.get_tree()
        run_A = heads0['A']

        # --- clone into a new independent root (new group) ---
        rc, out, err = self.run_sprout("clone GroupB --from-head A --head B")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        run_B = heads['B']

        # B is a new root (no parent)
        self.assertIsNone(runs[run_B]['parent'])
        self.assertEqual(runs[run_B]['group'], 'GroupB')
        # metadata inherited from A
        self.assertEqual(runs[run_B]['params'], {'lr': 0.01})
        self.assertEqual(runs[run_B]['alias'], 'base')
        self.assertEqual(runs[run_B]['description'], 'base-desc')
        # source A is untouched (no snapshot inserted above it)
        self.assertEqual(heads['A'], run_A)
        self.assertIsNone(runs[run_A]['parent'])
        # data copied correctly
        rc, md5sum_B, err = self.run_cmd(f"cat {self.tmpdir}/active/B/md5sum.txt")
        self.assertEqual(rc, 0, msg=err)
        self.assertEqual(md5sum_A, md5sum_B)

        # --- clone as leaf-child of run_A (graft into GroupA tree) ---
        rc, out, err = self.run_sprout(f"clone --from-head B --parent-run {run_A} --head C")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, tree = self.sprout.get_tree()
        run_C = heads['C']

        # C is a child of run_A
        self.assertEqual(runs[run_C]['parent'], run_A)
        self.assertEqual(runs[run_C]['group'], 'GroupA')
        # still no snapshot inserted above A
        self.assertEqual(heads['A'], run_A)
        self.assertIsNone(runs[run_A]['parent'])
        self.assertIn(run_C, tree[run_A])
        # data correct
        rc, md5sum_C, err = self.run_cmd(f"cat {self.tmpdir}/active/C/md5sum.txt")
        self.assertEqual(rc, 0, msg=err)
        self.assertEqual(md5sum_A, md5sum_C)

        # --- clone from persisted (borg-only) run ---
        rc, out, err = self.run_sprout("persist B")
        self.assertEqual(rc, 0, msg=err)
        self.assertNotIn('B', self.sprout._load_meta()['heads'])

        rc, out, err = self.run_sprout(f"clone GroupC --from-run {run_B} --head D")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, _ = self.sprout.get_tree()
        run_D = heads['D']
        self.assertIsNone(runs[run_D]['parent'])
        self.assertEqual(runs[run_D]['group'], 'GroupC')
        rc, md5sum_D, err = self.run_cmd(f"cat {self.tmpdir}/active/D/md5sum.txt")
        self.assertEqual(rc, 0, msg=err)
        self.assertEqual(md5sum_A, md5sum_D)

        # --- metadata override via --params/--alias/--description ---
        rc, out, err = self.run_sprout(f"clone GroupD --from-head A --params 'lr 0.1' --alias override --description new-desc --head E")
        self.assertEqual(rc, 0, msg=err)

        runs, heads, _ = self.sprout.get_tree()
        run_E = heads['E']
        self.assertEqual(runs[run_E]['params'], {'lr': 0.1})
        self.assertEqual(runs[run_E]['alias'], 'override')
        self.assertEqual(runs[run_E]['description'], 'new-desc')

        # --- error cases ---
        rc, out, err = self.run_sprout("clone --from-head A --head A")
        self.assertEqual(rc, 2, msg=err)  # head A already exists

        rc, out, err = self.run_sprout("clone --from-head NoSuch --head X")
        self.assertEqual(rc, 2, msg=err)  # source head not found

        rc, out, err = self.run_sprout(f"clone --from-head A --parent-run deadbeef --head X")
        self.assertEqual(rc, 2, msg=err)  # parent run not found

        rc, out, err = self.run_sprout(f"clone GroupX --from-head A --parent-run {run_A} --head X")
        self.assertEqual(rc, 2, msg=err)  # group + parent-run conflict

        rc, out, err = self.run_sprout(f"clone --from-head A --head X")
        self.assertEqual(rc, 2, msg=err)  # neither group nor parent given


    def test_rewind(self):
        # create head A with a file
        rc, out, err = self.run_sprout("create GroupA --head A")
        self.assertEqual(rc, 0, msg=err)

        rc, out, err = self.run_cmd(f"dd if=/dev/random of={self.tmpdir}/active/A/model.bin bs=1K count=64 2>/dev/null")
        self.assertEqual(rc, 0, msg=err)
        rc, orig_md5, err = self.run_cmd(f"md5sum {self.tmpdir}/active/A/model.bin")
        self.assertEqual(rc, 0, msg=err)

        runs0, heads0, _ = self.sprout.get_tree()
        run_A = heads0['A']

        # create head B from A (snapshots A, B starts from that snapshot)
        rc, out, err = self.run_sprout("create --head B --from-head A")
        self.assertEqual(rc, 0, msg=err)

        runs1, heads1, _ = self.sprout.get_tree()
        run_B = heads1['B']
        parent_B = runs1[run_B]['parent']

        # modify B's file to simulate training progress
        rc, out, err = self.run_cmd(f"dd if=/dev/random of={self.tmpdir}/active/B/model.bin bs=1K count=64 2>/dev/null")
        self.assertEqual(rc, 0, msg=err)
        rc, new_md5, err = self.run_cmd(f"md5sum {self.tmpdir}/active/B/model.bin")
        self.assertEqual(rc, 0, msg=err)
        self.assertNotEqual(orig_md5.split()[0], new_md5.split()[0])

        # simulate training modifying meta fields on B
        self.sprout.edit(head='B', custom_dict={'best/frames': 1000, 'success_rate': 0.9},
                         custom_update=True)
        self.sprout.edit(head='B', params_str='--lr 0.001', alias_str='tuned',
                         description_str='after tuning')

        runs_before, _, _ = self.sprout.get_tree()
        self.assertIn('best/frames', runs_before[run_B].get('custom', {}))

        # rewind B back to its parent state
        rc, out, err = self.run_sprout("rewind B")
        self.assertEqual(rc, 0, msg=err)
        self.assertIn(parent_B, out)

        # metadata unchanged: B still points to run_B, parent is still parent_B
        runs2, heads2, _ = self.sprout.get_tree()
        self.assertEqual(heads2['B'], run_B)
        self.assertEqual(runs2[run_B]['parent'], parent_B)

        # all mutable fields reset to parent's state
        for field in ('custom', 'params', 'description', 'alias'):
            self.assertEqual(runs2[run_B].get(field), runs2[parent_B].get(field))

        # file content restored to original
        rc, rewound_md5, err = self.run_cmd(f"md5sum {self.tmpdir}/active/B/model.bin")
        self.assertEqual(rc, 0, msg=err)
        self.assertEqual(orig_md5.split()[0], rewound_md5.split()[0])

        # rewind a head with no parent fails (C is a fresh root head)
        rc, out, err = self.run_sprout("create GroupA --head C")
        self.assertEqual(rc, 0, msg=err)
        rc, out, err = self.run_sprout("rewind C")
        self.assertEqual(rc, 2, msg=err)

        # rewind a nonexistent head fails
        rc, out, err = self.run_sprout("rewind NONEXIST")
        self.assertEqual(rc, 2, msg=err)

    def test_rewind_persist(self):
        # create root head A with a file
        rc, out, err = self.run_sprout("create GroupA --head A")
        self.assertEqual(rc, 0, msg=err)

        rc, out, err = self.run_cmd(f"dd if=/dev/random of={self.tmpdir}/active/A/model.bin bs=1K count=64 2>/dev/null")
        self.assertEqual(rc, 0, msg=err)
        rc, orig_md5, err = self.run_cmd(f"md5sum {self.tmpdir}/active/A/model.bin")
        self.assertEqual(rc, 0, msg=err)

        # create head B from A (snapshots A, B starts from that snapshot)
        rc, out, err = self.run_sprout("create --head B --from-head A")
        self.assertEqual(rc, 0, msg=err)

        runs0, heads0, _ = self.sprout.get_tree()
        run_B = heads0['B']
        parent_B = runs0[run_B]['parent']

        # modify B to simulate training progress
        rc, out, err = self.run_cmd(f"dd if=/dev/random of={self.tmpdir}/active/B/model.bin bs=1K count=64 2>/dev/null")
        self.assertEqual(rc, 0, msg=err)
        rc, trained_md5, err = self.run_cmd(f"md5sum {self.tmpdir}/active/B/model.bin")
        self.assertEqual(rc, 0, msg=err)
        self.assertNotEqual(orig_md5.split()[0], trained_md5.split()[0])

        # rewind B with --persist: current run_B must be archived, B gets a new run
        rc, out, err = self.run_sprout("rewind B --persist")
        self.assertEqual(rc, 0, msg=err)

        runs1, heads1, _ = self.sprout.get_tree()
        new_run_B = heads1['B']

        # head B now points to a different run
        self.assertNotEqual(new_run_B, run_B)

        # old run_B is still in the tree (archived as a permanent branch)
        self.assertIn(run_B, runs1)

        # both old run_B and new run_B share the same parent
        self.assertEqual(runs1[run_B]['parent'], parent_B)
        self.assertEqual(runs1[new_run_B]['parent'], parent_B)

        # new run inherits parent's metadata
        for field in ('params', 'description', 'alias', 'custom'):
            self.assertEqual(runs1[new_run_B].get(field), runs1[parent_B].get(field))

        # file content restored to parent's state (original A content)
        rc, rewound_md5, err = self.run_cmd(f"md5sum {self.tmpdir}/active/B/model.bin")
        self.assertEqual(rc, 0, msg=err)
        self.assertEqual(orig_md5.split()[0], rewound_md5.split()[0])

        # rewind --persist on a head with no parent fails
        rc, out, err = self.run_sprout("create GroupA --head C")
        self.assertEqual(rc, 0, msg=err)
        rc, out, err = self.run_sprout("rewind C --persist")
        self.assertEqual(rc, 2, msg=err)

    def test_switch(self):
        # create one persisted run and one active head in the same group
        rc, out, err = self.run_sprout("create GroupA")
        self.assertEqual(rc, 0, msg=err)
        runs0, _, _ = self.sprout.get_tree()
        run_persisted = list(runs0.keys())[0]

        rc, out, err = self.run_sprout("create GroupA --head A")
        self.assertEqual(rc, 0, msg=err)
        runs1, heads1, _ = self.sprout.get_tree()
        run_a = heads1['A']

        # error: target run does not exist
        rc, _, err = self.run_sprout("switch A deadbeef")
        self.assertEqual(rc, 2)
        self.assertIn("not found", err)

        # create another head B so we can test switching to an active run
        rc, out, err = self.run_sprout("create GroupA --head B")
        self.assertEqual(rc, 0, msg=err)
        runs2, heads2, _ = self.sprout.get_tree()
        run_b = heads2['B']

        # error: target run already has a head
        rc, _, err = self.run_sprout(f"switch A {run_b}")
        self.assertEqual(rc, 2)
        self.assertIn("already has head", err)

        # basic switch to a persistent run: head A now points to a NEW run, child of run_persisted
        rc, out, err = self.run_sprout(f"switch A {run_persisted}")
        self.assertEqual(rc, 0, msg=err)

        runs4, heads4, _ = self.sprout.get_tree()
        run_a_new = heads4['A']
        self.assertNotEqual(run_a_new, run_persisted)
        self.assertEqual(runs4[run_a_new]['parent'], run_persisted)
        self.assertIn(run_a, runs4) # run_a is still in the tree
        self.assertTrue(os.path.isdir(os.path.join(self.tmpdir, 'active', 'A')))

        # switch --persist: write a sentinel, switch away, verify it was saved
        rc, out, err = self.run_sprout("create GroupA --head C")
        self.assertEqual(rc, 0, msg=err)
        runs5, heads5, _ = self.sprout.get_tree()
        run_c = heads5['C']

        sentinel = os.path.join(self.tmpdir, 'active', 'C', 'sentinel.txt')
        with open(sentinel, 'w') as f:
            f.write('persist_me')

        # Switch C to run_persisted (persistent) while persisting current run_c
        rc, out, err = self.run_sprout(f"switch C {run_persisted} --persist")
        self.assertEqual(rc, 0, msg=err)
        runs6, heads6, _ = self.sprout.get_tree()
        run_c_new = heads6['C']
        self.assertEqual(runs6[run_c_new]['parent'], run_persisted)
        self.assertTrue(os.path.isdir(os.path.join(self.tmpdir, 'active', 'C')))
        self.assertNotIn(run_c, heads6.values())  # old run_c was archived, no longer active

        # switch C back to run_c (persistent): this extracts run_c and creates a NEW run_c_child
        rc, out, err = self.run_sprout(f"switch C {run_c}")
        self.assertEqual(rc, 0, msg=err)
        runs7, heads7, _ = self.sprout.get_tree()
        run_c_newest = heads7['C']
        self.assertNotEqual(run_c_newest, run_c)
        self.assertEqual(runs7[run_c_newest]['parent'], run_c)

        restored = os.path.join(self.tmpdir, 'active', 'C', 'sentinel.txt')
        self.assertTrue(os.path.exists(restored))
        with open(restored) as f:
            self.assertEqual(f.read(), 'persist_me')

        # repeat switch without persist should not grow the tree
        runs_before, _, _ = self.sprout.get_tree()
        num_runs_before = len(runs_before)

        # Switch C to run_persisted twice more
        rc, out, err = self.run_sprout(f"switch C {run_persisted}")
        self.assertEqual(rc, 0, msg=err)
        rc, out, err = self.run_sprout(f"switch C {run_persisted}")
        self.assertEqual(rc, 0, msg=err)

        runs_after, _, _ = self.sprout.get_tree()
        # The number of runs should only increase by 1 compared to runs_before,
        # because the first switch created a new run and deleted the previous C leaf,
        # and the second switch created a new run and deleted the previous one.
        # Actually it shouldn't grow at all across the two switches?
        # Wait, from runs_before to the first switch: +1 new run, -1 deleted run = 0 net change
        # Second switch: +1 new run, -1 deleted run = 0 net change.
        self.assertEqual(len(runs_after), num_runs_before)

    def test_ancestor_syntax(self):
        # Build a 4-run chain via snapshots: r0 <- r1 <- r2 <- r3, head A -> r3.
        # Each "create --from-head A" snapshots the current active run and
        # advances head A to a freshly created child.
        rc, out, err = self.run_sprout("create GroupA --head A")
        self.assertEqual(rc, 0, msg=err)
        _, heads, _ = self.sprout.get_tree()
        r0 = heads['A']

        for _ in range(3):
            rc, out, err = self.run_sprout("create --from-head A")
            self.assertEqual(rc, 0, msg=err)

        _, heads, _ = self.sprout.get_tree()
        r3 = heads['A']
        runs, _, _ = self.sprout.get_tree()
        r2 = runs[r3]['parent']
        r1 = runs[r2]['parent']
        # r0 is the root: r0 <- r1 <- r2 <- r3

        def get(run=None, head=None):
            _, rid = self.sprout.get_run(run=run, head=head)
            return rid

        # --head addressing
        self.assertEqual(get(head="A"),    r3)
        self.assertEqual(get(head="A^"),   r2)
        self.assertEqual(get(head="A^^"),  r1)
        self.assertEqual(get(head="A^^^"), r0)
        self.assertEqual(get(head="A~1"),  r2)
        self.assertEqual(get(head="A~3"),  r0)

        # --run addressing
        self.assertEqual(get(run=r3),       r3)
        self.assertEqual(get(run=r3+"^"),   r2)
        self.assertEqual(get(run=r3+"^^"),  r1)
        self.assertEqual(get(run=r3+"~3"),  r0)

        # past root raises
        with self.assertRaises(SproutError):
            get(head="A~4")


# In order to test sprout run:
#
# ./sprout.py test
#
#   or
#
# ./sprout.py test SproutCLITests.<testname>
#
if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        unittest.main(argv=sys.argv[:1] + sys.argv[2:])
    else:
        sys.exit(main(root_params=RootParams.DIFF_TO_DEFAULTS))
