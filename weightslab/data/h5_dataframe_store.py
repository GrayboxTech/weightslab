import os
import re
import json
import time
import logging
import threading
import hashlib
import shutil
import warnings
import pandas as pd
import numpy as np

from pathlib import Path
from typing import Iterable, Optional, Union

from weightslab.data.sample_stats import SampleStats
from weightslab.data.h5_recovery import is_file_corruption_error, quarantine_file, unopenable_reason


logger = logging.getLogger(__name__) # Initialize logger

# WL signal columns use dotted names (e.g. "signals.defaults.brightness"), which
# PyTables flags with NaturalNameWarning because they aren't valid Python
# identifiers for attribute-style access. We only ever read columns by key /
# getattr, never via natural naming, so the warning is pure noise here — silence
# this one category (best-effort: PyTables may be absent if HDF persistence is off).
try:
    from tables import NaturalNameWarning
    warnings.filterwarnings("ignore", category=NaturalNameWarning)
except Exception:
    pass


def _align_col_dtype_for_assign(existing: pd.DataFrame, source: pd.DataFrame, col: str) -> None:
    """Upcast ``existing[col]`` to object before a partial ``.loc`` assignment when
    the source column holds object data (numpy arrays, stringified masks) or bool
    flags that don't fit the target's dtype.

    pandas >= 2.1 raises a FutureWarning (a future hard error) when a partial
    ``.loc`` assignment would change a column's dtype — e.g. assigning object or
    bool values into a column that was just initialized as float64 via ``np.nan``.
    Upcasting the target column to object first makes the assignment dtype-stable.
    Compatible numeric assignments (e.g. int into float) are left untouched.
    Best-effort: dtype alignment must never break a merge.
    """
    try:
        src_kind = source[col].dtype.kind # 'O' object, 'b' bool, 'i'/'u'/'f' numeric
        tgt_dtype = existing[col].dtype
        if src_kind in ("O", "b") and tgt_dtype != object and tgt_dtype.kind != src_kind:
            existing[col] = existing[col].astype(object)
    except Exception:
        pass


class _InterProcessFileLock:
    """Lightweight cross-platform file lock.

    Uses `msvcrt` on Windows and `fcntl` on POSIX. Intended to guard H5 writes
    across multiple trainer workers within the same machine to reduce the
    chance of corrupted stores.
    """

    def __init__(self, lock_path: Union[str, Path], timeout: float = 10.0, poll_interval: float = 0.1):
        self.lock_path = Path(lock_path)
        self.timeout = timeout
        self.poll_interval = poll_interval
        self._fh = None

    def __enter__(self):
        start = time.time()
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.lock_path, "a+")

        if os.name == "nt":
            import msvcrt

            def _try_lock():
                try:
                    msvcrt.locking(self._fh.fileno(), msvcrt.LK_NBLCK, 1)
                    return True
                except OSError:
                    return False

            def _unlock():
                try:
                    msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass

        else:
            import fcntl

            def _try_lock():
                try:
                    fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return True
                except OSError:
                    return False

            def _unlock():
                try:
                    fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass

        self._unlock = _unlock # type: ignore[attr-defined]

        while True:
            if _try_lock():
                return self
            if time.time() - start > self.timeout:
                raise TimeoutError(f"Could not acquire lock on {self.lock_path} within {self.timeout}s")
            time.sleep(self.poll_interval)

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            if hasattr(self, "_unlock"):
                self._unlock() # type: ignore[attr-defined]
        finally:
            if self._fh:
                try:
                    self._fh.close()
                except Exception:
                    pass
                self._fh = None


class H5DataFrameStore:
    """Shared H5-backed DataFrame store for sample statistics.

    - Supports concurrent readers/writers guarded by an inter-process file lock.
    - Handles both single-level (sample_id) and multi-level (sample_id, annotation_id) indices
      for single-instance and multi-instance dataframes respectively.
    - Keeps a stable schema by always tagging rows with `origin`.
    - Provides small helpers for slice-based reads used by the DataService.
    - Automatically optimizes categorical dtype for tag columns (tag:xxx pattern) and
      boolean columns (discarded) for ~90% memory savings on repetitive categorical data.

    Multi-Instance Support:
    - Dataframes with (sample_id, annotation_id) multi-index are preserved through write/read cycles.
    - Both index levels are restored as columns on read for downstream processing.

    Categorical Tags:
    - Columns starting with 'tag:' or 'TAG:' are automatically detected and converted to
      categorical dtype for memory efficiency.
    - Supports string tags (auto-detected from unique values) and boolean tags.
    - The 'discarded' column is also optimized as categorical if present.

    TODO (GP): Refactor both h5 functions into common utility module first.
    """

    # HDF key holding the categorical tag registry (kept distinct from the
    # per-origin "stats_<origin>" keys so load_all never picks it up as data).
    _TAG_REGISTRY_KEY = "/tag_registry"

    def __init__(self, path: Union[str, Path], key_prefix: str = "stats", lock_timeout: float = 10.0, poll_interval: float = 0.1):
        self._path = Path(path)
        self._key_prefix = key_prefix
        self._local_lock = threading.RLock()
        self._lock_path = self._path.with_suffix(self._path.suffix + ".lock")
        self._lock_timeout = lock_timeout
        self._poll_interval = poll_interval
        # In-memory copy of {tag_name: [categories]} so upsert can apply the full
        # category set without re-reading the file (which would re-enter the lock).
        self._tag_registry: dict = {}
        # Set when an unopenable data.h5 was moved aside (see quarantine_if_unopenable);
        # needs_full_rewrite asks the manager to rewrite every row into the fresh file.
        self.quarantined_path: Optional[Path] = None
        self.needs_full_rewrite = False

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _key(self, origin: str) -> str:
        origin = origin or "unknown"
        return f"/{self._key_prefix}_{origin}"

    def _extract_tag_columns(self, df: pd.DataFrame) -> dict:
        """Extract columns matching tag:xxx pattern and return mapping of column -> possible categories.

        Tags are columns that start with 'tag:' prefix. Automatically detects string and boolean tags.
        Stores metadata about categorical tags for memory optimization.

        Returns:
            Dict mapping tag column names to their categories (or None for auto-detect)
        """
        tag_cols = {}
        for col in df.columns:
            if str(col).startswith('tag:') or str(col).startswith('TAG:'):
                # Detect tag type from data
                non_null = df[col].dropna()
                if non_null.empty:
                    tag_cols[col] = None # Auto-detect if all null
                elif all(isinstance(v, bool) for v in non_null):
                    tag_cols[col] = [True, False] # Boolean tag
                else:
                    # String tag: use unique values as categories
                    tag_cols[col] = non_null.unique().tolist()
        return tag_cols

    # ------------------------------------------------------------------
    # Categorical tag registry persistence
    # ------------------------------------------------------------------
    def save_tag_registry(self, registry: dict) -> None:
        """Persist the categorical tag registry ({tag_name: [categories]}) to H5.

        Stored as a single JSON blob under a dedicated key so it survives the
        write/read cycle independently of which category values happen to be
        present in the data. Also updates the in-memory copy used by upsert().
        """
        self._tag_registry = {str(k): [str(c) for c in (v or [])] for k, v in (registry or {}).items()}
        if not registry:
            return
        self._ensure_parent()
        payload = json.dumps(self._tag_registry)
        # Windows can transiently deny reopening a file another handle (this
        # process's own backup copy, antivirus scanning, etc.) just released
        # a moment ago -- a couple of retries rides out that window without
        # giving up on a save that would otherwise succeed a beat later.
        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            try:
                with self._local_lock:
                    with _InterProcessFileLock(self._lock_path, timeout=self._lock_timeout, poll_interval=self._poll_interval):
                        with pd.HDFStore(str(self._path), mode="a") as store:
                            if self._TAG_REGISTRY_KEY in store:
                                store.remove(self._TAG_REGISTRY_KEY)
                            store.put(self._TAG_REGISTRY_KEY, pd.DataFrame({"registry": [payload]}), format="table")
                            store.flush()
                return
            except Exception as e:
                if attempt == max_attempts:
                    logger.debug(f"[H5DataFrameStore] Failed to save tag registry after {max_attempts} attempts: {e}")
                else:
                    time.sleep(self._poll_interval * attempt)

    def load_tag_registry(self) -> dict:
        """Load the categorical tag registry from H5 into memory and return it."""
        if not self._path.exists():
            return {}
        try:
            with self._local_lock:
                with _InterProcessFileLock(self._lock_path, timeout=self._lock_timeout, poll_interval=self._poll_interval):
                    with pd.HDFStore(str(self._path), mode="r") as store:
                        if self._TAG_REGISTRY_KEY not in store:
                            return {}
                        frame = store.select(self._TAG_REGISTRY_KEY)
            if frame is None or frame.empty:
                return {}
            reg = json.loads(frame["registry"].iloc[0])
            self._tag_registry = {str(k): [str(c) for c in (v or [])] for k, v in reg.items()}
            return dict(self._tag_registry)
        except Exception as e:
            logger.debug(f"[H5DataFrameStore] Failed to load tag registry: {e}")
            return {}

    def _apply_registry_categories(self, df: pd.DataFrame) -> pd.DataFrame:
        """Coerce registered categorical tag columns to Categorical with their
        FULL allowed category set, so categories absent from the data still
        persist through the HDF write (PyTables stores the category list).
        """
        if not self._tag_registry:
            return df
        for tag_name, categories in self._tag_registry.items():
            col = f"{SampleStats.Ex.TAG.value}:{tag_name}"
            if col not in df.columns or not categories:
                continue
            try:
                if isinstance(df[col].dtype, pd.CategoricalDtype):
                    missing = [c for c in categories if c not in df[col].cat.categories]
                    if missing:
                        df[col] = df[col].cat.add_categories(missing)
                else:
                    df[col] = pd.Categorical(df[col], categories=categories)
            except Exception as e:
                logger.debug(f"[H5DataFrameStore] Failed to apply registry categories to {col}: {e}")
        return df

    def _decategorize_for_storage(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert any Categorical columns to plain STRING before HDF write.

        pandas' HDF `table` reader raises "operands could not be broadcast
        together" when reading back a categorical column that contains NaN
        (code == -1) — which happens for tag/discarded columns that are NaN on
        instance rows. We store the string form (NaN → "nan", restored on read)
        so PyTables serializes cleanly and the buggy categorical read path is
        never hit. Categorical dtype / bools / NaN are reconstructed in memory
        on read (_normalize_for_read).
        """
        cat_cols = [c for c in df.columns if isinstance(df[c].dtype, pd.CategoricalDtype)]
        for col in cat_cols:
            df[col] = df[col].astype(str)
        return df

    def _optimize_categorical_tags(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert tag columns to categorical dtype for memory efficiency.

        Only converts columns starting with 'tag:' or 'TAG:' prefix.
        Also converts 'discarded' column if present (common boolean column).
        Registered categorical tags use their full allowed category set so no
        category is lost on round-trip.

        Returns:
            DataFrame with categorical dtypes applied
        """
        # Registered categorical tags first (authoritative full category sets).
        df = self._apply_registry_categories(df)

        tag_cols = self._extract_tag_columns(df)

        for col, categories in tag_cols.items():
            # Already coerced from the registry — don't narrow it back to present values.
            if isinstance(df[col].dtype, pd.CategoricalDtype):
                continue
            try:
                if categories is None:
                    # Auto-detect categories
                    df[col] = df[col].astype('category')
                else:
                    # Use predefined categories
                    df[col] = pd.Categorical(df[col], categories=categories)
            except Exception as e:
                logger.debug(f"[H5DataFrameStore] Failed to convert {col} to categorical: {e}")

        # Also optimize 'discarded' column if present (common boolean)
        if 'discarded' in df.columns:
            try:
                df['discarded'] = df['discarded'].astype('category')
            except Exception:
                pass

        return df

    def _ensure_parent(self):
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def _normalize_for_write(self, df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()

        # Handle multi-index (sample_id, annotation_id) or single-level index.
        # Guard against the case where a level name is already both in the index
        # AND as a column (produced by _normalize_for_read), which causes
        # set_index to raise ValueError: cannot insert X, already exists.
        if isinstance(df.index, pd.MultiIndex):
            # Already multi-indexed — drop any stale shadow columns for the index levels.
            shadow_cols = [n for n in df.index.names if n and n in df.columns]
            if shadow_cols:
                df = df.drop(columns=shadow_cols)
        elif "annotation_id" in df.columns and "sample_id" in df.columns:
            # Convert columns to multi-index if not already
            df = df.set_index(['sample_id', 'annotation_id'])
        elif "sample_id" in df.columns:
            # Single-level: set only sample_id
            df = df.set_index("sample_id")
            if df.index.name is None:
                df.index.name = "sample_id"
        elif df.index.name is None:
            df.index.name = "sample_id"

        # Enforce the (sample_id, annotation_id) invariant: never persist a bare
        # single-level (sample_id) frame. A single-level frame is the canonical
        # per-sample view, so it is promoted to annotation_id == 0. This also
        # migrates legacy single-level data to the multi-index layout on re-write.
        if not isinstance(df.index, pd.MultiIndex):
            df = df.copy()
            df.index = pd.MultiIndex.from_arrays(
                [df.index, [0] * len(df)],
                names=["sample_id", "annotation_id"],
            )

        # Sanitize column names: HDF5 doesn't allow '/' in object names
        df.columns = [str(col).replace('/', '__SLASH__') for col in df.columns]

        # Vectorized normalization: only process columns that actually contain lists/dicts/arrays
        # Replace None with np.nan (vectorized)
        df = df.fillna(np.nan)

        # Serialize only the columns that need it
        def serialize_value(val):
            if not isinstance(val, (list, set, np.ndarray)) and pd.isna(val):
                return np.nan

            if isinstance(val, np.ndarray):
                val = val.item() if val.ndim == 0 else val.tolist()

            if isinstance(val, (list, dict)):
                try:
                    return json.dumps(val)
                except Exception:
                    return str(val)
            elif isinstance(val, (tuple, set)):
                try:
                    return json.dumps(list(val))
                except Exception:
                    return str(val)
            return val

        for col in df.columns:
            df[col] = df[col].apply(serialize_value)

        # Force any remaining object columns to string to prevent PyTables serialization errors with mixed types
        for col in df.select_dtypes(include=['object']).columns:
                df[col] = df[col].astype(str)

        # Optimize categorical tags for memory efficiency
        df = self._optimize_categorical_tags(df)

        return df

    def _normalize_for_read(self, df: pd.DataFrame, origin: str) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()

        # Restore original column names by replacing __SLASH__ token back to '/'
        df.columns = [str(col).replace('__SLASH__', '/') for col in df.columns]

        # Handle multi-index (sample_id, annotation_id) or single-level index
        is_multi = isinstance(df.index, pd.MultiIndex) and df.index.nlevels >= 2
        if is_multi:
            # Multi-index: restore both levels as columns for UI/downstream use
            df["sample_id"] = df.index.get_level_values(0)
            df["annotation_id"] = df.index.get_level_values(1)
        else:
            # Single-level index
            if df.index.name in (None, "uid"):
                df.index.name = "sample_id"
            if not isinstance(df, pd.Series) and "sample_id" not in df.columns:
                df["sample_id"] = df.index
            elif isinstance(df, pd.Series):
                df = df.reset_index().rename(columns={df.name: "sample_id"})

        # Origin is a SAMPLE-level field: keep it only on the sample row (instance_id 0).
        # Instance rows (instance_id >= 1) stay clean — they carry only their own
        # per-instance data (target + signals), matching the in-memory layout.
        # NB: assign the string then null instances via .loc — np.where(bool, str, nan)
        # would coerce to a string array and turn NaN into the literal "nan".
        df["origin"] = origin
        if is_multi:
            df.loc[df.index.get_level_values(1) != 0, "origin"] = np.nan

        # Handle deserialization of nested objects (lists, dicts) stored as JSON strings
        cols_to_deserialize = [col for col in SampleStats.MODEL_INOUT_LIST if col in df.columns]
        if cols_to_deserialize:
            _MISSING = {"nan", "none", "<na>", ""}

            def deserialize_value(val):
                if not isinstance(val, str):
                    return val
                stripped = val.strip()
                if stripped.lower() in _MISSING:
                    return np.nan
                if not (stripped.startswith('[') or stripped.startswith('{')):
                    return val
                try:
                    return json.loads(stripped)
                except json.JSONDecodeError:
                    # Fallback: numpy repr uses spaces as delimiters without commas.
                    # E.g. "[0.1 0.2]" or "[[0.1 0.2]\n [0.3 0.4]]" (rows separated
                    # by "]\n [" or "] [", which the number-gap substitution below
                    # never touches since it requires a digit/dot on both sides).
                    try:
                        normalized = stripped.replace('\n', ' ')
                        normalized = re.sub(r'\]\s+\[', '], [', normalized)
                        normalized = re.sub(
                            r'(?<=[0-9.])\s+(?=[-0-9.\[])',
                            ', ',
                            normalized,
                        )
                        return json.loads(normalized)
                    except Exception:
                        logger.warning(
                            "Could not deserialize legacy non-JSON value in column %r "
                            "(sample stays with the raw string): %.200r", col, stripped
                        )
                        return val

            for col in cols_to_deserialize:
                df[col] = df[col].apply(deserialize_value)

        # Everything was persisted as plain strings (see upsert). Reconstruct the
        # in-memory representation for tag/discarded columns:
        # 1. missing tokens ("nan"/"none"/"") → real NaN
        # 2. boolean columns ("True"/"False") → real bool (bool('False') is truthy,
        # so this MUST run before any bool checks)
        # String categorical tags keep their string values here; their categorical
        # dtype + full category set is restored by _optimize_categorical_tags below.
        _BOOL_TOKENS = {"true": True, "false": False, "1": True, "0": False}
        _MISSING_TOKENS = {"nan", "none", "<na>", "none", ""}
        for col in df.columns:
            name = str(col)
            if not (name == "discarded" or name.startswith("tag:") or name.startswith("TAG:")):
                continue
            s = df[col]
            if s.dtype != object:
                continue
            lowered = s.astype(str).str.strip().str.lower()
            # 1) missing tokens → NaN
            missing_mask = lowered.isin(_MISSING_TOKENS)
            if missing_mask.any():
                s = s.where(~missing_mask, np.nan)
                lowered = s.astype(str).str.strip().str.lower()
            # 2) boolean columns → bool
            non_null = lowered[s.notna()]
            if not non_null.empty and set(non_null.unique()).issubset(set(_BOOL_TOKENS)):
                df[col] = s.where(s.isna(), lowered.map(_BOOL_TOKENS))
            else:
                df[col] = s

        # Restore categorical dtypes for tag columns (registry-aware) in memory.
        self._optimize_categorical_tags(df)

        return df

    def _compute_checksum(self, df: pd.DataFrame) -> str:
        """Compute MD5 checksum of DataFrame for integrity verification."""
        try:
            # Use pickle to handle DataFrames with unhashable types (lists, dicts, arrays)
            import pickle
            data_bytes = pickle.dumps(df, protocol=pickle.HIGHEST_PROTOCOL)
            return hashlib.md5(data_bytes).hexdigest()
        except Exception as e:
            logger.warning(f"[H5DataFrameStore] Failed to compute checksum: {e}")
            return ""

    def _save_checksum(self, store: pd.HDFStore, key: str, checksum: str):
        """Save DataFrame checksum as metadata."""
        try:
            checksum_key = f"{key}/_checksum"
            if checksum_key in store:
                store.remove(checksum_key)
            checksum_df = pd.DataFrame({"checksum": [checksum]})
            store.put(checksum_key, checksum_df)
        except Exception as e:
            logger.warning(f"[H5DataFrameStore] Failed to save checksum: {e}")

    def _verify_checksum(self, store: pd.HDFStore, key: str, expected_checksum: str) -> bool:
        """Verify DataFrame checksum for integrity."""
        try:
            checksum_key = f"{key}/_checksum"
            if checksum_key not in store:
                return True # No checksum to verify
            checksum_df = store.get(checksum_key)
            stored_checksum = checksum_df["checksum"].iloc[0]
            return stored_checksum == expected_checksum
        except Exception as e:
            logger.warning(f"[H5DataFrameStore] Failed to verify checksum: {e}")
            return False

    def _create_backup(self) -> Optional[Path]:
        """Create backup of H5 file before write. Returns backup path on success."""
        if not self._path.exists():
            return None
        try:
            self._ensure_parent()
            backup_path = self._path.with_suffix(".h5.backup")
            shutil.copy2(self._path, backup_path)
            logger.debug(f"[H5DataFrameStore] Created backup at {backup_path}")
            return backup_path
        except Exception as e:
            logger.warning(f"[H5DataFrameStore] Failed to create backup: {e}")
            return None

    def _restore_backup(self, backup_path: Path):
        """Restore H5 file from backup on write failure."""
        try:
            if backup_path and backup_path.exists():
                shutil.copy2(backup_path, self._path)
                logger.info(f"[H5DataFrameStore] Restored from backup: {backup_path}")
                return True
        except Exception as e:
            logger.error(f"[H5DataFrameStore] Failed to restore backup: {e}")
        return False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def load(self, origin: str, columns: Optional[Iterable[str]] = None, start: Optional[int] = None, stop: Optional[int] = None, non_blocking: bool = False) -> pd.DataFrame:
        """Load data from H5 store.

        Args:
            non_blocking: If True, use short timeout (0.5s) to avoid blocking training.
                         Returns empty DataFrame if lock timeout occurs.
        """
        if not self._path.exists():
            return pd.DataFrame()

        key = self._key(origin)
        lock_timeout = 0.5 if non_blocking else self._lock_timeout
        with self._local_lock:
            try:
                with _InterProcessFileLock(self._lock_path, timeout=lock_timeout, poll_interval=self._poll_interval):
                    try:
                        with pd.HDFStore(str(self._path), mode="r") as store:
                            if key not in store:
                                return pd.DataFrame()
                            df = store.select(key, start=start, stop=stop, columns=list(columns) if columns else None)
                    except (FileNotFoundError, OSError, KeyError) as exc:
                        if not non_blocking: # Only warn on blocking reads
                            logger.warning(f"[H5DataFrameStore] Failed to load {key} from {self._path}: {exc}")
                        return pd.DataFrame()
            except TimeoutError:
                if non_blocking:
                    logger.debug(f"[H5DataFrameStore] Non-blocking read timeout for {key}")
                    return pd.DataFrame()
                raise

        return self._normalize_for_read(df, origin)

    def list_origins(self) -> list:
        """The origins (splits) stored in this file; [] when it is absent or unreadable."""
        if not self._path.exists():
            return []
        prefix = f"/{self._key_prefix}_"
        with self._local_lock:
            try:
                with _InterProcessFileLock(self._lock_path, timeout=self._lock_timeout, poll_interval=self._poll_interval):
                    with pd.HDFStore(str(self._path), mode="r") as store:
                        return sorted(k[len(prefix):] for k in store.keys() if k.startswith(prefix))
            except Exception as exc:
                logger.warning(f"[H5DataFrameStore] Failed to list origins from {self._path}: {exc}")
                return []

    def load_all(self, origins: Iterable[str] = None, columns: Optional[Iterable[str]] = None, non_blocking: bool = False) -> pd.DataFrame:
        """Load all origins in a single H5 transaction.

        Args:
            non_blocking: If True, use short timeout to avoid blocking training.
        """
        if not self._path.exists():
            return pd.DataFrame()

        lock_timeout = 0.5 if non_blocking else self._lock_timeout
        if origins is None or origins == 'all' or (isinstance(origins, set) and 'all' in origins):
            origins = set()
            with self._local_lock:
                try:
                    with _InterProcessFileLock(self._lock_path, timeout=lock_timeout, poll_interval=self._poll_interval):
                        try:
                            with pd.HDFStore(str(self._path), mode="r") as store:
                                for key in store.keys():
                                    if key.startswith(f"/{self._key_prefix}_"):
                                        origin = key[len(f"/{self._key_prefix}_") :]
                                        origins.add(origin)
                        except (FileNotFoundError, OSError) as exc:
                            if not non_blocking:
                                logger.warning(f"[H5DataFrameStore] Failed to list origins from {self._path}: {exc}")
                            return pd.DataFrame()
                except TimeoutError:
                    if non_blocking:
                        logger.debug(f"[H5DataFrameStore] Non-blocking read timeout for multiple origins")
                        return pd.DataFrame()
                    raise

        origins_list = list({origins} if isinstance(origins, str) else set(origins))
        if not origins_list:
            return pd.DataFrame()

        # Batch load under single lock/transaction with timeout support
        with self._local_lock:
            try:
                with _InterProcessFileLock(self._lock_path, timeout=lock_timeout, poll_interval=self._poll_interval):
                    try:
                        with pd.HDFStore(str(self._path), mode="a") as store:
                            frames = []
                            corrupted_keys = []
                            for origin in origins_list:
                                key = self._key(origin)
                                if key in store:
                                    try:
                                        df = store.select(key, columns=list(columns) if columns else None)
                                        df = self._normalize_for_read(df, origin)
                                        frames.append(df)
                                    except (TypeError, KeyError, AttributeError) as exc:
                                        # Mark corrupted key for removal
                                        logger.warning(f"[H5DataFrameStore] Detected corrupted key {key}: {exc}")
                                        corrupted_keys.append(key)
                                        continue

                            # Remove corrupted keys
                            for key in corrupted_keys:
                                try:
                                    store.remove(key)
                                    logger.info(f"[H5DataFrameStore] Removed corrupted key {key}")
                                except Exception as exc:
                                    logger.warning(f"[H5DataFrameStore] Failed to remove corrupted key {key}: {exc}")

                            if not frames:
                                return pd.DataFrame()

                            return pd.concat(frames, ignore_index=False).sort_index()
                    except (FileNotFoundError, OSError, KeyError) as exc:
                        if not non_blocking:
                            logger.warning(f"[H5DataFrameStore] Failed to load multiple origins from {self._path}: {exc}")
                        return pd.DataFrame()
            except TimeoutError:
                if non_blocking:
                    logger.debug(f"[H5DataFrameStore] Non-blocking read timeout for multiple origins")
                    return pd.DataFrame()
                raise

    def ensure_index(self, origin: str, columns=("sample_id",)) -> bool:
        """Build the on-disk column index deliberately (checkpoint / first query).

        Kept OFF the flush path: rebuilding it per upsert costs 92.7s at 4M rows
        versus 6.9s without, for an index no hot-path read uses.
        """
        key = self._key(origin)
        try:
            with self._local_lock:
                with _InterProcessFileLock(self._lock_path, timeout=self._lock_timeout,
                                           poll_interval=self._poll_interval):
                    with pd.HDFStore(str(self._path), mode="a") as store:
                        if key not in store:
                            return False
                        store.create_table_index(key, columns=list(columns),
                                                 optlevel=6, kind="medium")
            return True
        except Exception as exc:
            logger.warning(f"[H5DataFrameStore] ensure_index({origin}) failed: {exc}")
            return False

    # --- O(change) in-place update ------------------------------------------
    _POSMAP_CACHE: dict = {}

    def _posmap(self, store, key, force=False):
        """(sample_id, annotation_id) -> row position. Rows are registered once
        and never deleted, so positions are stable; built from ONE column (2.9s
        at 4M rows) rather than reading the table."""
        ck = (str(self._path), key)
        if not force and ck in self._POSMAP_CACHE:
            return self._POSMAP_CACHE[ck]
        try:
            sids = store.select_column(key, "sample_id").values
            try:
                aids = store.select_column(key, "annotation_id").values
            except Exception:
                aids = np.zeros(len(sids), dtype="i8")
            # Hoist the normalisation out of the insert loop: the per-row
            # decode/str/int calls interleaved with dict inserts cost 3.6s at 4M
            # rows, against ~1.7s for dict(zip(...)) over pre-normalised lists.
            # One pass that is also the type check: str hits the identity branch,
            # so a mixed-dtype column stays correct without a second full scan.
            sid_list = [s if type(s) is str
                        else (s.decode() if isinstance(s, bytes) else str(s))
                        for s in sids.tolist()]
            m = dict(zip(zip(sid_list, aids.tolist()), range(len(sid_list))))
            self._POSMAP_CACHE[ck] = m
            return m
        except Exception as exc:
            logger.debug(f"[H5DataFrameStore] posmap build failed: {exc}")
            return None

    def _invalidate_posmap(self, key):
        self._POSMAP_CACHE.pop((str(self._path), key), None)

    def _try_inplace(self, store, key, df_norm) -> bool:
        """Overwrite existing rows' values in place. True if fully applied."""
        try:
            import tables as _tables
        except Exception:
            return False
        try:
            node = store._handle.get_node(key)
            tbl = getattr(node, "table", node)
            if not isinstance(tbl, _tables.Table):
                return False
            # An indexed column cannot be modified in place (PyTables raises).
            if any(tbl.cols._f_col(c).is_indexed for c in tbl.colnames):
                return False

            cols = [c for c in df_norm.columns if c in tbl.colnames]
            if len(cols) != len(df_norm.columns):
                return False                      # new column => schema change

            pos = self._posmap(store, key)
            if not pos:
                return False

            idx = df_norm.index
            if isinstance(idx, pd.MultiIndex):
                pairs = [(str(a), int(b)) for a, b in zip(idx.get_level_values(0),
                                                          idx.get_level_values(1))]
            else:
                pairs = [(str(a), 0) for a in idx]

            coords = np.empty(len(pairs), dtype=np.int64)
            for i, p in enumerate(pairs):
                j = pos.get(p)
                if j is None:
                    return False                  # unknown row => not an update
                coords[i] = j

            order = np.argsort(coords)            # PyTables wants ascending coords
            coords_sorted = coords[order]
            rec = tbl.read_coordinates(coords_sorted)
            for c in cols:
                vals = df_norm[c].to_numpy()[order]
                tgt = rec[c].dtype
                if tgt.kind == "S":
                    vals = [("" if v is None else str(v)).encode() for v in vals]
                    if max(map(len, vals), default=0) > tgt.itemsize:
                        # The column is as wide as the longest text of the last
                        # rewrite ("nan" before the first predictions): cut to
                        # it, the value can't be read back. Rewrite, wider.
                        return False
                    vals = np.array(vals, dtype=tgt)
                else:
                    try:
                        vals = vals.astype(tgt, copy=False)
                    except Exception:
                        return False              # dtype mismatch => fall back
                rec[c] = vals
            tbl.modify_coordinates(coords_sorted, rec)
            tbl.flush()
            return True
        except Exception as exc:
            logger.debug(f"[H5DataFrameStore] in-place update fell back: {exc}")
            return False

    def upsert(self, origin: str, df: pd.DataFrame) -> int:
        """Atomic upsert with corruption prevention via backup and checksum verification."""
        df_norm = self._normalize_for_write(df)
        if df_norm.empty:
            return 0

        key = self._key(origin)
        self._ensure_parent()

        # The backup is a full copy of the file (696MB at 4M rows). Only the
        # read-merge-rewrite path below can destroy the table -- the in-place
        # path just overwrites values in already-allocated rows -- so the copy
        # is deferred until we know we are taking the destructive route.
        backup_path = None

        with self._local_lock:
            with _InterProcessFileLock(self._lock_path, timeout=self._lock_timeout, poll_interval=self._poll_interval):
                try:
                    with pd.HDFStore(str(self._path), mode="a") as store:
                        # O(change): if every row already exists and the schema is
                        # unchanged, overwrite values in place (0.1ms vs 42s).
                        if key in store and self._try_inplace(store, key, df_norm):
                            return len(df_norm)

                    # Back up with the store CLOSED (nothing has been written yet in
                    # this call, and closing flushes): on Windows HDF5 locks the file
                    # it holds open, so copying it from a second handle fails with
                    # "Permission denied" and the rewrite below ran without a backup.
                    # The inter-process lock above is still held.
                    backup_path = self._create_backup()

                    with pd.HDFStore(str(self._path), mode="a") as store:
                        existing = pd.DataFrame()

                        # Try to load existing data. A ValueError can surface from a
                        # pandas categorical-read bug ("operands could not be broadcast")
                        # on legacy files that stored a categorical column with NaN — catch
                        # broadly so an unreadable key is recovered (dropped) rather than
                        # crashing the whole upsert. A backup was taken above.
                        if key in store:
                            try:
                                existing = store.select(key)
                            except Exception as exc:
                                logger.warning(f"[H5DataFrameStore] Detected unreadable/corrupted key {key} during upsert ({type(exc).__name__}: {exc}); dropping it.")
                                existing = pd.DataFrame()
                                try:
                                    store.remove(key)
                                except Exception:
                                    pass

                        # Merge data
                        if not existing.empty:
                            # Widen any categorical columns to object before merging.
                            # Assigning into a categorical column raises an uncatchable
                            # AssertionError when the new value is not in the category list.
                            cat_cols = [c for c in existing.columns if hasattr(existing[c], 'cat')]
                            if cat_cols:
                                existing[cat_cols] = existing[cat_cols].astype(object)
                            cat_cols_src = [c for c in df_norm.columns if hasattr(df_norm[c], 'cat')]
                            if cat_cols_src:
                                df_norm = df_norm.copy()
                                df_norm[cat_cols_src] = df_norm[cat_cols_src].astype(object)

                            # Perform safe merge that supports partial updates
                            # Validate index structure compatibility (single-level vs multi-index)
                            existing_is_multi = isinstance(existing.index, pd.MultiIndex)
                            df_norm_is_multi = isinstance(df_norm.index, pd.MultiIndex)

                            # Handle index mismatch: if existing is multi but df_norm is single,
                            # apply update to all instances of the matching sample_id
                            if existing_is_multi and not df_norm_is_multi:
                                # df_norm has single-level index, existing has multi-level
                                # Apply df_norm updates to all rows where sample_id matches
                                for idx in df_norm.index:
                                    matching_rows = existing.xs(idx, level=0, drop_level=False)
                                    if isinstance(matching_rows, pd.DataFrame) and not matching_rows.empty:
                                        for col in df_norm.columns:
                                            if col not in existing.columns:
                                                is_categorical = col.startswith("tag") or col.startswith("TAG") or col == "discarded"
                                                existing[col] = False if is_categorical else np.nan
                                            _align_col_dtype_for_assign(existing, df_norm, col)
                                            existing.loc[matching_rows.index, col] = df_norm.loc[idx, col]
                                    elif isinstance(matching_rows, pd.Series):
                                        # Single row matched
                                        for col in df_norm.columns:
                                            if col not in existing.columns:
                                                is_categorical = col.startswith("tag") or col.startswith("TAG") or col == "discarded"
                                                existing[col] = False if is_categorical else np.nan
                                            _align_col_dtype_for_assign(existing, df_norm, col)
                                            existing.loc[matching_rows.name, col] = df_norm.loc[idx, col]
                            else:
                                # Normal case: same index structure
                                try:
                                    common_idx = existing.index.intersection(df_norm.index)
                                except Exception as e:
                                    logger.warning(f"[H5DataFrameStore] Index intersection failed: {e}. Skipping merge.")
                                    common_idx = pd.Index([])

                                if not common_idx.empty:
                                    for col in df_norm.columns:
                                        # If column is new, add it to existing
                                        if col not in existing.columns:
                                            is_categorical = col.startswith("tag") or col.startswith("TAG") or col == "discarded"
                                            existing[col] = False if is_categorical else np.nan
                                        # Update values for common rows
                                        _align_col_dtype_for_assign(existing, df_norm, col)
                                        existing.loc[common_idx, col] = df_norm.loc[common_idx, col]

                                # 2. Append strictly new rows
                                new_idx = df_norm.index.difference(existing.index)
                                if not new_idx.empty:
                                    existing = pd.concat([existing, df_norm.loc[new_idx]])
                        else:
                            existing = df_norm.copy()

                        existing = existing[~existing.index.duplicated(keep='last')]

                        # Persist EVERYTHING as plain strings (no categorical dtype on disk).
                        #
                        # Why: pandas' HDF `table` reader has a bug converting a categorical
                        # column that contains NaN (code == -1) — it raises "operands could
                        # not be broadcast together". With clean instance rows, tag/discarded
                        # columns are NaN on instance rows, which triggers exactly that.
                        # A NaN-sentinel category doesn't help either (mixed-type categories
                        # are not serializable). So we store plain strings and reconstruct
                        # categorical dtype / bools / NaN in memory on read
                        # (_normalize_for_read → bool-restore + _optimize_categorical_tags),
                        # with the full category set preserved separately in the tag registry.
                        existing = self._decategorize_for_storage(existing)
                        for col in existing.select_dtypes(include=['object']).columns:
                            existing[col] = existing[col].astype(str)

                        # Remove old key
                        if key in store:
                            store.remove(key)

                        # Write new data
                        store.append(key, existing, format="table", data_columns=True, index=False)
                        self._invalidate_posmap(key)

                        # Force flush to disk
                        store.flush()

                        logger.debug(f"[H5DataFrameStore] Successfully upserted {len(df_norm)} rows for {origin}")
                        return len(df_norm)

                except Exception as exc:
                    logger.error(f"[H5DataFrameStore] Failed to upsert rows for {origin} into {self._path}: {exc}")
                    # Attempt restore from backup
                    if backup_path:
                        self._restore_backup(backup_path)
                    # A file HDF5 can't open at all never recovers and fails every
                    # later write: set it aside so the next flush writes a fresh one
                    # (the manager then rewrites every row from memory).
                    if is_file_corruption_error(exc) and self._quarantine_if_unopenable_locked() is not None:
                        self.needs_full_rewrite = True
                    return 0
                finally:
                    # Clean up backup after successful write
                    if backup_path and backup_path.exists():
                        try:
                            backup_path.unlink()
                        except Exception:
                            pass

    def quarantine_if_unopenable(self) -> Optional[Path]:
        """Move data.h5 aside if HDF5 can't open it at all; returns the new path.

        Such a file fails every later read and write. It is kept (renamed
        ``data.h5.corrupt-<time>``) and the caller rebuilds the table: the
        manager restores tags/discards from the newest checkpoint snapshot.
        A busy/locked file is never moved.
        """
        with self._local_lock:
            with _InterProcessFileLock(self._lock_path, timeout=self._lock_timeout,
                                       poll_interval=self._poll_interval):
                return self._quarantine_if_unopenable_locked()

    def _quarantine_if_unopenable_locked(self) -> Optional[Path]:
        reason = unopenable_reason(self._path)
        if reason is None:
            return None
        moved = quarantine_file(self._path)
        if moved is None:
            return None
        self.quarantined_path = moved
        # Row positions cached for the old file would point in-place updates at
        # the wrong rows of the fresh one.
        for cached in [k for k in self._POSMAP_CACHE if k[0] == str(self._path)]:
            self._POSMAP_CACHE.pop(cached, None)
        logger.error(
            f"[H5DataFrameStore] {self._path.name} could not be opened ({reason[:160]}). "
            f"Moved it to {moved.name}; a fresh file is written from now on."
        )
        return moved

    def get_path(self) -> Path:
        return self._path

    def exists(self) -> bool:
        return self._path.exists()

    def delete_column(self, column_name: str, origins: Optional[Iterable[str]] = None) -> bool:
        """Delete a column from all specified origins (or all origins if None).

        Args:
            column_name: Name of the column to delete
            origins: List of origins to modify, or None for all origins

        Returns:
            True if successful, False otherwise
        """
        if not self._path.exists():
            return True # Nothing to delete

        # Create backup BEFORE any modifications
        backup_path = self._create_backup()

        with self._local_lock:
            with _InterProcessFileLock(self._lock_path, timeout=self._lock_timeout, poll_interval=self._poll_interval):
                try:
                    with pd.HDFStore(str(self._path), mode="a") as store:
                        # Determine which origins to process
                        if origins is None:
                            # Process all origins
                            origins_to_process = []
                            for key in store.keys():
                                if key.startswith(f"/{self._key_prefix}_"):
                                    origin = key[len(f"/{self._key_prefix}_"):]
                                    origins_to_process.append(origin)
                        else:
                            origins_to_process = list(origins)

                        # Process each origin
                        modified_count = 0
                        for origin in origins_to_process:
                            key = self._key(origin)
                            if key not in store:
                                continue

                            try:
                                # Load existing data
                                df = store.select(key)

                                # Check if column exists (handle column name normalization)
                                normalized_col = column_name.replace('/', '__SLASH__')
                                if normalized_col in df.columns:
                                    # Drop the column
                                    df = df.drop(columns=[normalized_col])

                                    # Remove old key and write updated dataframe
                                    store.remove(key)
                                    if not df.empty:
                                        store.append(key, df, format="table", data_columns=True, index=False)

                                    modified_count += 1
                                    logger.debug(f"[H5DataFrameStore] Deleted column {column_name} from {origin}")

                            except Exception as exc:
                                logger.warning(f"[H5DataFrameStore] Failed to delete column from {origin}: {exc}")
                                continue

                        store.flush()
                        logger.info(f"[H5DataFrameStore] Deleted column {column_name} from {modified_count} origins")
                        return True

                except Exception as exc:
                    logger.error(f"[H5DataFrameStore] Failed to delete column {column_name}: {exc}")
                    # Restore from backup on error
                    if backup_path:
                        self._restore_backup(backup_path)
                    return False
                finally:
                    # Clean up backup after successful operation
                    if backup_path and backup_path.exists():
                        try:
                            backup_path.unlink()
                        except Exception:
                            pass
