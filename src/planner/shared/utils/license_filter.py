"""License name matching for filtering recommendations by model license."""

import re

_UNKNOWN_LICENSES = {"", "unknown", "other"}


def normalize_license(name: str | None) -> str | None:
    """Return a comparison key for a license name, or None if it is unknown.

    The model catalog and the Arena leaderboard spell the same license in
    different ways ("Apache 2.0" and "Apache-2.0", "Gemma License" and
    "Gemma"), so names are compared case-insensitively, with runs of spaces,
    hyphens and underscores treated alike and a trailing "license" dropped.
    """
    if not isinstance(name, str):  # None, or a malformed catalog entry
        return None
    key = re.sub(r"[\s_-]+", " ", name.strip().lower())
    key = re.sub(r" ?licen[sc]e$", "", key).strip()
    if key in _UNKNOWN_LICENSES:
        return None
    return key


def license_allowed(
    license_name: str | None,
    allowed_licenses: list[str] | None = None,
    excluded_licenses: list[str] | None = None,
) -> bool:
    """Say whether a model with this license passes the license filter.

    With an allow list, a model passes only if its license is known and in the
    list. A model whose license is in the exclude list never passes. A model
    with an unknown license passes an exclude-only filter, since it cannot be
    shown to match it.
    """
    key = normalize_license(license_name)
    allowed = {k for k in map(normalize_license, allowed_licenses or []) if k}
    excluded = {k for k in map(normalize_license, excluded_licenses or []) if k}
    if allowed and (key is None or key not in allowed):
        return False
    return not (key is not None and key in excluded)
