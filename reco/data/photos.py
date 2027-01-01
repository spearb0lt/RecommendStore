"""Sized addresses of catalog photos.

The catalog's photos sit on one image host whose addresses carry the size:
`.../images/I/<id>._AC_SL320_.jpg` is the photo at most 320 pixels on its longer side, and the host
never enlarges one. The rule was read off the host's answers (2027-01-01), not off documentation,
so a caller that fetches a sized address falls back to the stored one when it fails. The storefront
has the same rule in `apps/web/src/lib/photo.ts`; the tests of both use the same examples.
"""

from __future__ import annotations

import re

_HOSTED_PHOTO = re.compile(
    r"(https://m\.media-amazon\.com/images/I/[^./]+)\.(?:_(AC_)?(?:[A-Z]{2}(\d+)_)?\.)?(jpe?g|png)"
)


def sized_photo(url: str | None, width: int) -> str | None:
    """The same photo limited to `width` pixels, or None when the rule does not cover the address."""
    match = _HOSTED_PHOTO.fullmatch(url) if url else None
    if match is None or isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        return None
    base, crop, _, extension = match.groups()
    return f"{base}._{crop or ''}SL{width}_.{extension}"


def named_width(url: str | None) -> int | None:
    """The size a stored address already names (`..._SL1500_.jpg` gives 1500), or None."""
    match = _HOSTED_PHOTO.fullmatch(url) if url else None
    return int(match.group(3)) if match and match.group(3) else None
