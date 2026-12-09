# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Validation utilities for DICOMweb store URLs."""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import re
import types
import unicodedata
import urllib.parse

from data_accessors import data_accessor_errors
from serving.logging_lib import cloud_logging_client

_DEFAULT_PORTS = types.MappingProxyType({
    'http': 80,
    'https': 443,
})
_MAX_PERCENT_DECODE_ROUNDS = 5

_GCP_HEALTHCARE_HOSTNAME = 'healthcare.googleapis.com'
_GCP_API_VERSION_REGEX = re.compile(r'v\d+(?:(?:alpha|beta)\d*)?', re.ASCII)
_GCP_PROJECT_OR_LOCATION_REGEX = re.compile(r'[\w-]+', re.ASCII)
_GCP_DATASET_OR_STORE_REGEX = re.compile(r'[\w.-]+', re.ASCII)


@dataclasses.dataclass(frozen=True)
class _ParsedHttpUrl:
  """Normalized components of a validated HTTP(S) URL."""

  scheme: str
  hostname: str
  port: int
  path_segments: tuple[str, ...]


def _has_disallowed_chars(text: str) -> bool:
  """Returns True if text contains Unicode C/Z chars or disallowed delimiters.

  The Unicode C categories are control, format, surrogate, private use, and
  unassigned characters. The Z categories are separators (including whitespace).

  Args:
    text: The string to inspect for disallowed characters.
  """
  return any(
      unicodedata.category(c)[0] in 'CZ' or c in ('\\', '?', '#') for c in text
  )


def _is_dot_segment(segment: str) -> bool:
  """Returns True if segment is a dot segment (including path parameters)."""
  return segment.split(';', 1)[0] in ('.', '..')


def _decode_and_validate_segment(segment: str) -> bool:
  """Returns True if a path segment decodes cleanly without unsafe content.

  Percent-decodes (requiring valid UTF-8) and NFKC-normalizes repeatedly until
  the segment stops changing, for at most _MAX_PERCENT_DECODE_ROUNDS rounds.
  Rejects segments that fail UTF-8 decoding, do not converge within the round
  limit, or produce dot segments, path separators, or disallowed characters at
  any round.

  Args:
    segment: A single raw URL path segment.
  """
  if not segment or _is_dot_segment(segment):
    return False
  current = segment
  # One extra round confirms that the last permitted round fully decoded it.
  for _ in range(_MAX_PERCENT_DECODE_ROUNDS + 1):
    try:
      unquoted = urllib.parse.unquote(current, errors='strict')
    except UnicodeDecodeError:
      return False
    decoded = unicodedata.normalize('NFKC', unquoted)
    if (
        _has_disallowed_chars(decoded)
        or _is_dot_segment(decoded)
        or '/' in decoded
    ):
      return False
    if decoded == current:
      return True
    current = decoded
  return False


def _parse_and_validate_http_url(url: str) -> _ParsedHttpUrl | None:
  """Parses and validates an HTTP(S) URL, returning None if malformed/unsafe."""
  if not isinstance(url, str) or not url:
    return None
  if _has_disallowed_chars(unicodedata.normalize('NFKC', url)):
    return None

  try:
    parts = urllib.parse.urlsplit(url)
  except ValueError:
    return None

  scheme = parts.scheme.lower()
  if scheme not in _DEFAULT_PORTS:
    return None
  normalized_netloc = unicodedata.normalize('NFKC', parts.netloc)
  if (
      parts.username is not None
      or parts.password is not None
      or '@' in normalized_netloc
      or '%' in normalized_netloc
      or '/' in normalized_netloc
  ):
    return None
  if parts.query or parts.fragment:
    return None

  hostname = parts.hostname
  if not hostname:
    return None
  try:
    port = parts.port
  except ValueError:
    return None
  if port is None and ':' in parts.netloc and not parts.netloc.endswith(']'):
    return None
  effective_port = _DEFAULT_PORTS[scheme] if port is None else port
  if not (1 <= effective_port <= 65535):
    return None

  raw_path = parts.path
  if raw_path in ('', '/'):
    path_segments: tuple[str, ...] = ()
  else:
    trimmed = raw_path[1:] if raw_path.startswith('/') else raw_path
    if trimmed.endswith('/'):
      trimmed = trimmed[:-1]
    raw_segments = trimmed.split('/')
    for seg in raw_segments:
      if not _decode_and_validate_segment(seg):
        return None
    path_segments = tuple(raw_segments)

  return _ParsedHttpUrl(
      scheme=scheme,
      hostname=hostname,
      port=effective_port,
      path_segments=path_segments,
  )


def is_gcp_dicom_store_url(url: str) -> bool:
  """Returns True if url targets a Google Cloud Healthcare API DICOM store.

  Only the documented Cloud Healthcare REST endpoint
  (https://healthcare.googleapis.com) with a valid Cloud Healthcare DICOMweb
  resource path is considered a GCP DICOM store:
  https://healthcare.googleapis.com/{api_version}/projects/{project_id}/locations/{location}/datasets/{dataset_id}/dicomStores/{store_id}/dicomWeb[/...]

  Args:
    url: The candidate DICOMweb URL to inspect.

  Returns:
    True if url is a valid Cloud Healthcare API DICOMweb URL, False otherwise.
  """
  parsed = _parse_and_validate_http_url(url)
  if parsed is None:
    return False
  if (
      parsed.scheme != 'https'
      or parsed.hostname != _GCP_HEALTHCARE_HOSTNAME
      or parsed.port != _DEFAULT_PORTS['https']
  ):
    return False
  segments = parsed.path_segments
  if len(segments) < 10:
    return False
  return (
      _GCP_API_VERSION_REGEX.fullmatch(segments[0]) is not None
      and segments[1] == 'projects'
      and _GCP_PROJECT_OR_LOCATION_REGEX.fullmatch(segments[2]) is not None
      and segments[3] == 'locations'
      and _GCP_PROJECT_OR_LOCATION_REGEX.fullmatch(segments[4]) is not None
      and segments[5] == 'datasets'
      and _GCP_DATASET_OR_STORE_REGEX.fullmatch(segments[6]) is not None
      and segments[7] == 'dicomStores'
      and _GCP_DATASET_OR_STORE_REGEX.fullmatch(segments[8]) is not None
      and segments[9] == 'dicomWeb'
  )


def is_approved_dicom_store_url(
    url: str,
    approved_dicom_stores: Sequence[str],
) -> bool:
  """Returns True if url matches any valid base URL in approved_dicom_stores.

  Malformed or empty entries in approved_dicom_stores are ignored (fail closed).
  Matching requires identical scheme, normalized hostname, effective port, and a
  case-insensitive path-segment prefix match.

  Args:
    url: The candidate DICOMweb URL to validate.
    approved_dicom_stores: Sequence of approved DICOM store base URLs.

  Returns:
    True if url is well-formed and under one of approved_dicom_stores, False
    otherwise.
  """
  candidate = _parse_and_validate_http_url(url)
  if candidate is None:
    return False
  cand_segments_lower = tuple(s.lower() for s in candidate.path_segments)
  for approved_entry in approved_dicom_stores:
    if not isinstance(approved_entry, str):
      continue
    approved = _parse_and_validate_http_url(approved_entry.strip())
    if approved is None:
      continue
    if (
        candidate.scheme != approved.scheme
        or candidate.hostname != approved.hostname
        or candidate.port != approved.port
    ):
      continue
    app_segments_lower = tuple(s.lower() for s in approved.path_segments)
    if (
        len(cand_segments_lower) >= len(app_segments_lower)
        and cand_segments_lower[: len(app_segments_lower)] == app_segments_lower
    ):
      return True
  return False


def validate_approved_dicom_store(
    path: str,
    approved_dicom_stores: Sequence[str] | None,
) -> None:
  """Validates that a DICOM URL is permitted by approved_dicom_stores.

  When approved_dicom_stores is None, allowlist validation is disabled and all
  paths are permitted (matching the semantics of an undefined
  APPROVED_DICOM_STORE_SOURCE_LIST flag). When approved_dicom_stores is an empty
  sequence, all paths are rejected.

  Args:
    path: The candidate DICOMweb URL to validate.
    approved_dicom_stores: Optional sequence of approved DICOM store base URLs.

  Raises:
    data_accessor_errors.UnapprovedDicomStoreError: If approved_dicom_stores is
      not None and path does not match any approved store entry.
  """
  if approved_dicom_stores is None:
    return
  if is_approved_dicom_store_url(path, approved_dicom_stores):
    return
  msg = 'DICOM store is not in the allowed list.'
  cloud_logging_client.info(msg)
  raise data_accessor_errors.UnapprovedDicomStoreError(msg)


def validate_dicom_url(
    url: str,
    approved_dicom_stores: Sequence[str] | None,
    uses_adc: bool,
) -> None:
  """Validates a DICOM URL against the serving allowlist and ADC policy.

  This is an opt-in helper implementing the serving policy for DICOMweb URLs
  (caller-supplied request paths as well as server-returned instance and
  bulkdata URLs):

  - When `approved_dicom_stores` is configured (not None), `url` must match an
    entry in `approved_dicom_stores` regardless of credential type (including an
    empty sequence, which rejects all stores). Matching stores may use
    application default credentials (ADC), user bearer tokens, or
    unauthenticated requests; non-matching stores raise
    `UnapprovedDicomStoreError`.
  - When `approved_dicom_stores` is None (unset), ADC (`uses_adc=True`) is
    restricted to Google Cloud Healthcare API DICOM stores
    (https://healthcare.googleapis.com), raising `InvalidRequestFieldError` for
    any other target. User bearer tokens and unauthenticated requests
    (`uses_adc=False`) remain permitted for any store.

  Args:
    url: The candidate DICOMweb URL to validate.
    approved_dicom_stores: Optional sequence of approved DICOM store base URLs.
    uses_adc: Whether the request will authenticate with application default
      credentials.

  Raises:
    data_accessor_errors.UnapprovedDicomStoreError: If `approved_dicom_stores`
      is not None and `url` does not match any approved store entry.
    data_accessor_errors.InvalidRequestFieldError: If `approved_dicom_stores` is
      None, `uses_adc` is True, and `url` does not target a Google Cloud
      Healthcare API DICOM store.
  """
  if approved_dicom_stores is not None:
    validate_approved_dicom_store(url, approved_dicom_stores)
  elif uses_adc and not is_gcp_dicom_store_url(url):
    raise data_accessor_errors.InvalidRequestFieldError(
        'Application default credentials not permitted for this DICOM store.'
    )
