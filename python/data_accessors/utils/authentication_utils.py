# Copyright 2025 Google LLC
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
"""Authentication utils for data sources."""

from ez_wsi_dicomweb import credential_factory

from data_accessors import data_accessor_errors
from data_accessors.utils import json_validation_utils

_APPLICATION_DEFAULT_BEARER_TOKEN = 'application_default'


def is_application_default_credential(bearer_token: str) -> bool:
  """Returns True if bearer_token selects application default credentials.

  Args:
    bearer_token: The credential string from the request instance.

  Returns:
    True if bearer_token requests application default credentials, False
    otherwise.

  Raises:
    json_validation_utils.ValidationError: If bearer_token is not a string.
  """
  json_validation_utils.validate_str(bearer_token)
  return bearer_token == _APPLICATION_DEFAULT_BEARER_TOKEN


def create_auth_from_instance_with_adc(
    bearer_token: str,
) -> credential_factory.AbstractCredentialFactory:
  """Creates a credential factory from a credential string allowing ADC.

  args:
    bearer_token: The bearer token to use for authentication, an empty
      string for no auth, or a key string to use application default
      credentials.

  Returns:
    An AbstractCredentialFactory object implementing the indicated
    credentials.
  """

  if bearer_token == _APPLICATION_DEFAULT_BEARER_TOKEN:
    return credential_factory.DefaultCredentialFactory()
  else:
    return create_auth_from_instance(bearer_token)


def create_auth_from_instance(
    bearer_token: str,
) -> credential_factory.AbstractCredentialFactory:
  """Creates a credential factory from a credential string.

  Specifically rejects the application default credential string.

  args:
    bearer_token: The bearer token to use for authentication, or an empty
      string for no auth.

  Returns:
    An AbstractCredentialFactory object implementing the given credentials.

  Raises:
    InvalidRequestFieldError: If the application default credentials are
      specified.
  """
  json_validation_utils.validate_str(bearer_token)
  if bearer_token == _APPLICATION_DEFAULT_BEARER_TOKEN:
    raise data_accessor_errors.InvalidRequestFieldError(
        'Application default credentials not permitted.'
    )
  if bearer_token:
    return credential_factory.TokenPassthroughCredentialFactory(bearer_token)
  else:
    return credential_factory.NoAuthCredentialsFactory()
