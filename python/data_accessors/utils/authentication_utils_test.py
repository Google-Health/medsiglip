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

"""Tests for authentication utils for  utils."""
from collections.abc import MutableMapping
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from ez_wsi_dicomweb import credential_factory
import google.auth
import google.auth.credentials

from data_accessors import data_accessor_errors
from data_accessors.utils import authentication_utils
from data_accessors.utils import json_validation_utils

_MOCK_TOKEN = 'MOCK_AUTH_TOKEN'


def _mock_apply_credentials(
    headers: MutableMapping[Any, Any], token: str | None = None
) -> None:
  headers['authorization'] = f'Bearer {token or _MOCK_TOKEN}'


def _create_mock_adc_credentials() -> (
    tuple[google.auth.credentials.Credentials, str]
):
  credentials_mock = mock.create_autospec(
      google.auth.credentials.Credentials, instance=True
  )
  type(credentials_mock).token = mock.PropertyMock(return_value=_MOCK_TOKEN)
  type(credentials_mock).valid = mock.PropertyMock(return_value=True)
  type(credentials_mock).expired = mock.PropertyMock(return_value=False)
  credentials_mock.apply.side_effect = _mock_apply_credentials
  return credentials_mock, 'fake_project'


class AuthenticationUtilsTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    credential_factory.clear_credential_cache()

  @parameterized.named_parameters(
      dict(
          testcase_name='application_default',
          bearer_token='application_default',
          expected_class=credential_factory.DefaultCredentialFactory,
      ),
      dict(
          testcase_name='token_passthrough',
          bearer_token='ABC',
          expected_class=credential_factory.TokenPassthroughCredentialFactory,
      ),
      dict(
          testcase_name='no_auth',
          bearer_token='',
          expected_class=credential_factory.NoAuthCredentialsFactory,
      ),
  )
  def test_create_auth_from_instance_with_adc_credential_factory_instance(
      self, bearer_token, expected_class
  ):
    self.assertIsInstance(
        authentication_utils.create_auth_from_instance_with_adc(bearer_token),
        expected_class,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='application_default',
          bearer_token='application_default',
          expected_token=_MOCK_TOKEN,
          expected_adc_called=True,
      ),
      dict(
          testcase_name='token_passthrough',
          bearer_token='ABC',
          expected_token='ABC',
          expected_adc_called=False,
      ),
      dict(
          testcase_name='no_auth',
          bearer_token='',
          expected_token=None,
          expected_adc_called=False,
      ),
  )
  def test_create_auth_from_instance_with_adc_credential_token(
      self, bearer_token, expected_token, expected_adc_called
  ):
    mock_default = self.enter_context(
        mock.patch.object(
            google.auth,
            'default',
            autospec=True,
            return_value=_create_mock_adc_credentials(),
        )
    )

    auth = authentication_utils.create_auth_from_instance_with_adc(bearer_token)
    token = auth.get_credentials().token

    self.assertEqual(token, expected_token)
    self.assertEqual(mock_default.called, expected_adc_called)

  @parameterized.named_parameters(
      dict(testcase_name='none', bearer_token=None),
      dict(testcase_name='int', bearer_token=123),
      dict(testcase_name='list', bearer_token=['ABC']),
  )
  def test_create_auth_from_instance_with_adc_non_string_raises(
      self, bearer_token: Any
  ):
    with self.assertRaisesRegex(
        json_validation_utils.ValidationError, 'not string'
    ):
      authentication_utils.create_auth_from_instance_with_adc(bearer_token)

  @parameterized.named_parameters(
      dict(
          testcase_name='token_passthrough',
          bearer_token='ABC',
          expected_class=credential_factory.TokenPassthroughCredentialFactory,
      ),
      dict(
          testcase_name='no_auth',
          bearer_token='',
          expected_class=credential_factory.NoAuthCredentialsFactory,
      ),
  )
  def test_create_auth_from_instance_credential_factory_instance(
      self, bearer_token, expected_class
  ):
    self.assertIsInstance(
        authentication_utils.create_auth_from_instance(bearer_token),
        expected_class,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='token_passthrough',
          bearer_token='ABC',
          expected_token='ABC',
      ),
      dict(
          testcase_name='no_auth',
          bearer_token='',
          expected_token=None,
      ),
  )
  def test_create_auth_from_instance_credential_token(
      self, bearer_token, expected_token
  ):
    mock_default = self.enter_context(
        mock.patch.object(
            google.auth,
            'default',
            autospec=True,
            return_value=_create_mock_adc_credentials(),
        )
    )

    auth = authentication_utils.create_auth_from_instance(bearer_token)
    token = auth.get_credentials().token

    self.assertEqual(token, expected_token)
    mock_default.assert_not_called()

  def test_create_auth_from_instance_application_default_raises(self):
    mock_default = self.enter_context(
        mock.patch.object(
            google.auth,
            'default',
            autospec=True,
            return_value=_create_mock_adc_credentials(),
        )
    )

    with self.assertRaisesRegex(
        data_accessor_errors.InvalidRequestFieldError,
        'Application default credentials not permitted.',
    ):
      authentication_utils.create_auth_from_instance('application_default')

    mock_default.assert_not_called()

  @parameterized.named_parameters(
      dict(testcase_name='none', bearer_token=None),
      dict(testcase_name='int', bearer_token=123),
      dict(testcase_name='list', bearer_token=['ABC']),
  )
  def test_create_auth_from_instance_non_string_raises(
      self, bearer_token: Any
  ):
    with self.assertRaisesRegex(
        json_validation_utils.ValidationError, 'not string'
    ):
      authentication_utils.create_auth_from_instance(bearer_token)

  @parameterized.named_parameters(
      dict(
          testcase_name='application_default',
          bearer_token='application_default',
          expected=True,
      ),
      dict(
          testcase_name='token_passthrough',
          bearer_token='ABC',
          expected=False,
      ),
      dict(
          testcase_name='empty_string',
          bearer_token='',
          expected=False,
      ),
  )
  def test_is_application_default_credential(
      self, bearer_token: str, expected: bool
  ):
    self.assertEqual(
        authentication_utils.is_application_default_credential(bearer_token),
        expected,
    )

  @parameterized.named_parameters(
      dict(testcase_name='none', bearer_token=None),
      dict(testcase_name='int', bearer_token=123),
      dict(testcase_name='list', bearer_token=['ABC']),
  )
  def test_is_application_default_credential_non_string_raises(
      self, bearer_token: Any
  ):
    with self.assertRaisesRegex(
        json_validation_utils.ValidationError, 'not string'
    ):
      authentication_utils.is_application_default_credential(bearer_token)


if __name__ == '__main__':
  absltest.main()
