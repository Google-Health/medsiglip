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

from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from data_accessors import data_accessor_errors
from data_accessors.utils import dicom_store_validation
from serving.logging_lib import cloud_logging_client

_VALID_GCP_STORE = (
    'https://healthcare.googleapis.com/v1/projects/my-project'
    '/locations/us-central1/datasets/my-dataset/dicomStores/my-store/dicomWeb'
)


class DicomStoreValidationTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='v1_store_root',
          url=_VALID_GCP_STORE,
      ),
      dict(
          testcase_name='v1_store_trailing_slash',
          url=f'{_VALID_GCP_STORE}/',
      ),
      dict(
          testcase_name='v1_instance_subpath',
          url=f'{_VALID_GCP_STORE}/studies/1.2.3/series/4.5.6/instances/7.8.9',
      ),
      dict(
          testcase_name='v1_bulkdata_subpath',
          url=(
              f'{_VALID_GCP_STORE}/studies/1.2.3/series/4.5.6'
              '/instances/7.8.9/bulkdata/00282000'
          ),
      ),
      dict(
          testcase_name='v1beta1_api_version',
          url=(
              'https://healthcare.googleapis.com/v1beta1/projects/p1'
              '/locations/europe-west4/datasets/ds.1/dicomStores/st_1.a'
              '/dicomWeb/studies/1.2'
          ),
      ),
      dict(
          testcase_name='explicit_default_port_443',
          url=(
              'https://healthcare.googleapis.com:443/v1/projects/my-project'
              '/locations/us-central1/datasets/my-dataset/dicomStores/my-store'
              '/dicomWeb/studies/1.2'
          ),
      ),
      dict(
          testcase_name='uppercase_scheme_and_hostname',
          url=(
              'HTTPS://HEALTHCARE.GOOGLEAPIS.COM/v1/projects/my-project'
              '/locations/us-central1/datasets/my-dataset/dicomStores/my-store'
              '/dicomWeb/studies/1.2'
          ),
      ),
      dict(
          testcase_name='benign_max_percent_decode_rounds',
          url=f'{_VALID_GCP_STORE}/studies/%2525252561',
      ),
  )
  def test_is_gcp_dicom_store_url_valid(self, url: str):
    self.assertTrue(dicom_store_validation.is_gcp_dicom_store_url(url))

  @parameterized.named_parameters(
      dict(testcase_name='empty_string', url=''),
      dict(
          testcase_name='http_scheme',
          url=_VALID_GCP_STORE.replace('https://', 'http://'),
      ),
      dict(
          testcase_name='regional_healthcare_endpoint',
          url=(
              'https://us-central1-healthcare.googleapis.com/v1/projects/p'
              '/locations/us-central1/datasets/d/dicomStores/s/dicomWeb'
          ),
      ),
      dict(
          testcase_name='non_default_port',
          url=(
              'https://healthcare.googleapis.com:8443/v1/projects/p'
              '/locations/us-central1/datasets/d/dicomStores/s/dicomWeb'
          ),
      ),
      dict(
          testcase_name='zero_port',
          url=(
              'https://healthcare.googleapis.com:0/v1/projects/p'
              '/locations/us-central1/datasets/d/dicomStores/s/dicomWeb'
          ),
      ),
      dict(
          testcase_name='empty_port',
          url=(
              'https://healthcare.googleapis.com:/v1/projects/p'
              '/locations/us-central1/datasets/d/dicomStores/s/dicomWeb'
          ),
      ),
      dict(
          testcase_name='userinfo_host_confusion',
          url=(
              'https://healthcare.googleapis.com@evil.com/v1/projects/p'
              '/locations/l/datasets/d/dicomStores/s/dicomWeb'
          ),
      ),
      dict(
          testcase_name='userinfo_before_gcp_host',
          url=(
              'https://user:pass@healthcare.googleapis.com/v1/projects/p'
              '/locations/l/datasets/d/dicomStores/s/dicomWeb'
          ),
      ),
      dict(
          testcase_name='lookalike_subdomain',
          url=(
              'https://healthcare.googleapis.com.evil.com/v1/projects/p'
              '/locations/l/datasets/d/dicomStores/s/dicomWeb'
          ),
      ),
      dict(
          testcase_name='trailing_dot_hostname',
          url=(
              'https://healthcare.googleapis.com./v1/projects/p'
              '/locations/l/datasets/d/dicomStores/s/dicomWeb'
          ),
      ),
      dict(
          testcase_name='non_dicom_fhir_store',
          url=(
              'https://healthcare.googleapis.com/v1/projects/p'
              '/locations/l/datasets/d/fhirStores/s/fhir'
          ),
      ),
      dict(
          testcase_name='missing_dicomweb_segment',
          url=(
              'https://healthcare.googleapis.com/v1/projects/p'
              '/locations/l/datasets/d/dicomStores/s'
          ),
      ),
      dict(
          testcase_name='wrong_api_version',
          url=(
              'https://healthcare.googleapis.com/admin/projects/p'
              '/locations/l/datasets/d/dicomStores/s/dicomWeb'
          ),
      ),
      dict(
          testcase_name='dot_dot_traversal',
          url=f'{_VALID_GCP_STORE}/../../fhirStores/other',
      ),
      dict(
          testcase_name='single_dot_segment',
          url=f'{_VALID_GCP_STORE}/./studies/1.2',
      ),
      dict(
          testcase_name='percent_encoded_dot_dot',
          url=f'{_VALID_GCP_STORE}/%2e%2e/studies/1.2',
      ),
      dict(
          testcase_name='double_percent_encoded_dot_dot',
          url=f'{_VALID_GCP_STORE}/%252e%252e/studies/1.2',
      ),
      dict(
          testcase_name='encoded_slash_and_dot_dot',
          url=f'{_VALID_GCP_STORE}/a%2fb/%2e%2e/%2e%2e/other',
      ),
      dict(
          testcase_name='excessive_nested_percent_encoding',
          url=f'{_VALID_GCP_STORE}/%2525252525252e/studies/1.2',
      ),
      dict(
          testcase_name='benign_exceeds_max_percent_decode_rounds',
          url=f'{_VALID_GCP_STORE}/studies/%252525252561',
      ),
      dict(
          testcase_name='path_param_dot_dot',
          url=f'{_VALID_GCP_STORE}/..;foo/studies/1.2',
      ),
      dict(
          testcase_name='backslash_in_path',
          url=f'{_VALID_GCP_STORE}\\studies\\1.2',
      ),
      dict(
          testcase_name='encoded_backslash_in_path',
          url=f'{_VALID_GCP_STORE}/studies%5c1.2',
      ),
      dict(
          testcase_name='whitespace_in_url',
          url=f'{_VALID_GCP_STORE}/studies/1 2',
      ),
      dict(
          testcase_name='encoded_whitespace_in_url',
          url=f'{_VALID_GCP_STORE}/studies/1%202',
      ),
      dict(
          testcase_name='query_string',
          url=f'{_VALID_GCP_STORE}/studies/1.2?foo=bar',
      ),
      dict(
          testcase_name='encoded_query_string',
          url=f'{_VALID_GCP_STORE}/studies/1.2%3ffoo=bar',
      ),
      dict(
          testcase_name='fragment',
          url=f'{_VALID_GCP_STORE}/studies/1.2#frag',
      ),
      dict(
          testcase_name='encoded_fragment',
          url=f'{_VALID_GCP_STORE}/studies/1.2%23frag',
      ),
      dict(
          testcase_name='double_slash_in_path',
          url=f'{_VALID_GCP_STORE}//studies/1.2',
      ),
      dict(
          testcase_name='invalid_utf8_percent_encoding',
          url=f'{_VALID_GCP_STORE}/studies/1%ff2',
      ),
      dict(
          testcase_name='overlong_utf8_dot_dot',
          url=f'{_VALID_GCP_STORE}/%c0%ae%c0%ae/studies/1.2',
      ),
      dict(
          testcase_name='double_encoded_invalid_utf8',
          url=f'{_VALID_GCP_STORE}/studies/1%25ff2',
      ),
      dict(
          testcase_name='fullwidth_dot_dot_literal',
          url=f'{_VALID_GCP_STORE}/\uff0e\uff0e/studies/1.2',
      ),
      dict(
          testcase_name='fullwidth_dot_dot_percent_encoded',
          url=f'{_VALID_GCP_STORE}/%ef%bc%8e%ef%bc%8e/studies/1.2',
      ),
      dict(
          testcase_name='two_dot_leader_literal',
          url=f'{_VALID_GCP_STORE}/\u2025/studies/1.2',
      ),
      dict(
          testcase_name='two_dot_leader_percent_encoded',
          url=f'{_VALID_GCP_STORE}/%e2%80%a5/studies/1.2',
      ),
      dict(
          testcase_name='fullwidth_slash_in_segment',
          url=f'{_VALID_GCP_STORE}/a\uff0fb/studies/1.2',
      ),
      dict(
          testcase_name='fullwidth_slash_percent_encoded',
          url=f'{_VALID_GCP_STORE}/a%ef%bc%8fb/studies/1.2',
      ),
      dict(
          testcase_name='fullwidth_percent_encoded_dot_dot',
          url=f'{_VALID_GCP_STORE}/\uff052e\uff052e/studies/1.2',
      ),
      dict(
          testcase_name='fullwidth_path_param_dot_dot',
          url=f'{_VALID_GCP_STORE}/\uff0e\uff0e\uff1bfoo/studies/1.2',
      ),
      dict(
          testcase_name='fullwidth_backslash_in_path',
          url=f'{_VALID_GCP_STORE}/studies\uff3c1.2',
      ),
      dict(
          testcase_name='fullwidth_query_in_path',
          url=f'{_VALID_GCP_STORE}/studies/1.2\uff1ffoo=bar',
      ),
      dict(
          testcase_name='fullwidth_fragment_in_path',
          url=f'{_VALID_GCP_STORE}/studies/1.2\uff03frag',
      ),
      dict(
          testcase_name='fullwidth_at_in_netloc',
          url=(
              'https://healthcare.googleapis.com\uff20evil.com/v1/projects/p'
              '/locations/l/datasets/d/dicomStores/s/dicomWeb'
          ),
      ),
      dict(
          testcase_name='unicode_format_char_zero_width_space',
          url=f'{_VALID_GCP_STORE}/studies/1\u200b2',
      ),
      dict(
          testcase_name='percent_encoded_zero_width_space',
          url=f'{_VALID_GCP_STORE}/studies/1%e2%80%8b2',
      ),
      dict(
          testcase_name='unicode_c1_control_char',
          url=f'{_VALID_GCP_STORE}/studies/1\x802',
      ),
      dict(
          testcase_name='percent_encoded_c1_control_char',
          url=f'{_VALID_GCP_STORE}/studies/1%c2%802',
      ),
      dict(
          testcase_name='unicode_line_separator',
          url=f'{_VALID_GCP_STORE}/studies/1\u20282',
      ),
  )
  def test_is_gcp_dicom_store_url_invalid(self, url: str):
    self.assertFalse(dicom_store_validation.is_gcp_dicom_store_url(url))

  @parameterized.named_parameters(
      dict(
          testcase_name='exact_match',
          url='https://example.com/projects/allowed',
          approved=['https://example.com/projects/allowed'],
      ),
      dict(
          testcase_name='subpath_match',
          url='https://example.com/projects/allowed/studies/1.2/series/3.4',
          approved=['https://example.com/projects/allowed'],
      ),
      dict(
          testcase_name='trailing_slash_in_allowlist',
          url='https://example.com/projects/allowed/studies/1.2',
          approved=['https://example.com/projects/allowed/'],
      ),
      dict(
          testcase_name='host_only_allowlist',
          url='http://abc/studies/1.2',
          approved=['http://abc', 'http://123'],
      ),
      dict(
          testcase_name='case_insensitive_host_and_path',
          url='HTTPS://EXAMPLE.COM/Projects/Allowed/studies/1.2',
          approved=['https://example.com/projects/allowed'],
      ),
      dict(
          testcase_name='explicit_default_port_normalized',
          url='https://example.com:443/projects/allowed/studies/1.2',
          approved=['https://example.com/projects/allowed'],
      ),
      dict(
          testcase_name='explicit_custom_port_matches',
          url='https://example.com:8443/projects/allowed/studies/1.2',
          approved=['https://example.com:8443/projects/allowed'],
      ),
      dict(
          testcase_name='ipv6_host_matches',
          url='https://[2001:db8::1]/store/studies/1.2',
          approved=['https://[2001:db8::1]/store'],
      ),
      dict(
          testcase_name='whitespace_trimmed_on_allowlist_entry',
          url='https://example.com/store/studies/1.2',
          approved=['  https://example.com/store  '],
      ),
      dict(
          testcase_name='skips_malformed_entry_and_matches_valid_entry',
          url='https://example.com/store/studies/1.2',
          approved=['', '/', 'https://', 'https://example.com/store'],
      ),
  )
  def test_is_approved_dicom_store_url_valid(
      self, url: str, approved: list[str]
  ):
    self.assertTrue(
        dicom_store_validation.is_approved_dicom_store_url(url, approved)
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='empty_allowlist',
          url='https://example.com/store/studies/1.2',
          approved=[],
      ),
      dict(
          testcase_name='empty_string_entry_fails_closed',
          url='https://example.com/store/studies/1.2',
          approved=[''],
      ),
      dict(
          testcase_name='slash_entry_fails_closed',
          url='https://example.com/store/studies/1.2',
          approved=['/'],
      ),
      dict(
          testcase_name='scheme_only_entry_fails_closed',
          url='https://example.com/store/studies/1.2',
          approved=['https://'],
      ),
      dict(
          testcase_name='host_prefix_extension',
          url='http://abc-evil/studies/1.2',
          approved=['http://abc'],
      ),
      dict(
          testcase_name='host_subdomain_extension',
          url='http://abc.evil.com/studies/1.2',
          approved=['http://abc'],
      ),
      dict(
          testcase_name='path_segment_prefix_extension',
          url='https://example.com/projects/allowed-evil/studies/1.2',
          approved=['https://example.com/projects/allowed'],
      ),
      dict(
          testcase_name='scheme_mismatch',
          url='http://example.com/projects/allowed/studies/1.2',
          approved=['https://example.com/projects/allowed'],
      ),
      dict(
          testcase_name='port_mismatch',
          url='https://example.com:8443/projects/allowed/studies/1.2',
          approved=['https://example.com/projects/allowed'],
      ),
      dict(
          testcase_name='dot_dot_traversal',
          url='https://example.com/projects/allowed/../secret/studies/1.2',
          approved=['https://example.com/projects/allowed'],
      ),
      dict(
          testcase_name='percent_encoded_dot_dot',
          url='https://example.com/projects/allowed/%2e%2e/secret/studies/1.2',
          approved=['https://example.com/projects/allowed'],
      ),
      dict(
          testcase_name='encoded_slash_and_dot_dot',
          url=(
              'https://example.com/projects/allowed/a%2fb/%2e%2e/%2e%2e/secret'
          ),
          approved=['https://example.com/projects/allowed'],
      ),
      dict(
          testcase_name='nested_percent_encoding_exceeding_bound',
          url=(
              'https://example.com/projects/allowed/%2525252525252e/studies/1.2'
          ),
          approved=['https://example.com/projects/allowed'],
      ),
      dict(
          testcase_name='backslash_in_candidate',
          url='https://example.com/projects/allowed\\..\\secret',
          approved=['https://example.com/projects/allowed'],
      ),
      dict(
          testcase_name='userinfo_in_candidate',
          url='https://example.com@evil.com/projects/allowed/studies/1.2',
          approved=['https://example.com/projects/allowed'],
      ),
      dict(
          testcase_name='query_in_candidate',
          url='https://example.com/projects/allowed/studies/1.2?x=1',
          approved=['https://example.com/projects/allowed'],
      ),
      dict(
          testcase_name='fragment_in_candidate',
          url='https://example.com/projects/allowed/studies/1.2#frag',
          approved=['https://example.com/projects/allowed'],
      ),
      dict(
          testcase_name='shorter_than_allowlist_prefix',
          url='https://example.com/projects',
          approved=['https://example.com/projects/allowed'],
      ),
      dict(
          testcase_name='invalid_utf8_percent_encoding_in_candidate',
          url='https://example.com/projects/allowed/%c0%ae%c0%ae/secret',
          approved=['https://example.com/projects/allowed'],
      ),
      dict(
          testcase_name='fullwidth_dot_dot_in_candidate',
          url=(
              'https://example.com/projects/allowed/%ef%bc%8e%ef%bc%8e/secret'
          ),
          approved=['https://example.com/projects/allowed'],
      ),
      dict(
          testcase_name='fullwidth_percent_dot_dot_in_candidate',
          url='https://example.com/projects/allowed/\uff052e\uff052e/secret',
          approved=['https://example.com/projects/allowed'],
      ),
      dict(
          testcase_name='unicode_format_char_in_candidate',
          url='https://example.com/projects/allowed/studies/1%e2%80%8b2',
          approved=['https://example.com/projects/allowed'],
      ),
      dict(
          testcase_name='fullwidth_slash_in_netloc',
          url='https://example.com\uff0fprojects/allowed/studies/1.2',
          approved=['https://example.com/projects/allowed'],
      ),
      dict(
          testcase_name='nfkc_space_expanding_char_in_netloc',
          url='https://example\u00a8.com/store/studies/1.2',
          approved=['https://example\u00a8.com/store'],
      ),
      dict(
          testcase_name='zero_port_in_candidate',
          url='https://example.com:0/store/studies/1.2',
          approved=['https://example.com:0/store'],
      ),
  )
  def test_is_approved_dicom_store_url_invalid(
      self, url: str, approved: list[str]
  ):
    self.assertFalse(
        dicom_store_validation.is_approved_dicom_store_url(url, approved)
    )

  def test_is_approved_dicom_store_url_skips_non_string_entries(self):
    approved: list[Any] = [None, 123, 'https://example.com/store']
    self.assertTrue(
        dicom_store_validation.is_approved_dicom_store_url(
            'https://example.com/store/studies/1.2', approved
        )
    )

  def test_validate_approved_dicom_store_none_disables_check(self):
    self.assertIsNone(
        dicom_store_validation.validate_approved_dicom_store(
            'http://any-store/studies/1.2', None
        )
    )

  def test_validate_approved_dicom_store_empty_list_raises(self):
    with self.assertRaises(data_accessor_errors.UnapprovedDicomStoreError):
      dicom_store_validation.validate_approved_dicom_store(
          _VALID_GCP_STORE, []
      )

  def test_validate_approved_dicom_store_unapproved_raises_without_logging_path(
      self,
  ):
    sensitive_url = 'https://user:secret@abc-evil/studies/1.2?token=xyz'
    mock_log_info = self.enter_context(
        mock.patch.object(cloud_logging_client, 'info', autospec=True)
    )
    with self.assertRaises(
        data_accessor_errors.UnapprovedDicomStoreError
    ) as exc_ctx:
      dicom_store_validation.validate_approved_dicom_store(
          sensitive_url, ['http://abc']
      )
    self.assertEqual(
        str(exc_ctx.exception), 'DICOM store is not in the allowed list.'
    )
    mock_log_info.assert_called_once_with(
        'DICOM store is not in the allowed list.'
    )

  def test_validate_approved_dicom_store_approved_succeeds(self):
    self.assertIsNone(
        dicom_store_validation.validate_approved_dicom_store(
            'http://abc/studies/1.2', ['http://abc']
        )
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='unset_allowlist_gcp_with_adc',
          url=f'{_VALID_GCP_STORE}/studies/1.2',
          approved_stores=None,
          uses_adc=True,
      ),
      dict(
          testcase_name='unset_allowlist_non_gcp_without_adc',
          url='https://example.com/store/studies/1.2',
          approved_stores=None,
          uses_adc=False,
      ),
      dict(
          testcase_name='allowlist_approved_non_gcp_with_adc',
          url='https://example.com/store/studies/1.2',
          approved_stores=['https://example.com/store'],
          uses_adc=True,
      ),
      dict(
          testcase_name='allowlist_approved_gcp_without_adc',
          url=f'{_VALID_GCP_STORE}/studies/1.2',
          approved_stores=[_VALID_GCP_STORE],
          uses_adc=False,
      ),
  )
  def test_validate_dicom_url_allowed(self, url, approved_stores, uses_adc):
    self.assertIsNone(
        dicom_store_validation.validate_dicom_url(
            url, approved_stores, uses_adc
        )
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='unset_allowlist_non_gcp_with_adc',
          url='https://example.com/store/studies/1.2',
          approved_stores=None,
          uses_adc=True,
          expected_error=data_accessor_errors.InvalidRequestFieldError,
      ),
      dict(
          testcase_name='allowlist_unapproved_non_gcp_without_adc',
          url='https://example.com/store/studies/1.2',
          approved_stores=['https://other.example.com/store'],
          uses_adc=False,
          expected_error=data_accessor_errors.UnapprovedDicomStoreError,
      ),
      dict(
          testcase_name='allowlist_unapproved_gcp_with_adc',
          url=f'{_VALID_GCP_STORE}/studies/1.2',
          approved_stores=['https://other.example.com/store'],
          uses_adc=True,
          expected_error=data_accessor_errors.UnapprovedDicomStoreError,
      ),
      dict(
          testcase_name='empty_allowlist_rejects_gcp_with_adc',
          url=f'{_VALID_GCP_STORE}/studies/1.2',
          approved_stores=[],
          uses_adc=True,
          expected_error=data_accessor_errors.UnapprovedDicomStoreError,
      ),
  )
  def test_validate_dicom_url_rejected(
      self, url, approved_stores, uses_adc, expected_error
  ):
    with self.assertRaises(expected_error):
      dicom_store_validation.validate_dicom_url(url, approved_stores, uses_adc)


if __name__ == '__main__':
  absltest.main()
