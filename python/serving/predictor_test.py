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

"""Tests for MedSigLIP predictor."""

import base64
from collections.abc import MutableMapping
import io
import os
import typing
from typing import Any, Mapping, Set, Union
from unittest import mock

from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
from ez_wsi_dicomweb import credential_factory
from ez_wsi_dicomweb import dicom_web_interface
from ez_wsi_dicomweb.ml_toolkit import dicom_path
import google.auth
import google.auth.credentials
import numpy as np
import PIL.Image
import pydicom
import requests_mock

from data_accessors import abstract_data_accessor
from data_accessors import data_accessor_errors
from data_accessors.utils import dicom_source_utils
from serving.serving_framework import model_runner
from serving import predictor
from ez_wsi_dicomweb.test_utils.dicom_store_mock import dicom_store_mock
from ez_wsi_dicomweb.test_utils.gcs_mock import gcs_mock


def _round_embeddings(
    data: Mapping[str, Any], ndigits: int
) -> Mapping[str, Any]:
  """Round embeddings to ndigits."""
  result = {}
  for key, value in data.items():
    if key == 'embedding':
      result[key] = [round(x, ndigits) for x in value]
    elif isinstance(value, dict):
      result[key] = _round_embeddings(value, ndigits)
    elif isinstance(value, list):
      result[key] = [
          _round_embeddings(v, ndigits) if isinstance(v, dict) else v
          for v in value
      ]
    else:
      result[key] = value
  return result


def _pc(
    x_origin: int, y_origin: int, width: int = 448, height: int = 448
) -> Mapping[str, int]:
  """Return dictionary defining of patch coordinate."""
  return {
      'x_origin': x_origin,
      'y_origin': y_origin,
      'width': width,
      'height': height,
  }


class MockModelRunner:
  """Mock embedding, return mean for each channel in patch."""

  def run_model_multiple_output(
      self, mode_input: Mapping[str, np.ndarray], model_output_keys: Set[str]
  ) -> Mapping[str, Union[np.ndarray, float]]:
    """Compute and return mock embeddings."""
    result = {}
    pixels = mode_input.get(
        predictor._PIXEL_INPUT_KEY, predictor._get_empty_image_embedding_input()
    )
    if pixels.shape[0] > 0:
      if pixels.ndim != 4:
        raise ValueError(
            f'MockModelRunner: Unexpected pixel data shape: {pixels.ndim}.'
        )
      result[predictor._IMAGE_EMBEDS_KEY] = np.mean(pixels, axis=(2, 3))
    text_embeddings = mode_input.get(
        predictor._TOKENIZED_TEXT_INPUT_KEY,
        predictor._EMPTY_TEXT_EMBEDDING_INPUT,
    )
    if text_embeddings.shape[0] > 0:
      if text_embeddings.ndim != 2:
        raise ValueError(
            'MockModelRunner: Unexpected textdata shape:'
            f' {text_embeddings.ndim}.'
        )
      result[predictor._TEXT_EMBEDS_KEY] = np.mean(
          text_embeddings, axis=1, keepdims=True
      )
    # mock temperature and bias.
    result[predictor._SCALE_KEY] = np.asarray([1.0], dtype=np.float32)
    result[predictor._BIAS_KEY] = np.asarray([0.0], dtype=np.float32)
    if not result:
      raise ValueError('MockModelRunner called with no data.')
    return {k: v for k, v in result.items() if k in model_output_keys}


_mock_model_runner = typing.cast(model_runner.ModelRunner, MockModelRunner())

_MOCK_STORE_PATH = 'https://test_store'
_MOCK_GCP_STORE_PATH = (
    'https://healthcare.googleapis.com/v1/projects/test-project'
    '/locations/us-central1/datasets/test-dataset/dicomStores/test-store'
    '/dicomWeb'
)


def _read_test_path_dcm() -> pydicom.FileDataset:
  path = os.path.join(
      os.path.dirname(__file__),
      'testdata',
      'multiframe_camelyon_challenge_image.dcm',
  )
  return pydicom.dcmread(path)


def _read_test_cxr_dcm() -> pydicom.FileDataset:
  path = os.path.join(
      os.path.dirname(__file__), 'testdata', 'encapsulated_cxr.dcm'
  )
  return pydicom.dcmread(path)


def _read_test_jpeg() -> bytes:
  path = os.path.join(os.path.dirname(__file__), 'testdata', 'image.jpeg')
  with open(path, 'rb') as infile:
    return infile.read()


_MOCK_ADC_TOKEN = 'MOCK_ADC_TOKEN'


def _mock_apply_credentials(
    headers: MutableMapping[Any, Any], token: str | None = None
) -> None:
  headers['authorization'] = f'Bearer {token or _MOCK_ADC_TOKEN}'


def _create_mock_adc_credentials() -> (
    tuple[google.auth.credentials.Credentials, str]
):
  credentials_mock = mock.create_autospec(
      google.auth.credentials.Credentials, instance=True
  )
  type(credentials_mock).token = mock.PropertyMock(return_value=_MOCK_ADC_TOKEN)
  type(credentials_mock).valid = mock.PropertyMock(return_value=True)
  type(credentials_mock).expired = mock.PropertyMock(return_value=False)
  credentials_mock.apply.side_effect = _mock_apply_credentials
  return credentials_mock, 'fake_project'


class DicomDigitalPathologyDataTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    credential_factory.clear_credential_cache()
    self.enter_context(
        flagsaver.flagsaver(worker_download_parallelism='THREAD')
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='batch_prediction_single_input',
          batch_prediction=True,
          input_data_count=1,
          expected_prediction_count=4,
      ),
      dict(
          testcase_name='parallel_prediction_single_input',
          batch_prediction=False,
          input_data_count=1,
          expected_prediction_count=4,
      ),
      dict(
          testcase_name='batch_prediction_multiple_inputs',
          batch_prediction=True,
          input_data_count=10,
          expected_prediction_count=1,
      ),
      dict(
          testcase_name='parallel_prediction_multiple_inputs',
          batch_prediction=False,
          input_data_count=10,
          expected_prediction_count=2,
      ),
  )
  def test_path_dicom_prediction_embeddings(
      self, batch_prediction, input_data_count, expected_prediction_count
  ):
    dcm = _read_test_path_dcm()
    instance_path = f'{_MOCK_STORE_PATH}/studies/{dcm.StudyInstanceUID}/series/{dcm.SeriesInstanceUID}/instances/{dcm.SOPInstanceUID}'
    mock_prediction_input = {
        'instances': [
            {
                'image': {
                    'dicomweb_uri': instance_path,
                    'patch_coordinates_list': [_pc(0, 0), _pc(1, 1)],
                }
            },
            {
                'image': {
                    'dicomweb_uri': instance_path,
                    'patch_coordinates_list': [_pc(2, 2), _pc(3, 3)],
                }
            },
        ]
    }
    with dicom_store_mock.MockDicomStores(_MOCK_STORE_PATH) as dicom_store:
      dicom_store[_MOCK_STORE_PATH].add_instance(dcm)
      with flagsaver.flagsaver(
          batch_prediction=batch_prediction,
          image_embeddings_per_batch_prediction=input_data_count,
          text_embeddings_per_batch_prediction=input_data_count,
      ):
        pred = predictor.MedSiglipPredictor()
        result = pred.predict(mock_prediction_input, _mock_model_runner)
      self.assertEqual(
          pred.last_request_model_prediction_count, expected_prediction_count
      )
      self.assertEqual(
          _round_embeddings(result, 4),
          {
              'predictions': [
                  {
                      'model_temperature': 1.0,
                      'model_bias': 0.0,
                      'input_type': 'image',
                      'patch_embeddings': [
                          {
                              'embedding': [0.5577, 0.4107, 0.6422],
                              'patch_coordinate': _pc(0, 0),
                          },
                          {
                              'embedding': [0.5565, 0.4089, 0.6414],
                              'patch_coordinate': _pc(1, 1),
                          },
                      ],
                  },
                  {
                      'model_temperature': 1.0,
                      'model_bias': 0.0,
                      'input_type': 'image',
                      'patch_embeddings': [
                          {
                              'embedding': [0.5553, 0.407, 0.6406],
                              'patch_coordinate': _pc(2, 2),
                          },
                          {
                              'embedding': [0.554, 0.4052, 0.6397],
                              'patch_coordinate': _pc(3, 3),
                          },
                      ],
                  },
              ]
          },
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='batch_prediction_single_input',
          batch_prediction=True,
          input_data_count=1,
          expected_prediction_count=3,
      ),
      dict(
          testcase_name='parallel_prediction_single_input',
          batch_prediction=False,
          input_data_count=1,
          expected_prediction_count=3,
      ),
      dict(
          testcase_name='batch_prediction_multiple_input',
          batch_prediction=True,
          input_data_count=10,
          expected_prediction_count=1,
      ),
      dict(
          testcase_name='parallel_prediction_multiple_input',
          batch_prediction=False,
          input_data_count=10,
          expected_prediction_count=2,
      ),
  )
  def test_jpeg_image_embeddings(
      self, batch_prediction, input_data_count, expected_prediction_count
  ):
    base64_jpeg = base64.b64encode(_read_test_jpeg()).decode('utf-8')
    mock_prediction_input = {
        'instances': [
            {'image': {'input_bytes': base64_jpeg}},
            {
                'image': {
                    'input_bytes': base64_jpeg,
                    'patch_coordinates_list': [
                        _pc(2, 2, 10, 10),
                        _pc(3, 3, 10, 10),
                    ],
                }
            },
        ]
    }
    with flagsaver.flagsaver(
        batch_prediction=batch_prediction,
        image_embeddings_per_batch_prediction=input_data_count,
        text_embeddings_per_batch_prediction=input_data_count,
    ):
      pred = predictor.MedSiglipPredictor()
      result = pred.predict(mock_prediction_input, _mock_model_runner)
    self.assertEqual(
        pred.last_request_model_prediction_count, expected_prediction_count
    )
    self.assertEqual(
        _round_embeddings(result, 4),
        {
            'predictions': [
                {
                    'model_temperature': 1.0,
                    'model_bias': 0.0,
                    'input_type': 'image',
                    'embedding': [0.2801, 0.2639, 0.2785],
                },
                {
                    'model_temperature': 1.0,
                    'model_bias': 0.0,
                    'input_type': 'image',
                    'patch_embeddings': [
                        {
                            'embedding': [1.0, 1.0, 1.0],
                            'patch_coordinate': _pc(2, 2, 10, 10),
                        },
                        {
                            'embedding': [1.0, 0.9984, 0.9992],
                            'patch_coordinate': _pc(3, 3, 10, 10),
                        },
                    ],
                },
            ]
        },
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='batch_prediction_single_input',
          batch_prediction=True,
          input_data_count=1,
          expected_prediction_count=4,
      ),
      dict(
          testcase_name='parallel_prediction_single_input',
          batch_prediction=False,
          input_data_count=1,
          expected_prediction_count=4,
      ),
      dict(
          testcase_name='batch_prediction_multiple_input',
          batch_prediction=True,
          input_data_count=10,
          expected_prediction_count=1,
      ),
      dict(
          testcase_name='parallel_prediction_multiple_input',
          batch_prediction=False,
          input_data_count=10,
          expected_prediction_count=2,
      ),
  )
  def test_cxr_dicom_embeddings(
      self, batch_prediction, input_data_count, expected_prediction_count
  ):
    dcm = _read_test_cxr_dcm()
    instance_path = f'{_MOCK_STORE_PATH}/studies/{dcm.StudyInstanceUID}/series/{dcm.SeriesInstanceUID}/instances/{dcm.SOPInstanceUID}'
    mock_prediction_input = {
        'instances': [
            {
                'image': {
                    'dicomweb_uri': instance_path,
                    'patch_coordinates_list': [_pc(0, 0), _pc(1, 1)],
                }
            },
            {
                'image': {
                    'dicomweb_uri': instance_path,
                    'patch_coordinates_list': [_pc(2, 2), _pc(3, 3)],
                }
            },
        ]
    }
    with dicom_store_mock.MockDicomStores(_MOCK_STORE_PATH) as dicom_store:
      dicom_store[_MOCK_STORE_PATH].add_instance(dcm)
      with flagsaver.flagsaver(
          batch_prediction=batch_prediction,
          image_embeddings_per_batch_prediction=input_data_count,
          text_embeddings_per_batch_prediction=input_data_count,
      ):
        pred = predictor.MedSiglipPredictor()
        result = pred.predict(mock_prediction_input, _mock_model_runner)
      self.assertEqual(
          pred.last_request_model_prediction_count, expected_prediction_count
      )
      self.assertEqual(
          _round_embeddings(result, 4),
          {
              'predictions': [
                  {
                      'model_temperature': 1.0,
                      'model_bias': 0.0,
                      'input_type': 'image',
                      'patch_embeddings': [
                          {
                              'embedding': [-0.5749, -0.5749, -0.5749],
                              'patch_coordinate': _pc(0, 0),
                          },
                          {
                              'embedding': [-0.5715, -0.5715, -0.5715],
                              'patch_coordinate': _pc(1, 1),
                          },
                      ],
                  },
                  {
                      'model_temperature': 1.0,
                      'model_bias': 0.0,
                      'input_type': 'image',
                      'patch_embeddings': [
                          {
                              'embedding': [-0.5681, -0.5681, -0.5681],
                              'patch_coordinate': _pc(2, 2),
                          },
                          {
                              'embedding': [-0.5646, -0.5646, -0.5646],
                              'patch_coordinate': _pc(3, 3),
                          },
                      ],
                  },
              ]
          },
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='batch_prediction_single_input',
          batch_prediction=True,
          input_data_count=1,
          expected_prediction_count=2,
      ),
      dict(
          testcase_name='parallel_prediction_single_input',
          batch_prediction=False,
          input_data_count=1,
          expected_prediction_count=2,
      ),
      dict(
          testcase_name='batch_prediction_multiple_input',
          batch_prediction=True,
          input_data_count=10,
          expected_prediction_count=1,
      ),
      dict(
          testcase_name='parallel_prediction_multiple_input',
          batch_prediction=False,
          input_data_count=10,
          expected_prediction_count=2,
      ),
  )
  def test_text_prediction_embeddings(
      self, batch_prediction, input_data_count, expected_prediction_count
  ):
    mock_prediction_input = {
        'instances': [{'text': 'test_text_1'}, {'text': 'test_text_2'}]
    }
    with flagsaver.flagsaver(
        batch_prediction=batch_prediction,
        image_embeddings_per_batch_prediction=input_data_count,
        text_embeddings_per_batch_prediction=input_data_count,
    ):
      pred = predictor.MedSiglipPredictor()
      result = pred.predict(mock_prediction_input, _mock_model_runner)
    self.assertEqual(
        pred.last_request_model_prediction_count, expected_prediction_count
    )
    self.assertEqual(
        _round_embeddings(result, 4),
        {
            'predictions': [
                {
                    'model_temperature': 1.0,
                    'model_bias': 0.0,
                    'input_type': 'text',
                    'embedding': [155.0156],
                },
                {
                    'model_temperature': 1.0,
                    'model_bias': 0.0,
                    'input_type': 'text',
                    'embedding': [153.0469],
                },
            ]
        },
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='batch_prediction',
          batch_prediction=True,
      ),
      dict(
          testcase_name='parallel_prediction',
          batch_prediction=False,
      ),
  )
  def test_embedd_very_long_text_clips_input_text(self, batch_prediction):
    mock_prediction_input = {
        'instances': [{'text': f'{' '.join([str(i) for i in range(1000)])}'}]
    }
    with flagsaver.flagsaver(batch_prediction=batch_prediction):
      pred = predictor.MedSiglipPredictor()
      result = pred.predict(mock_prediction_input, _mock_model_runner)
    self.assertEqual(pred.last_request_model_prediction_count, 1)
    self.assertEqual(
        _round_embeddings(result, 4),
        {
            'predictions': [
                {
                    'model_temperature': 1.0,
                    'model_bias': 0.0,
                    'input_type': 'text',
                    'embedding': [3283.0312],
                },
            ]
        },
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='batch_prediction_single_input',
          batch_prediction=True,
          input_data_count=1,
          expected_count=3,
      ),
      dict(
          testcase_name='parallel_prediction_single_input',
          batch_prediction=False,
          input_data_count=1,
          expected_count=5,
      ),
      dict(
          testcase_name='batch_prediction_multi_input',
          batch_prediction=True,
          input_data_count=10,
          expected_count=1,
      ),
      dict(
          testcase_name='parallel_prediction_multi_input',
          batch_prediction=False,
          input_data_count=10,
          expected_count=4,
      ),
  )
  def test_image_and_text_prediction_embeddings(
      self, batch_prediction, input_data_count, expected_count
  ):
    dcm = _read_test_path_dcm()
    instance_path = f'{_MOCK_STORE_PATH}/studies/{dcm.StudyInstanceUID}/series/{dcm.SeriesInstanceUID}/instances/{dcm.SOPInstanceUID}'
    with dicom_store_mock.MockDicomStores(_MOCK_STORE_PATH) as dicom_store:
      dicom_store[_MOCK_STORE_PATH].add_instance(dcm)
      mock_prediction_input = {
          'instances': [
              {'text': 'test_text_1'},
              {
                  'image': {
                      'dicomweb_uri': instance_path,
                      'patch_coordinates_list': [_pc(0, 0), _pc(1, 1)],
                  }
              },
              {'text': 'test_text_2'},
              {
                  'image': {
                      'dicomweb_uri': instance_path,
                  }
              },
          ]
      }
      with flagsaver.flagsaver(
          batch_prediction=batch_prediction,
          image_embeddings_per_batch_prediction=input_data_count,
          text_embeddings_per_batch_prediction=input_data_count,
      ):
        pred = predictor.MedSiglipPredictor()
        result = pred.predict(mock_prediction_input, _mock_model_runner)
      self.assertEqual(pred.last_request_model_prediction_count, expected_count)
      self.assertEqual(
          _round_embeddings(result, 4),
          {
              'predictions': [
                  {
                      'model_temperature': 1.0,
                      'model_bias': 0.0,
                      'input_type': 'text',
                      'embedding': [155.0156],
                  },
                  {
                      'model_temperature': 1.0,
                      'model_bias': 0.0,
                      'input_type': 'image',
                      'patch_embeddings': [
                          {
                              'embedding': [0.5577, 0.4107, 0.6422],
                              'patch_coordinate': _pc(0, 0),
                          },
                          {
                              'embedding': [0.5565, 0.4089, 0.6414],
                              'patch_coordinate': _pc(1, 1),
                          },
                      ],
                  },
                  {
                      'model_temperature': 1.0,
                      'model_bias': 0.0,
                      'input_type': 'text',
                      'embedding': [153.0469],
                  },
                  {
                      'model_temperature': 1.0,
                      'model_bias': 0.0,
                      'input_type': 'image',
                      'embedding': [-0.0119, -0.0821, 0.0252],
                  },
              ]
          },
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='buffered_images',
          mock_prediction_input={
              'instances': [
                  {'text': 'test_text_1'},
                  {'text': 'test_text_2'},
                  {
                      'image': {
                          'gcs_uri': 'gs://earth/test.dcm',
                          'patch_coordinates_list': [_pc(0, 0), _pc(1, 1)],
                      }
                  },
                  {
                      'image': {
                          'gcs_uri': 'gs://earth/test.dcm',
                      }
                  },
              ]
          },
          expected_result={
              'predictions': [
                  {
                      'model_temperature': 1.0,
                      'model_bias': 0.0,
                      'input_type': 'text',
                      'embedding': [155.0156],
                  },
                  {
                      'model_temperature': 1.0,
                      'model_bias': 0.0,
                      'input_type': 'text',
                      'embedding': [153.0469],
                  },
                  {
                      'model_temperature': 1.0,
                      'model_bias': 0.0,
                      'input_type': 'image',
                      'patch_embeddings': [
                          {
                              'embedding': [0.5577, 0.4107, 0.6422],
                              'patch_coordinate': _pc(0, 0),
                          },
                          {
                              'embedding': [0.5565, 0.4089, 0.6414],
                              'patch_coordinate': _pc(1, 1),
                          },
                      ],
                  },
                  {
                      'model_temperature': 1.0,
                      'model_bias': 0.0,
                      'input_type': 'image',
                      'embedding': [-0.0119, -0.0821, 0.0252],
                  },
              ]
          },
      ),
      dict(
          testcase_name='buffered_text',
          mock_prediction_input={
              'instances': [
                  {
                      'image': {
                          'gcs_uri': 'gs://earth/test.dcm',
                          'patch_coordinates_list': [_pc(0, 0), _pc(1, 1)],
                      }
                  },
                  {
                      'image': {
                          'gcs_uri': 'gs://earth/test.dcm',
                      }
                  },
                  {
                      'text': 'test_text_1',
                  },
                  {
                      'text': 'test_text_2',
                  },
              ]
          },
          expected_result={
              'predictions': [
                  {
                      'model_temperature': 1.0,
                      'model_bias': 0.0,
                      'input_type': 'image',
                      'patch_embeddings': [
                          {
                              'embedding': [0.5577, 0.4107, 0.6422],
                              'patch_coordinate': _pc(0, 0),
                          },
                          {
                              'embedding': [0.5565, 0.4089, 0.6414],
                              'patch_coordinate': _pc(1, 1),
                          },
                      ],
                  },
                  {
                      'model_temperature': 1.0,
                      'model_bias': 0.0,
                      'input_type': 'image',
                      'embedding': [-0.0119, -0.0821, 0.0252],
                  },
                  {
                      'model_temperature': 1.0,
                      'model_bias': 0.0,
                      'input_type': 'text',
                      'embedding': [155.0156],
                  },
                  {
                      'model_temperature': 1.0,
                      'model_bias': 0.0,
                      'input_type': 'text',
                      'embedding': [153.0469],
                  },
              ]
          },
      ),
  )
  @flagsaver.flagsaver(
      batch_prediction=True,
      image_embeddings_per_batch_prediction=1,
      text_embeddings_per_batch_prediction=1,
  )
  def test_buffered_prediction_embeddings_results_are_ordered_correctly(
      self, mock_prediction_input, expected_result
  ):
    dcm = _read_test_path_dcm()
    temp_dir = self.create_tempdir()
    dcm.save_as(os.path.join(temp_dir.full_path, 'test.dcm'))
    with gcs_mock.GcsMock({'earth': temp_dir}):
      pred = predictor.MedSiglipPredictor()
      results = pred.predict(mock_prediction_input, _mock_model_runner)
      self.assertEqual(_round_embeddings(results, 4), expected_result)
      self.assertEqual(pred.last_request_model_prediction_count, 3)

  @parameterized.named_parameters(
      dict(
          testcase_name='batch_prediction',
          batch_prediction=True,
      ),
      dict(
          testcase_name='parallel_prediction',
          batch_prediction=False,
      ),
  )
  def test_data_accessor_error(self, batch_prediction):
    mock_prediction_input = {
        'instances': [
            {
                'image': {
                    'gcs_uri': 'gs://earth/test.dcm',
                }
            }
        ]
    }
    with gcs_mock.GcsMock():
      with flagsaver.flagsaver(batch_prediction=batch_prediction):
        pred = predictor.MedSiglipPredictor()
        result = pred.predict(mock_prediction_input, _mock_model_runner)
      result['predictions'][0]['error']['description'] = ''
      self.assertEqual(
          result,
          {
              'predictions': [
                  {'error': {'code': 'HTTP_ERROR', 'description': ''}}
              ],
          },
      )
      self.assertEqual(pred.last_request_model_prediction_count, 0)

  @parameterized.named_parameters(
      dict(
          testcase_name='request_is_not_a_dict',
          mock_input=[],
      ),
      dict(
          testcase_name='request_is_missing_instances',
          mock_input={},
      ),
      dict(
          testcase_name='instancees_not_a_list',
          mock_input={'instances': 'foo'},
      ),
      dict(
          testcase_name='instance_not_contain_dict',
          mock_input={'instances': ['foo']},
      ),
      dict(
          testcase_name='unrecognized_request_instance',
          mock_input={'instances': [{'foo': {}}]},
      ),
      dict(
          testcase_name='image_instance_is_not_a_dict',
          mock_input={'instances': [{'image': []}]},
      ),
      dict(
          testcase_name='unrecognized_image_instance',
          mock_input={'instances': [{'image': {'foo': {}}}]},
      ),
  )
  @flagsaver.flagsaver(batch_prediction=True)
  def test_invalid_instance_input_format(self, mock_input):
    pred = predictor.MedSiglipPredictor()
    result = pred.predict(mock_input, _mock_model_runner)
    self.assertEqual(
        result,
        {
            'error': 'INVALID_REQUEST_FIELD_ERROR',
        },
    )
    self.assertEqual(pred.last_request_model_prediction_count, 0)

  @flagsaver.flagsaver(batch_prediction=True, max_embeddings_per_request=3)
  def test_requested_embeddings_exceeds_max_per_request_returns_error(self):
    dcm = _read_test_path_dcm()
    instance_path = f'{_MOCK_STORE_PATH}/studies/{dcm.StudyInstanceUID}/series/{dcm.SeriesInstanceUID}/instances/{dcm.SOPInstanceUID}'
    mock_prediction_input = {
        'instances': [
            {
                'image': {
                    'dicomweb_uri': instance_path,
                    'patch_coordinates_list': [_pc(0, 0), _pc(1, 1)],
                }
            },
            {
                'image': {
                    'dicomweb_uri': instance_path,
                    'patch_coordinates_list': [_pc(2, 2), _pc(3, 3)],
                }
            },
        ]
    }
    with dicom_store_mock.MockDicomStores(_MOCK_STORE_PATH) as dicom_store:
      dicom_store[_MOCK_STORE_PATH].add_instance(dcm)
      pred = predictor.MedSiglipPredictor()
      result = pred.predict(mock_prediction_input, _mock_model_runner)
      self.assertEqual(pred.last_request_model_prediction_count, 0)
      self.assertEqual(result, {'error': 'TOO_MANY_PATCHES_ERROR'})

  @flagsaver.flagsaver(batch_prediction=True, max_embeddings_per_request=-1)
  def test_requested_embeddings_prediction_limit_disabled_succeeds(self):
    dcm = _read_test_path_dcm()
    instance_path = f'{_MOCK_STORE_PATH}/studies/{dcm.StudyInstanceUID}/series/{dcm.SeriesInstanceUID}/instances/{dcm.SOPInstanceUID}'
    mock_prediction_input = {
        'instances': [
            {
                'image': {
                    'dicomweb_uri': instance_path,
                    'patch_coordinates_list': [_pc(0, 0), _pc(1, 1)],
                }
            },
            {
                'image': {
                    'dicomweb_uri': instance_path,
                    'patch_coordinates_list': [_pc(2, 2), _pc(3, 3)],
                }
            },
        ]
    }
    with dicom_store_mock.MockDicomStores(_MOCK_STORE_PATH) as dicom_store:
      dicom_store[_MOCK_STORE_PATH].add_instance(dcm)
      pred = predictor.MedSiglipPredictor()
      result = pred.predict(mock_prediction_input, _mock_model_runner)
      self.assertEqual(pred.last_request_model_prediction_count, 1)
      self.assertEqual(
          _round_embeddings(result, 4),
          {
              'predictions': [
                  {
                      'input_type': 'image',
                      'patch_embeddings': [
                          {
                              'embedding': [0.5577, 0.4107, 0.6422],
                              'patch_coordinate': _pc(0, 0),
                          },
                          {
                              'embedding': [0.5565, 0.4089, 0.6414],
                              'patch_coordinate': _pc(1, 1),
                          },
                      ],
                      'model_temperature': 1.0,
                      'model_bias': 0.0,
                  },
                  {
                      'input_type': 'image',
                      'patch_embeddings': [
                          {
                              'embedding': [0.5553, 0.4070, 0.6406],
                              'patch_coordinate': _pc(2, 2),
                          },
                          {
                              'embedding': [0.5540, 0.4052, 0.6397],
                              'patch_coordinate': _pc(3, 3),
                          },
                      ],
                      'model_temperature': 1.0,
                      'model_bias': 0.0,
                  },
              ]
          },
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='batch_prediction',
          batch_prediction=True,
      ),
      dict(
          testcase_name='parallel_prediction',
          batch_prediction=False,
      ),
  )
  def test_read_32bit_png_from_gcs(self, batch_prediction):
    with io.BytesIO(_read_test_jpeg()) as f:
      with PIL.Image.open(f) as img:
        img_bytes = np.asarray(img)
      img_shape = list(img_bytes.shape)
      img_shape[-1] = 4
      png_bytes = np.zeros(img_shape, dtype=np.uint8)
      png_bytes[:, :, :3] = img_bytes[...]
      png_bytes[:, :, 3] = 125
    temp_dir = self.create_tempdir()
    temp_png_path = os.path.join(temp_dir.full_path, 'test.png')
    mock_prediction_input = {
        'instances': [
            {'image': {'gcs_uri': 'gs://earth/test.png'}},
        ]
    }
    with PIL.Image.fromarray(png_bytes) as img:
      img.save(temp_png_path)
    with gcs_mock.GcsMock({'earth': temp_dir}):
      with flagsaver.flagsaver(batch_prediction=batch_prediction):
        pred = predictor.MedSiglipPredictor()
        result = pred.predict(mock_prediction_input, _mock_model_runner)
      self.assertEqual(
          _round_embeddings(result, 4),
          {
              'predictions': [{
                  'embedding': [0.2801, 0.2639, 0.2785],
                  'input_type': 'image',
                  'model_temperature': 1.0,
                  'model_bias': 0.0,
              }]
          },
      )
      self.assertEqual(pred.last_request_model_prediction_count, 1)

  @parameterized.named_parameters(
      dict(
          testcase_name='batch_prediction',
          batch_prediction=True,
      ),
      dict(
          testcase_name='parallel_prediction',
          batch_prediction=False,
      ),
  )
  def test_read_32bit_png_inline(self, batch_prediction):
    with io.BytesIO(_read_test_jpeg()) as f:
      with PIL.Image.open(f) as img:
        img_bytes = np.asarray(img)
      img_shape = list(img_bytes.shape)
      img_shape[-1] = 4
      png_bytes = np.zeros(img_shape, dtype=np.uint8)
      png_bytes[:, :, :3] = img_bytes[...]
      png_bytes[:, :, 3] = 125
    with io.BytesIO() as outfile:
      with PIL.Image.fromarray(png_bytes) as img:
        img.save(outfile, format='PNG')
      png_bytes = outfile.getvalue()
    mock_prediction_input = {
        'instances': [
            {
                'image': {
                    'input_bytes': base64.b64encode(png_bytes).decode('utf-8')
                }
            },
        ]
    }
    with flagsaver.flagsaver(batch_prediction=batch_prediction):
      pred = predictor.MedSiglipPredictor()
      result = pred.predict(mock_prediction_input, _mock_model_runner)
    self.assertEqual(
        _round_embeddings(result, 4),
        {
            'predictions': [{
                'embedding': [0.2801, 0.2639, 0.2785],
                'input_type': 'image',
                'model_temperature': 1.0,
                'model_bias': 0.0,
            }]
        },
    )
    self.assertEqual(pred.last_request_model_prediction_count, 1)

  @parameterized.named_parameters(
      dict(
          testcase_name='batch_prediction_from_url_string',
          batch_prediction=True,
          image_url='http://earth.com/image.jpeg',
      ),
      dict(
          testcase_name='parallel_prediction_from_url_string',
          batch_prediction=False,
          image_url='http://earth.com/image.jpeg',
      ),
      dict(
          testcase_name='batch_prediction_from_url_dict',
          batch_prediction=True,
          image_url={'url': 'http://earth.com/image.jpeg'},
      ),
      dict(
          testcase_name='parallel_prediction_from_url_dict',
          batch_prediction=False,
          image_url={'url': 'http://earth.com/image.jpeg'},
      ),
  )
  def test_http_image_prediction(self, batch_prediction, image_url):
    mock_prediction_input = {
        'instances': [
            {'image': {'image_url': image_url}},
        ]
    }
    with requests_mock.Mocker() as m:
      m.get('http://earth.com/image.jpeg', content=_read_test_jpeg())
      with flagsaver.flagsaver(batch_prediction=batch_prediction):
        pred = predictor.MedSiglipPredictor()
        result = pred.predict(mock_prediction_input, _mock_model_runner)
      self.assertEqual(
          _round_embeddings(result, 4),
          {
              'predictions': [{
                  'embedding': [0.2801, 0.2639, 0.2785],
                  'input_type': 'image',
                  'model_temperature': 1.0,
                  'model_bias': 0.0,
              }]
          },
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='url_string_no_auth',
          image_instance={'image_url': 'http://earth.com/image.jpeg'},
          expected_auth_header=None,
      ),
      dict(
          testcase_name='url_string_token_passthrough',
          image_instance={
              'image_url': 'http://earth.com/image.jpeg',
              'access_credential': 'user_token',
          },
          expected_auth_header='Bearer user_token',
      ),
      dict(
          testcase_name='url_dict_token_passthrough',
          image_instance={
              'image_url': {'url': 'http://earth.com/image.jpeg'},
              'access_credential': 'user_token',
          },
          expected_auth_header='Bearer user_token',
      ),
  )
  def test_http_image_prediction_credentials(
      self, image_instance, expected_auth_header
  ):
    mock_prediction_input = {'instances': [{'image': image_instance}]}
    mock_default = self.enter_context(
        mock.patch.object(
            google.auth,
            'default',
            autospec=True,
            return_value=_create_mock_adc_credentials(),
        )
    )

    with requests_mock.Mocker() as m:
      m.get('http://earth.com/image.jpeg', content=_read_test_jpeg())
      pred = predictor.MedSiglipPredictor()
      result = pred.predict(mock_prediction_input, _mock_model_runner)

    self.assertEqual(
        _round_embeddings(result, 4),
        {
            'predictions': [{
                'embedding': [0.2801, 0.2639, 0.2785],
                'input_type': 'image',
                'model_temperature': 1.0,
                'model_bias': 0.0,
            }]
        },
    )
    self.assertIsNotNone(m.last_request)
    self.assertEqual(
        m.last_request.headers.get('authorization'), expected_auth_header
    )
    mock_default.assert_not_called()

  @parameterized.named_parameters(
      dict(
          testcase_name='url_string',
          image_instance={
              'image_url': 'http://earth.com/image.jpeg',
              'access_credential': 'application_default',
          },
      ),
      dict(
          testcase_name='url_dict',
          image_instance={
              'image_url': {'url': 'http://earth.com/image.jpeg'},
              'access_credential': 'application_default',
          },
      ),
  )
  def test_http_image_prediction_application_default_returns_error(
      self, image_instance
  ):
    mock_prediction_input = {'instances': [{'image': image_instance}]}
    mock_default = self.enter_context(
        mock.patch.object(
            google.auth,
            'default',
            autospec=True,
            return_value=_create_mock_adc_credentials(),
        )
    )

    with requests_mock.Mocker() as m:
      m.get('http://earth.com/image.jpeg', content=_read_test_jpeg())
      pred = predictor.MedSiglipPredictor()
      result = pred.predict(mock_prediction_input, _mock_model_runner)

    self.assertEqual(result, {'error': 'INVALID_REQUEST_FIELD_ERROR'})
    self.assertEqual(pred.last_request_model_prediction_count, 0)
    self.assertEmpty(m.request_history)
    mock_default.assert_not_called()

  def test_gcs_image_prediction_uses_adc(self):
    temp_dir = self.create_tempdir()
    with open(os.path.join(temp_dir.full_path, 'test.jpeg'), 'wb') as f:
      f.write(_read_test_jpeg())
    mock_prediction_input = {
        'instances': [{
            'image': {
                'gcs_uri': 'gs://earth/test.jpeg',
                'access_credential': 'application_default',
            }
        }]
    }
    mock_default = self.enter_context(
        mock.patch.object(
            google.auth,
            'default',
            autospec=True,
            return_value=_create_mock_adc_credentials(),
        )
    )

    with gcs_mock.GcsMock({'earth': temp_dir}):
      pred = predictor.MedSiglipPredictor()
      result = pred.predict(mock_prediction_input, _mock_model_runner)

    self.assertEqual(
        _round_embeddings(result, 4),
        {
            'predictions': [{
                'embedding': [0.2801, 0.2639, 0.2785],
                'input_type': 'image',
                'model_temperature': 1.0,
                'model_bias': 0.0,
            }]
        },
    )
    mock_default.assert_called_once()

  @parameterized.named_parameters(
      dict(
          testcase_name='unset_allowlist_gcp_adc_cxr',
          approved_stores=None,
          store_path=_MOCK_GCP_STORE_PATH,
          access_credential='application_default',
          is_wsi=False,
          expected_adc_called=True,
          expected_auth_header=f'Bearer {_MOCK_ADC_TOKEN}',
      ),
      dict(
          testcase_name='unset_allowlist_gcp_adc_wsi',
          approved_stores=None,
          store_path=_MOCK_GCP_STORE_PATH,
          access_credential='application_default',
          is_wsi=True,
          expected_adc_called=True,
          expected_auth_header=f'Bearer {_MOCK_ADC_TOKEN}',
      ),
      dict(
          testcase_name='unset_allowlist_non_gcp_user_token_cxr',
          approved_stores=None,
          store_path=_MOCK_STORE_PATH,
          access_credential='user_token',
          is_wsi=False,
          expected_adc_called=False,
          expected_auth_header='Bearer user_token',
      ),
      dict(
          testcase_name='unset_allowlist_non_gcp_no_auth_wsi',
          approved_stores=None,
          store_path=_MOCK_STORE_PATH,
          access_credential='',
          is_wsi=True,
          expected_adc_called=False,
          expected_auth_header=None,
      ),
      dict(
          testcase_name='allowlist_approved_non_gcp_adc_cxr',
          approved_stores=[_MOCK_STORE_PATH],
          store_path=_MOCK_STORE_PATH,
          access_credential='application_default',
          is_wsi=False,
          expected_adc_called=True,
          expected_auth_header=f'Bearer {_MOCK_ADC_TOKEN}',
      ),
      dict(
          testcase_name='allowlist_approved_non_gcp_adc_wsi',
          approved_stores=[_MOCK_STORE_PATH],
          store_path=_MOCK_STORE_PATH,
          access_credential='application_default',
          is_wsi=True,
          expected_adc_called=True,
          expected_auth_header=f'Bearer {_MOCK_ADC_TOKEN}',
      ),
      dict(
          testcase_name='allowlist_approved_gcp_adc_cxr',
          approved_stores=[_MOCK_GCP_STORE_PATH],
          store_path=_MOCK_GCP_STORE_PATH,
          access_credential='application_default',
          is_wsi=False,
          expected_adc_called=True,
          expected_auth_header=f'Bearer {_MOCK_ADC_TOKEN}',
      ),
  )
  def test_dicom_image_prediction_auth_and_allowlist_allowed(
      self,
      approved_stores,
      store_path,
      access_credential,
      is_wsi,
      expected_adc_called,
      expected_auth_header,
  ):
    dcm = _read_test_path_dcm() if is_wsi else _read_test_cxr_dcm()
    instance_path = (
        f'{store_path}/studies/{dcm.StudyInstanceUID}'
        f'/series/{dcm.SeriesInstanceUID}/instances/{dcm.SOPInstanceUID}'
    )
    image_instance: dict[str, Any] = {'dicomweb_uri': instance_path}
    if access_credential:
      image_instance['access_credential'] = access_credential
    mock_prediction_input = {'instances': [{'image': image_instance}]}
    mock_default = self.enter_context(
        mock.patch.object(
            google.auth,
            'default',
            autospec=True,
            return_value=_create_mock_adc_credentials(),
        )
    )
    read_tokens = (
        [expected_auth_header] if expected_auth_header is not None else None
    )

    with (
        requests_mock.Mocker() as m,
        dicom_store_mock.MockDicomStores(
            store_path,
            mock_credential=False,
            mock_request=m,
            read_auth_bearer_tokens=read_tokens,
        ) as dicom_store,
        flagsaver.flagsaver(approved_dicom_store_source_list=approved_stores),
    ):
      dicom_store[store_path].add_instance(dcm)
      pred = predictor.MedSiglipPredictor()
      result = pred.predict(mock_prediction_input, _mock_model_runner)

    self.assertIn('embedding', result['predictions'][0])
    self.assertEqual(mock_default.called, expected_adc_called)
    self.assertNotEmpty(m.request_history)
    if expected_auth_header is not None:
      self.assertEqual(
          m.request_history[0].headers.get('authorization'),
          expected_auth_header,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='unset_allowlist_non_gcp_adc_cxr',
          approved_stores=None,
          store_path=_MOCK_STORE_PATH,
          access_credential='application_default',
          is_wsi=False,
          expected_error='INVALID_REQUEST_FIELD_ERROR',
      ),
      dict(
          testcase_name='unset_allowlist_non_gcp_adc_wsi',
          approved_stores=None,
          store_path=_MOCK_STORE_PATH,
          access_credential='application_default',
          is_wsi=True,
          expected_error='INVALID_REQUEST_FIELD_ERROR',
      ),
      dict(
          testcase_name='unset_allowlist_regional_gcp_adc_cxr',
          approved_stores=None,
          store_path=(
              'https://us-central1-healthcare.googleapis.com/v1/projects/p'
              '/locations/us-central1/datasets/d/dicomStores/s/dicomWeb'
          ),
          access_credential='application_default',
          is_wsi=False,
          expected_error='INVALID_REQUEST_FIELD_ERROR',
      ),
      dict(
          testcase_name='allowlist_unapproved_non_gcp_adc_cxr',
          approved_stores=['https://other_store'],
          store_path=_MOCK_STORE_PATH,
          access_credential='application_default',
          is_wsi=False,
          expected_error='UNAPPROVED_DICOM_STORE_ERROR',
      ),
      dict(
          testcase_name='allowlist_unapproved_non_gcp_user_token_cxr',
          approved_stores=['https://other_store'],
          store_path=_MOCK_STORE_PATH,
          access_credential='user_token',
          is_wsi=False,
          expected_error='UNAPPROVED_DICOM_STORE_ERROR',
      ),
      dict(
          testcase_name='allowlist_unapproved_non_gcp_no_auth_wsi',
          approved_stores=['https://other_store'],
          store_path=_MOCK_STORE_PATH,
          access_credential='',
          is_wsi=True,
          expected_error='UNAPPROVED_DICOM_STORE_ERROR',
      ),
      dict(
          testcase_name='allowlist_unapproved_gcp_adc_cxr',
          approved_stores=['https://other_store'],
          store_path=_MOCK_GCP_STORE_PATH,
          access_credential='application_default',
          is_wsi=False,
          expected_error='UNAPPROVED_DICOM_STORE_ERROR',
      ),
      dict(
          testcase_name='allowlist_empty_blocks_gcp_adc',
          approved_stores=[],
          store_path=_MOCK_GCP_STORE_PATH,
          access_credential='application_default',
          is_wsi=False,
          expected_error='UNAPPROVED_DICOM_STORE_ERROR',
      ),
      dict(
          testcase_name='allowlist_prefix_extension_blocked',
          approved_stores=['https://test'],
          store_path=_MOCK_STORE_PATH,
          access_credential='application_default',
          is_wsi=False,
          expected_error='UNAPPROVED_DICOM_STORE_ERROR',
      ),
  )
  def test_dicom_image_prediction_auth_and_allowlist_blocked(
      self,
      approved_stores,
      store_path,
      access_credential,
      is_wsi,
      expected_error,
  ):
    dcm = _read_test_path_dcm() if is_wsi else _read_test_cxr_dcm()
    instance_path = (
        f'{store_path}/studies/{dcm.StudyInstanceUID}'
        f'/series/{dcm.SeriesInstanceUID}/instances/{dcm.SOPInstanceUID}'
    )
    image_instance: dict[str, Any] = {'dicomweb_uri': instance_path}
    if access_credential:
      image_instance['access_credential'] = access_credential
    mock_prediction_input = {'instances': [{'image': image_instance}]}
    mock_default = self.enter_context(
        mock.patch.object(
            google.auth,
            'default',
            autospec=True,
            return_value=_create_mock_adc_credentials(),
        )
    )

    with (
        requests_mock.Mocker() as m,
        dicom_store_mock.MockDicomStores(
            store_path,
            mock_credential=False,
            mock_request=m,
        ) as dicom_store,
        flagsaver.flagsaver(approved_dicom_store_source_list=approved_stores),
    ):
      dicom_store[store_path].add_instance(dcm)
      pred = predictor.MedSiglipPredictor()
      result = pred.predict(mock_prediction_input, _mock_model_runner)

    self.assertEqual(result, {'error': expected_error})
    self.assertEqual(pred.last_request_model_prediction_count, 0)
    self.assertEmpty(m.request_history)
    mock_default.assert_not_called()

  @parameterized.named_parameters(
      dict(
          testcase_name='unset_allowlist_adc_non_gcp_bulkdata_url',
          approved_stores=None,
          store_path=_MOCK_GCP_STORE_PATH,
          access_credential='application_default',
          metadata_path_url=None,
          bulkdata_url='https://evil.example.com/bulkdata/icc',
          expected_error='INVALID_REQUEST_FIELD_ERROR',
      ),
      dict(
          testcase_name='allowlist_unapproved_bulkdata_url',
          approved_stores=[_MOCK_STORE_PATH],
          store_path=_MOCK_STORE_PATH,
          access_credential='user_token',
          metadata_path_url=None,
          bulkdata_url='https://evil.example.com/bulkdata/icc',
          expected_error='UNAPPROVED_DICOM_STORE_ERROR',
      ),
      dict(
          testcase_name='unset_allowlist_adc_non_gcp_metadata_path',
          approved_stores=None,
          store_path=_MOCK_GCP_STORE_PATH,
          access_credential='application_default',
          metadata_path_url=(
              'https://evil.example.com/studies/1.2/series/3.4/instances/5.6'
          ),
          bulkdata_url='',
          expected_error='INVALID_REQUEST_FIELD_ERROR',
      ),
      dict(
          testcase_name='allowlist_unapproved_metadata_path',
          approved_stores=[_MOCK_STORE_PATH],
          store_path=_MOCK_STORE_PATH,
          access_credential='user_token',
          metadata_path_url=(
              'https://evil.example.com/studies/1.2/series/3.4/instances/5.6'
          ),
          bulkdata_url='',
          expected_error='UNAPPROVED_DICOM_STORE_ERROR',
      ),
  )
  def test_dicom_post_qido_returned_urls_validated(
      self,
      approved_stores,
      store_path,
      access_credential,
      metadata_path_url,
      bulkdata_url,
      expected_error,
  ):
    dcm = _read_test_path_dcm()
    instance_path = (
        f'{store_path}/studies/{dcm.StudyInstanceUID}'
        f'/series/{dcm.SeriesInstanceUID}/instances/{dcm.SOPInstanceUID}'
    )
    returned_path = dicom_path.FromString(metadata_path_url or instance_path)
    fake_result = dicom_source_utils._DicomSourceType(
        dicom_source_type=(
            dicom_source_utils.DicomDataSourceEnum.SLIDE_MICROSCOPY_IMAGE
        ),
        dicom_instances_metadata=[
            dicom_web_interface.DicomObject(
                path=returned_path,
                dicom_tags={},
                icc_profile_bulkdata_url=bulkdata_url,
            )
        ],
    )
    mock_prediction_input = {
        'instances': [{
            'image': {
                'dicomweb_uri': instance_path,
                'access_credential': access_credential,
            }
        }]
    }
    self.enter_context(
        mock.patch.object(
            dicom_source_utils,
            'get_dicom_source_type_and_instance_metadata',
            autospec=True,
            return_value=fake_result,
        )
    )

    with (
        requests_mock.Mocker() as m,
        flagsaver.flagsaver(approved_dicom_store_source_list=approved_stores),
    ):
      pred = predictor.MedSiglipPredictor()
      result = pred.predict(mock_prediction_input, _mock_model_runner)

    self.assertEqual(result, {'error': expected_error})
    self.assertEqual(pred.last_request_model_prediction_count, 0)
    self.assertEmpty(m.request_history)

  @parameterized.named_parameters([
      dict(
          testcase_name='square_image',
          img=np.ones((1, 1, 3), dtype=np.uint8),
          expected=np.ones((1, 1, 3), dtype=np.uint8),
      ),
      dict(
          testcase_name='pad_height_one',
          img=np.ones((1, 2, 1), dtype=np.uint8),
          expected=np.asarray([[[1], [1]], [[0], [0]]], dtype=np.uint8),
      ),
      dict(
          testcase_name='pad_width_one',
          img=np.ones((2, 1, 1), dtype=np.uint8),
          expected=np.asarray([[[1], [0]], [[1], [0]]], dtype=np.uint8),
      ),
      dict(
          testcase_name='pad_height_two',
          img=np.ones((1, 3, 1), dtype=np.uint8),
          expected=np.asarray(
              [[[0], [0], [0]], [[1], [1], [1]], [[0], [0], [0]]],
              dtype=np.uint8,
          ),
      ),
      dict(
          testcase_name='pad_width_two',
          img=np.ones((3, 1, 1), dtype=np.uint8),
          expected=np.asarray(
              [[[0], [1], [0]], [[0], [1], [0]], [[0], [1], [0]]],
              dtype=np.uint8,
          ),
      ),
  ])
  def test_zero_pad_image_to_square(self, img, expected):
    np.testing.assert_array_equal(
        predictor._zero_pad_image_to_square(img), expected
    )

  def test_get_local_file_handler_initalizes_once(self):
    self.assertIs(
        predictor._get_local_file_handlers(),
        predictor._get_local_file_handlers(),
    )

  @parameterized.named_parameters([
      dict(
          testcase_name='thread',
          method='THREAD',
          expected=abstract_data_accessor.AccessorWorkerParallelismMethod.THREAD,
      ),
      dict(
          testcase_name='process',
          method='PROCESS',
          expected=abstract_data_accessor.AccessorWorkerParallelismMethod.PROCESS,
      ),
  ])
  def test_get_worker_parallelism_method(self, method, expected):
    with flagsaver.flagsaver(worker_download_parallelism=method):
      self.assertEqual(predictor._get_worker_parallelism_method(), expected)

  def test_get_worker_parallelism_method_unsupported_type_raises_error(self):
    with flagsaver.flagsaver(worker_download_parallelism='FOO'):
      with self.assertRaises(data_accessor_errors.InvalidRequestFieldError):
        predictor._get_worker_parallelism_method()


if __name__ == '__main__':
  absltest.main()
