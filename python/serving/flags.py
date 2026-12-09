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

"""MedSigLIP flags."""

import json
import os
import sys
from typing import List, Optional, Union

from absl import flags

from serving.logging_lib.flags import flag_utils

# Endpoint configuration flags.

WORKER_DOWNLOAD_PARALLELISM = flags.DEFINE_enum(
    'worker_download_parallelism',
    'PROCESS',
    ['THREAD', 'PROCESS'],
    'Worker type to use when downloading instance data.',
)

MAX_PARALLEL_DOWNLOAD_WORKERS_FLAG = flags.DEFINE_integer(
    'max_parallel_download_workers',
    int(os.environ.get('MAX_PARALLEL_DOWNLOAD_WORKERS', 2)),
    'Max number of parallel workers to use when downloading instance data.',
)

BATCH_PREDICTION_FLAG = flags.DEFINE_bool(
    'batch_prediction',
    flag_utils.env_value_to_bool('BATCH_PREDICTION', True),
    'Predict embeddings in batches.',
)

IMAGE_EMBEDDINGS_PER_BATCH_PREDICTION_FLAG = flags.DEFINE_integer(
    'image_embeddings_per_batch_prediction',
    int(os.environ.get('IMAGE_EMBEDDINGS_PER_BATCH_PREDICTION', 100)),
    'Number of images per batch prediction.',
)

TEXT_EMBEDDINGS_PER_BATCH_PREDICTION_FLAG = flags.DEFINE_integer(
    'text_embeddings_per_batch_prediction',
    int(os.environ.get('TEXT_EMBEDDINGS_PER_BATCH_PREDICTION', 100)),
    'Number of text per batch prediction.',
)

# Avoid exceeding vertex response limit
MAX_EMBEDDINGS_PER_REQUEST_FLAG = flags.DEFINE_integer(
    'max_embeddings_per_request',
    int(os.environ.get('MAX_EMBEDDINGS_PER_REQUEST', '-1')),
    'Max embeddings per request; disabled if negative.',
)

THREAD_POOL_MAX_WORKERS_FLAG = flags.DEFINE_integer(
    'thread_pool_max_workers',
    int(os.environ.get('THREAD_POOL_MAX_WORKERS', 4)),
    'Max parallel workers async inference workers or async data loading.',
)

THREAD_POOL_TIMEOUT_FLAG = flags.DEFINE_integer(
    'thread_pool_timeout',
    int(os.environ.get('THREAD_POOL_TIMEOUT', 1800)),  # 30 minutes
    'Thread pool thread timeout in seconds.',
)


def _load_multi_string(val: Optional[str]) -> Optional[Union[List[str], str]]:
  if val is None:
    return None
  try:
    return json.loads(val)
  except json.decoder.JSONDecodeError:
    return val


ENDPOINT_LOG_NAME_FLAG = flags.DEFINE_string(
    'endpoint_log_name',
    os.environ.get('ENDPOINT_LOG_NAME', ''),
    'Optional name write in endpoint logs to easily identify endpoints.',
)

# If true and Redis host is defined stores ICC Profile bytes in redis.
ICC_PROFILE_CACHE_GCS_BUCKET_FLAG = flags.DEFINE_string(
    'icc_profile_cache_gcs_bucket',
    os.environ.get('ICC_PROFILE_CACHE_GCS_BUCKET', ''),
    'Name of gcs bucket to cache icc profile to.',
)

ICC_PROFILE_CACHE_REDIS_IP_FLAG = flags.DEFINE_string(
    'icc_profile_cache_redis_ip',
    os.environ.get('ICC_PROFILE_CACHE_REDIS_IP', ''),
    'IP address of REDIS server to cache cache icc profile to.',
)

ICC_PROFILE_CACHE_REDIS_PORT_FLAG = flags.DEFINE_integer(
    'icc_profile_cache_redis_port',
    int(os.environ.get('ICC_PROFILE_CACHE_REDIS_PORT', '6379')),
    'Port of REDIS server to cache cache icc profile to.',
)

# If true and Redis host is defined stores ICC Profile bytes in redis.
STORE_ICC_PROFILE_BYTES_IN_REDIS_FLAG = flags.DEFINE_bool(
    'store_icc_profile_bytes_in_redis',
    flag_utils.env_value_to_bool('STORE_ICC_PROFILE_BYTES_IN_REDIS', False),
    'bool cache icc profile bytes in redis',
)

# If true and Redis host is defined stores ICC Profile bytes in redis.
IS_DEBUGGING_FLAG = flags.DEFINE_bool(
    'is_debugging',
    flag_utils.env_value_to_bool(
        'IS_DEBUGGING',
        'UNITTEST_ON_FORGE' in os.environ or 'unittest' in sys.modules,
    ),
    'internal flag for unit tests detects if running in debugger.',
)

APPROVED_DICOM_STORE_SOURCE_LIST_FLAG = flags.DEFINE_multi_string(
    'approved_dicom_store_source_list',
    _load_multi_string(
        os.environ.get('APPROVED_DICOM_STORE_SOURCE_LIST', None)
    ),
    'List of DICOM store base URLs the endpoint can read from. When set, only'
    ' listed stores are allowed (and may use application default credentials).'
    ' When undefined, any store is allowed with user or unauthenticated'
    ' credentials, while application default credentials are restricted to'
    ' Google Cloud Healthcare API DICOM stores.',
)

MODEL_INPUT_WIDTH_FLAG = flags.DEFINE_integer(
    'model_input_width',
    int(os.environ.get('MODEL_INPUT_WIDTH', 448)),
    'Width in pixels of input image to model.',
)

MODEL_INPUT_HEIGHT_FLAG = flags.DEFINE_integer(
    'model_input_height',
    int(os.environ.get('MODEL_INPUT_HEIGHT', 448)),
    'Height in pixels of input image to model.',
)
