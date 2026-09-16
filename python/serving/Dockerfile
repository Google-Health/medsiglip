# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# This is used to build a Docker image that includes the necessary dependencies
# for running MedSigLIP as a microservice.

FROM python:3.12-slim AS prep

# Get pip requirements
COPY ./python/serving/requirements.txt requirements.txt
COPY ./python/serving/serving_framework/pip-install.txt pip-install.txt
RUN python3.12 -m venv --copies /payload/server-env && \
    /payload/server-env/bin/python3.12 -m pip install --require-hashes \
        -r pip-install.txt && \
    /payload/server-env/bin/python3.12 -m pip install --require-hashes \
        -r requirements.txt

# Set up code directories
COPY ./python/serving /payload/serving
COPY ./python/data_accessors /payload/data_accessors
COPY ./python/data_processing /payload/data_processing
COPY ./python/pre_processor_configs /payload/pre_processor_configs
COPY ./LICENSE /payload/LICENSE
RUN chmod a+x /payload/serving/entrypoint.sh

# Install git and clone source code for mirroring
RUN apt-get update && \
    apt-get install --no-install-recommends -y git && \
    rm -rf /var/lib/apt/lists/*
RUN git clone https://github.com/certifi/python-certifi.git /source-mirror/python-certifi && \
    git clone https://github.com/tqdm/tqdm.git /source-mirror/tqdm && \
    git clone https://git.launchpad.net/launchpadlib /source-mirror/launchpadlib && \
    git clone https://git.launchpad.net/lazr.restfulclient /source-mirror/lazr.restfulclient && \
    git clone https://git.launchpad.net/lazr.uri /source-mirror/lazr.uri && \
    git clone https://git.launchpad.net/wadllib /source-mirror/wadllib && \
    git clone https://github.com/openslide/openslide-bin.git /source-mirror/openslide-bin && \
    git clone https://github.com/openslide/openslide-python.git /source-mirror/openslide-python && \
    git clone https://gitlab.gnome.org/GNOME/pygobject.git /source-mirror/pygobject && \
    git clone https://git.launchpad.net/python-apt /source-mirror/python-apt

# ----------------------------------------------------------------------------

FROM google/cloud-sdk:stable AS gcloud_builder

# Remove vulnerable gcloud components (crc32c, bundled cryptography and setuptools)

RUN rm -f /usr/lib/google-cloud-sdk/bin/gcloud-crc32c && \
    rm -rf /usr/lib/google-cloud-sdk/platform/bundledpythonunix/lib/python*/site-packages/cryptography* && \
    rm -rf /usr/lib/google-cloud-sdk/platform/bundledpythonunix/lib/python*/site-packages/setuptools*

# ----------------------------------------------------------------------------

FROM nvcr.io/nvidia/tritonserver:26.08-py3

WORKDIR /

# Patch OS-level vulnerabilities while preserving CUDA/NVIDIA library
# compatibility. These packages are tightly coupled to the model server;
# upgrading them breaks shared library linkage. This must run BEFORE
# pip-installing model requirements, as apt upgrade can overwrite pip
# package metadata (e.g. numpy version becomes None).
RUN dpkg -l | awk '/^ii/ && ($2 ~ /cuda|nccl|cublas|cusparse|cudnn|cutensor|cufft|curand|cusolver|nvjpeg|libnv|tensorrt/) {print $2}' | xargs apt-mark hold && \
    apt-get update && \
    apt-get -y upgrade && \
    (apt-get remove -y slurm-client slurmd slurmctld "libslurm*" || true) && \
    rm -rf /var/lib/apt/lists/* && \
    # Remove NVIDIA Nsight Systems CLI — a 585MB profiling tool not used at
    # runtime for model serving. Its bundled binaries (like nic_sampler) 
    # frequently trigger Go stdlib/toolchain CVEs in vulnerability scans.
    rm -rf /usr/local/cuda-*/NsightSystems-cli-*

# Install model dependencies for the triton backend. The 26.05 base image
# ships numpy 1.26.4 with broken dist-info metadata that persists after
# pip installs our pinned version, causing transformers to read numpy
# version as None and crash the model server.
COPY ./python/serving/model_requirements.txt model_requirements.txt
RUN python3 -m pip install --require-hashes -r /model_requirements.txt && \
    rm -rf /usr/local/lib/python3.12/dist-packages/numpy-1.26.4.dist-info && \
    python3 -m pip uninstall -y virtualenv setuptools && \
    apt-get remove -y python3-pip python3-wheel && \
    rm -rf /usr/share/python-wheels /var/lib/apt/lists/* 

# Copy in minimal gcloud install
COPY --from=gcloud_builder /usr/lib/google-cloud-sdk /usr/lib/google-cloud-sdk
ENV PATH="/usr/lib/google-cloud-sdk/bin:$PATH"

# Copy the code and python environment from the prep image
COPY --from=prep /payload /
# Copy mirrored source code from the prep image
COPY --from=prep /source-mirror /source-mirror/

ENTRYPOINT ["/serving/entrypoint.sh"]
