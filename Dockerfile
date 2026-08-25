
FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime
LABEL maintainer="Suhas Katari Chaluva Kumar"

LABEL com.nvidia.volumes.needed="nvidia_driver"

RUN apt-get update && \
    apt-get install --yes --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libfontconfig1 \
    libfreetype6 \
    # For installing pip \
    curl \
    ca-certificates \
    # For versioning \
    git \
    # for convenience \
    wget \
    # Needed for building \
    build-essential \
    # can speed up large_image caching \
    memcached \
    # used to reduce docker image size \
    rdfind \
    && \
    # Clean up to reduce docker size \
    apt-get autoremove && \
    rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*


# copy HistomicsTK files
ENV itseg_path=/itseg
RUN mkdir -p itseg_path

RUN pip install --no-cache-dir --upgrade pip setuptools && \
    # Install large_image memcached and sources extras \
    # Install girder-client \
    pip install --no-cache-dir girder-client && \
    pip install --no-cache-dir scipy && \
    # Install some other dependencies here to save time in the histomicstk \
    # install step \
    pip install --no-cache-dir importlib opencv-python pandas scikit-learn matplotlib && \
    # clean up \
    rm -rf /root/.cache/pip/* && \
    # Make duplicate files not take extra space in the docker image \
    rdfind -minsize 32768 -makehardlinks true -makeresultsfile false /opt/conda

COPY . $itseg_path/
WORKDIR $itseg_path

# Install HistomicsTK and its dependencies
RUN pip install --no-cache-dir virtualenv scikit-build && \
    # torch/torchvision are not (re)installed here: the pytorch/pytorch base image \
    # already ships matching CUDA-enabled builds (torch 2.4.0 + torchvision 0.19.0, \
    # cu121). Re-installing via pip would just re-download the same multi-GB wheels. \
    # Install itseg's runtime dependencies first, with normal build isolation, \
    # so packages like numcodecs (which needs its own Cython/py-cpuinfo build deps) \
    # resolve their own build requirements correctly. \
    pip install --no-cache-dir \
        girder-client \
        girder-slicer-cli-web \
        matplotlib \
        pandas \
        openpyxl \
        scikit-learn \
        shapely \
        opencv-python \
        tiffslide==2.4.0 \
        tifffile==2024.1.30 \
        scikit-image \
        scipy \
        zarr==2.18.2 \
        numcodecs==0.11.0 \
        ctk-cli && \
    # Now install itseg itself without isolation, using the scikit-build \
    # already installed above, and without re-resolving deps installed above. \
    pip install --no-cache-dir --no-build-isolation --no-deps . && \
    rm -rf /root/.cache/pip/* && \
    # Make duplicate files not take extra space in the docker image \
    rdfind -minsize 32768 -makehardlinks true -makeresultsfile false /opt/conda

# Show what was installed
RUN pip freeze

# pregenerate font cache
RUN python -c "from matplotlib import pylab"
ENV NUMBA_DISABLE_JIT=1
ENV NUMBA_CACHE_DIR=$itseg_path/
# define entrypoint through which all CLIs can be run
WORKDIR $itseg_path/itseg/cli
LABEL entry_path=$itseg_path/itseg/cli



# retire-girder-dependency: no more slicer_cli_web CLI-XML entrypoint to smoke-test at build time;
# import the rewritten entrypoint's dependencies instead so a broken dependency combination still
# fails the build the same way the old check did
RUN python -c "import torch, cv2, tiffslide, shapely, requests"

ENV PYTHONUNBUFFERED=TRUE

ENTRYPOINT ["/bin/bash", "docker-entrypoint.sh"]