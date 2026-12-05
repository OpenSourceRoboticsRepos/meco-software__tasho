# Tasho (IROS 2022) - headless replication image
#
# Build:
#   docker build --progress=plain -t osrr/meco-software__tasho:demo .
# Run the demo (unit tests + examples, headless, no robot, no GUI):
#   docker run --rm --name osrr_tasho osrr/meco-software__tasho:demo
# Only the unit tests / only the examples:
#   docker run --rm --name osrr_tasho osrr/meco-software__tasho:demo pytest -q tests
#   docker run --rm --name osrr_tasho osrr/meco-software__tasho:demo python3 docker/demo/run_examples.py
#
# Versions pinned to the paper era (March 2022): Python 3.8, casadi 3.5.5 (bundled IPOPT/MUMPS),
# rockit-meco 0.1.30, robotsmeco v0.0.1 (robot-models-meco tag, Feb 2022), pybullet 3.2.5.
FROM python:3.8-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        git build-essential graphviz && \
    rm -rf /var/lib/apt/lists/*

RUN pip install "numpy==1.22.3" "scipy==1.8.0" "matplotlib==3.5.1" "networkx==2.7.1" \
        "pydot==1.4.2" "casadi==3.5.5" "rockit-meco==0.1.30" "pybullet==3.2.5" \
        "pytest==7.1.1" && \
    git clone --depth 1 -b v0.0.1 https://gitlab.kuleuven.be/meco-software/robot-models-meco.git /opt/robot-models-meco && \
    pip install --no-deps -e /opt/robot-models-meco
# robotsmeco is installed editable (from a v0.0.1 clone) because its MANIFEST.in only ships the
# .json/.casadi files; tasho's WorldSimulator also needs the URDFs/meshes for PyBullet.

WORKDIR /tasho
COPY . /tasho
# dependencies are already pinned above; install tasho itself without re-resolving them
RUN pip install --no-deps -e . && python -c "import tasho, robotsmeco, rockit, casadi; print('casadi', casadi.__version__)"

CMD ["bash", "docker/demo/run_demo.sh"]
