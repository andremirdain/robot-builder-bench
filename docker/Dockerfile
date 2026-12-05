# Build from the directory that holds both this package and a checkout of Isaac Lab-Arena at the
# pinned commit (238c069cfafc92a9cd9484501bfa384801c7b551, v0.4.0 line, Isaac Lab 3.0.0):
#
#   git clone --recurse-submodules https://github.com/isaac-sim/IsaacLab-Arena.git
#   git -C IsaacLab-Arena checkout 238c069cfafc92a9cd9484501bfa384801c7b551
#   docker build -f wetlab-arena/docker/Dockerfile -t wetlab-arena .
#
# This follows the layout in Arena's docs (docs/pages/arena_in_your_repo/external_installation.rst).
# NOT YET BUILT OR RUN: it was written against those docs on a machine without an NVIDIA GPU.
FROM nvcr.io/nvidia/isaac-lab:3.0.0

COPY --chown=isaaclab:isaaclab IsaacLab-Arena /opt/arena
RUN /opt/arena/docker/external_project/install_arena.sh --extra dev

COPY --chown=isaaclab:isaaclab wetlab-arena /workspace/wetlab-arena
RUN /opt/arena/docker/external_project/install_package.sh --editable /workspace/wetlab-arena

WORKDIR /opt/arena
