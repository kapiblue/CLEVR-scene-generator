FROM --platform=linux/amd64 python:3.14-slim
# --platform=linux/amd64 is for Mac

# Blendera dependencies
RUN apt-get update && apt-get install -y \
    libgl1 \
    libxrender1 \
    libxxf86vm1 \
    libxfixes3 \
    libxi6 \
    libxkbcommon0 \
    libsm6 \
    libxext6 \
    libglib2.0-0 \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir blenderproc scipy Pillow

RUN echo "import blenderproc as bproc\nprint('Installing Blender...')" > install_blender.py && \
blenderproc run install_blender.py && \
rm install_blender.py

RUN mkdir -p output

COPY . .

CMD ["blenderproc", "run", "tests/test_scene_generator.py"]