FROM ros:jazzy-ros-base
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv ros-jazzy-ouster-sensor-msgs libgl1 libgomp1 && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/lfc
ENV PATH="/opt/lfc/bin:${PATH}"
WORKDIR /opt/learn-from-color
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128 && pip install --no-cache-dir -r requirements.txt
COPY learn_from_color ./learn_from_color
RUN echo /opt/learn-from-color > /opt/lfc/lib/python3.12/site-packages/learn_from_color.pth
ENTRYPOINT ["/ros_entrypoint.sh", "/opt/lfc/bin/python", "-m", "learn_from_color"]
CMD ["--help"]
