PY ?= python3.12
VENV ?= .venv
OUT ?= _site
# A sourced /opt/ros/jazzy/setup.bash exports PYTHONPATH, which would leak ROS packages into .venv.
unexport PYTHONPATH

.PHONY: venv venv-ml lint fmt ros-build webdemo-site

venv:            ## core, renderer and figures (no GPU stack)
	$(PY) -m venv $(VENV)
	$(VENV)/bin/pip install -q -U pip
	$(VENV)/bin/pip install -q -r requirements/dev.txt

venv-ml:         ## full pinned ML stack (needs an NVIDIA GPU)
	$(PY) -m venv $(VENV)
	$(VENV)/bin/pip install -q -U pip
	$(VENV)/bin/pip install -r requirements/ml.txt

lint:
	$(VENV)/bin/ruff check ptw scripts ros_ws
	$(VENV)/bin/ruff format --check ptw scripts ros_ws

fmt:
	$(VENV)/bin/ruff format ptw scripts ros_ws
	$(VENV)/bin/ruff check --fix ptw scripts ros_ws

ros-build:       ## MoveIt worker (system Python + ROS 2 Jazzy)
	bash -c 'source /opt/ros/jazzy/setup.bash && cd ros_ws && colcon build --symlink-install'

webdemo-site:    ## static web demo into $(OUT)
	bash scripts/webdemo/fetch_panda.sh
	python3 -m ptw.webdemo.site --out $(OUT)
