PY ?= python3
export PYTHONPATH := src:.
.PHONY: test test-offline secrets hooks
test:
	$(PY) -m pytest
test-offline:
	scripts/offline.sh $(PY) -m pytest
secrets:
	$(PY) scripts/check_secrets.py --tree && $(PY) scripts/check_secrets.py --history
hooks:
	git config core.hooksPath .githooks
