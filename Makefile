BACKTEST_PYTHON ?= python3

.PHONY: reproduce sensitivity

reproduce:
	"$(BACKTEST_PYTHON)" scripts/01_reproduce.py

sensitivity:
	"$(BACKTEST_PYTHON)" scripts/02_pbo_sensitivity.py
