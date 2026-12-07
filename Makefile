BACKTEST_PYTHON ?= python3

.PHONY: reproduce data replication sensitivity simulated extension check-deck

reproduce: data replication extension

data:
	"$(BACKTEST_PYTHON)" scripts/00_get_data.py --if-missing

replication:
	"$(BACKTEST_PYTHON)" scripts/01_reproduce.py

sensitivity:
	"$(BACKTEST_PYTHON)" scripts/02_pbo_sensitivity.py

simulated:
	"$(BACKTEST_PYTHON)" scripts/03_compare_ras_pbo.py

extension: data simulated
	"$(BACKTEST_PYTHON)" scripts/04_compare_sp500_pbo.py
	"$(BACKTEST_PYTHON)" scripts/05_sp500_pbo_windows.py

check-deck:
	"$(BACKTEST_PYTHON)" scripts/06_check_deck.py

ifneq ($(filter reproduce,$(MAKECMDGOALS)),)
check-deck: reproduce
endif
