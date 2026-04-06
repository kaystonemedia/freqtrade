# CLAUDE.md – Freqtrade Codebase Guide for AI Assistants

## Project Overview

**Freqtrade** is an open-source cryptocurrency trading bot written in Python. It supports live trading, dry-run (paper) trading, backtesting, hyperparameter optimization (hyperopt), and machine learning–based trading via FreqAI.

- **Version**: `2026.4-dev` (see `freqtrade/__init__.py`)
- **Python requirement**: >= 3.11
- **License**: GPLv3
- **Entry point**: `freqtrade.main:main` (CLI command: `freqtrade`)

---

## Repository Structure

```
freqtrade/                  # Main package
├── __init__.py             # Version definition
├── main.py                 # CLI entry point
├── worker.py               # Main event loop (Worker class)
├── freqtradebot.py         # Core bot logic (FreqtradeBot class)
├── wallets.py              # Wallet/balance management
├── constants.py            # Global constants and type aliases
├── exceptions.py           # Custom exception hierarchy
├── misc.py                 # Utility helpers
├── commands/               # CLI subcommands (one file per command group)
├── configuration/          # Config loading, validation, and secrets handling
├── data/                   # OHLCV data access, converters, history
│   ├── dataprovider.py     # DataProvider class (strategy's data access API)
│   ├── converter/          # OHLCV/trade data converters
│   ├── history/            # Historical data loading
│   └── btanalysis/         # Backtesting result analysis
├── enums/                  # Enumerations (CandleType, ExitType, RunMode, etc.)
├── exchange/               # Exchange wrappers (ccxt-based)
│   ├── exchange.py         # Base Exchange class
│   ├── exchange_utils.py   # Shared exchange utilities
│   ├── binance.py          # Binance-specific overrides
│   ├── bybit.py            # Bybit-specific overrides
│   └── ...                 # One file per supported exchange
├── freqai/                 # Machine learning trading module
│   ├── freqai_interface.py # Base FreqAI interface
│   ├── data_kitchen.py     # Feature engineering pipeline
│   ├── data_drawer.py      # Model persistence
│   ├── base_models/        # Base ML model classes
│   └── prediction_models/  # Concrete ML implementations
├── ft_types/               # Shared type aliases
├── leverage/               # Liquidation price calculations
├── loggers/                # Logging setup
├── mixins/                 # Shared mixins (LoggingMixin)
├── optimize/               # Backtesting and hyperopt
│   ├── backtesting.py      # Backtesting engine
│   ├── hyperopt/           # Hyperopt engine and loss functions
│   └── optimize_reports/   # Result reporting
├── persistence/            # Database layer (SQLAlchemy 2.x)
│   ├── models.py           # DB init
│   ├── trade_model.py      # Trade and Order models
│   ├── pairlock.py         # Pair locking logic
│   └── key_value_store.py  # Generic KV store
├── plugins/                # Pairlists and protection plugins
│   ├── pairlistmanager.py  # PairListManager
│   ├── pairlist/           # Pairlist handlers (one file each)
│   ├── protectionmanager.py
│   └── protections/        # Protection handlers
├── resolvers/              # Dynamic class loading (strategies, exchanges)
├── rpc/                    # External communication
│   ├── rpc.py              # Base RPC class
│   ├── rpc_manager.py      # RPCManager (fan-out to all channels)
│   ├── telegram.py         # Telegram bot integration
│   ├── discord.py          # Discord webhook integration
│   ├── webhook.py          # Generic webhook
│   ├── api_server/         # FastAPI REST server + WebSocket
│   └── external_message_consumer.py  # Producer/Consumer mode
├── strategy/               # Strategy interface and utilities
│   ├── interface.py        # IStrategy abstract base class
│   ├── hyper.py            # HyperStrategyMixin (hyperopt params)
│   ├── informative_decorator.py  # @informative() decorator
│   ├── parameters.py       # IntParameter, DecimalParameter, etc.
│   └── strategy_validation.py    # Signal validation
├── templates/              # Jinja2 templates for `freqtrade new-strategy`
├── util/                   # Date/time utilities
└── vendor/                 # Vendored third-party code

tests/                      # Test suite (mirrors source structure)
├── conftest.py             # Shared fixtures, mock helpers
├── conftest_trades.py      # Trade fixture data
├── conftest_trades_usdt.py # USDT trade fixture data
├── data/                   # Data-related tests
├── exchange/               # Exchange tests
├── optimize/               # Backtesting/hyperopt tests
├── persistence/            # DB tests
├── rpc/                    # RPC tests
├── strategy/               # Strategy tests
└── testdata/               # Static test data files

docs/                       # MkDocs documentation source
config_examples/            # Example JSON configurations
user_data/                  # Runtime user data (strategies, data, logs, models)
ft_client/                  # Standalone freqtrade-client package
```

---

## Key Classes and Their Roles

| Class | File | Role |
|---|---|---|
| `Worker` | `freqtrade/worker.py` | Main event loop, calls `FreqtradeBot.process()` every throttle cycle |
| `FreqtradeBot` | `freqtrade/freqtradebot.py` | Core trading logic: entry/exit decisions, order management |
| `IStrategy` | `freqtrade/strategy/interface.py` | Abstract base for all user strategies |
| `Exchange` | `freqtrade/exchange/exchange.py` | ccxt wrapper with retry logic, rate limiting, normalization |
| `DataProvider` | `freqtrade/data/dataprovider.py` | Strategy's API for accessing OHLCV data |
| `Trade` / `Order` | `freqtrade/persistence/trade_model.py` | SQLAlchemy ORM models for trades and orders |
| `PairListManager` | `freqtrade/plugins/pairlistmanager.py` | Manages the active trading pair list |
| `RPCManager` | `freqtrade/rpc/rpc_manager.py` | Fan-out notifications to Telegram, Discord, webhooks, API |
| `Configuration` | `freqtrade/configuration/configuration.py` | Loads and merges config from files and CLI args |
| `Backtesting` | `freqtrade/optimize/backtesting.py` | Backtesting engine |

---

## Strategy Development

### Interface Version

All strategies must set `INTERFACE_VERSION = 3` (current). Version 1 is no longer supported.

### Required Methods

```python
from freqtrade.strategy import IStrategy
from pandas import DataFrame

class MyStrategy(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = "5m"
    stoploss = -0.10
    minimal_roi = {"0": 0.10}

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame: ...
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame: ...
    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame: ...
```

### Optional Callbacks

`custom_stoploss`, `custom_exit`, `custom_entry_price`, `custom_exit_price`, `confirm_trade_entry`, `confirm_trade_exit`, `adjust_trade_position`, `leverage`, `informative_pairs`

### Hyperopt Parameters

```python
from freqtrade.strategy import IntParameter, DecimalParameter, CategoricalParameter

class MyStrategy(IStrategy):
    buy_rsi = IntParameter(10, 40, default=30, space="buy")
    sell_rsi = IntParameter(60, 90, default=70, space="sell")
```

### Multi-Timeframe Data

```python
from freqtrade.strategy import informative

@informative("1h")
def populate_indicators_1h(self, dataframe: DataFrame, metadata: dict) -> DataFrame: ...
```

---

## Development Workflow

### Setup

```bash
pip install -e ".[dev]"       # Full dev install
pre-commit install             # Install git hooks
```

### Running the Bot

```bash
freqtrade trade --config config.json --strategy MyStrategy
freqtrade backtesting --config config.json --strategy MyStrategy
freqtrade hyperopt --config config.json --strategy MyStrategy --hyperopt-loss SharpeHyperOptLoss
```

### Branching

- **Always branch from `develop`**, not `stable`
- `stable` is the latest release branch
- `develop` is the integration branch for next release

### Before Committing

```bash
pre-commit run -a     # Runs ruff, mypy, codespell, and other checks
pytest                # Run all tests
```

---

## Code Style and Conventions

### Formatting (ruff)

- **Line length**: 100 characters
- **Linter rules**: `C90` (McCabe complexity), `B` (bugbear), `F`, `E`, `W`, `UP`, `I` (isort), `A`, `PTH`, `RUF`, `ASYNC`, `NPY`, `S` (bandit), `TID`, `YTT`
- **Max complexity**: 12 (McCabe)
- **Import style**: isort with 2 blank lines after imports; `freqtrade_client` is known-first-party

```bash
ruff check .
ruff format .
```

### Type Checking (mypy)

```bash
mypy freqtrade
```

- `ignore_missing_imports = true`
- Tests (`tests.*`) have errors ignored
- Template files have `attr-defined` disabled

### Docstrings

- All public methods must have docstrings
- Use **double-quotes** for docstrings
- Follow **reST format**: `:param name: description`, `:return: description`, `:raises KeyError: description`
- Multiline docstrings indented to the level of the first quote

### Type Aliases

Common type aliases defined in `freqtrade/constants.py`:

```python
Config          # dict[str, Any] – full bot config
BuySell         # Literal["buy", "sell"]
LongShort       # Literal["long", "short"]
EntryExit       # Literal["entry", "exit"]
IntOrInf        # int | float (for max_open_trades)
```

### Enums

All enums live in `freqtrade/enums/` and are re-exported from `freqtrade/enums/__init__.py`. Use them instead of string literals wherever possible:

```python
from freqtrade.enums import CandleType, ExitType, RunMode, SignalDirection, TradingMode
```

---

## Testing

### Test Structure

- Tests mirror the source tree under `tests/`
- Shared fixtures in `tests/conftest.py`
- Trade fixtures in `tests/conftest_trades.py` and `tests/conftest_trades_usdt.py`
- Current default test strategy: `StrategyTestV3`
- Exchange mock path constant: `EXMS = "freqtrade.exchange.exchange.Exchange"`

### Running Tests

```bash
pytest                                      # All tests (parallel via xdist)
pytest tests/test_freqtradebot.py          # Single file
pytest tests/test_freqtradebot.py::test_X  # Single test
pytest -x                                  # Stop on first failure
pytest --longrun                           # Include long-running ccxt compat tests
```

### Test Markers

- `@pytest.mark.longrun` – slow exchange compatibility tests, skipped by default

### Useful Fixtures (from conftest.py)

- `default_conf` / `default_conf_usdt` – base configuration dicts
- `create_mock_trades` / `create_mock_trades_usdt` – populate DB with test trades
- `mocker` – pytest-mock fixture for `MagicMock`
- `time_machine` – `time-machine` library for time manipulation in tests
- `log_has(line, logs)` / `log_has_re(pattern, logs)` – caplog helpers

### Async Tests

`asyncio_mode = "auto"` is set globally; no need for `@pytest.mark.asyncio` decorator.

---

## Configuration System

- Format: **JSON** (schema-validated via jsonschema)
- Default file: `config.json`
- Example configs in `config_examples/`:
  - `config_full.example.json` – all options
  - `config_binance.example.json` – Binance-specific
  - `config_freqai.example.json` – FreqAI-specific
- Config schema defined in `freqtrade/config_schema/`
- Secrets (API keys) are redacted in logs via `config_secrets.py`

---

## Exchange Layer

- All exchange communication goes through `freqtrade/exchange/exchange.py` (`Exchange` class)
- Exchange-specific overrides are thin subclasses (e.g., `Binance`, `Bybit`, `Kraken`)
- Uses **ccxt** library (`ccxt>=4.5.4`) for market data and order management
- WebSocket support via `exchange_ws.py` (ccxt.pro)
- Exchange is resolved dynamically via `ExchangeResolver`

---

## Persistence Layer

- **SQLAlchemy 2.x** ORM with SQLite by default
- Production DB: `tradesv3.sqlite`; dry-run: `tradesv3.dryrun.sqlite`
- Primary models: `Trade`, `Order`, `PairLock`, `KeyValueStore`
- `LocalTrade` is an in-memory version used in backtesting
- DB migrations handled in `persistence/migrations.py`

---

## RPC / Notifications

`RPCManager` fans out messages to all enabled RPC handlers:
- **Telegram** (`rpc/telegram.py`) – full bot control via chat
- **Discord** (`rpc/discord.py`) – webhook notifications
- **Webhook** (`rpc/webhook.py`) – generic HTTP POST
- **REST API** (`rpc/api_server/`) – FastAPI server with JWT auth and WebSocket streaming
- **External message consumer** (`rpc/external_message_consumer.py`) – producer/consumer mode

---

## Optional Feature Groups

Install with `pip install -e ".[<group>]"`:

| Group | Key Dependencies | Purpose |
|---|---|---|
| `plot` | plotly | Plotting dataframes and profits |
| `hyperopt` | optuna, scikit-learn, scipy | Hyperparameter optimization |
| `freqai` | lightgbm, xgboost, scikit-learn | ML-based trading |
| `freqai_rl` | stable-baselines3, torch | Reinforcement learning |
| `develop` | mypy, ruff, pytest, pre-commit | Development tools |
| `jupyter` | jupyter, nbconvert | Notebook analysis |
| `all` | all of the above | Everything except develop |
| `dev` | all + develop | Full dev environment |

---

## FreqAI Module

FreqAI adds ML-based signal generation on top of the strategy interface:

- Configured via `freqai` block in `config.json`
- Feature engineering in `populate_any_indicators()` (strategy callback)
- Model classes in `freqtrade/freqai/prediction_models/`
- Data pipeline: `DataKitchen` handles normalization, feature selection, train/test splits
- Model artifacts stored in `user_data/models/`
- Supports both batch (backtesting) and rolling (live) training

---

## CI and Pre-commit Checks

The pre-commit hook (`.pre-commit-config.yaml`) runs:
1. **ruff** – linting and formatting
2. **mypy** – type checking
3. **codespell** – spell checking (ignores: `coo,fo,strat,zar,selectin`)

Codespell skips: `*.svg`, `user_data/`, `freqtrade/rpc/api_server/ui/installed`, `freqtrade/exchange/*.json`

---

## Useful Commands for AI Assistants

```bash
# Find where a strategy callback is called
grep -r "custom_stoploss" freqtrade/ --include="*.py" -l

# Find all pairlist handlers
ls freqtrade/plugins/pairlist/

# Check the current version
python -c "from freqtrade import __version__; print(__version__)"

# Validate configuration
freqtrade show-config --config config.json

# Run only fast tests (skip longrun)
pytest tests/ -m "not longrun"

# Run with verbose output
pytest tests/test_freqtradebot.py -v

# Type check a single module
mypy freqtrade/strategy/interface.py
```

---

## Important Conventions for AI Contributions

1. **Branch from `develop`**, never `stable`
2. **New features require unit tests** – no untested code merged
3. **English only** – code, comments, commit messages, and variable names
4. **reST docstrings on all public methods**
5. **Disclose AI usage** in PR descriptions
6. **Do not use string literals** where enums exist (use `ExitType.STOP_LOSS`, not `"stop_loss"`)
7. **Config changes** must update the JSON schema in `freqtrade/config_schema/`
8. **Exchange-specific logic** belongs in the exchange subclass, not in `FreqtradeBot`
9. **Strategy logic** must be stateless between candles (except via `Trade`/`CustomData` persistence)
10. **Avoid circular imports** – the dependency direction is: `strategy` → `exchange`, `data`; `freqtradebot` → everything; `rpc` → `freqtradebot`
