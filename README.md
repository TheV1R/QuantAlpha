# QuantAlpha

### Modular Cross-Sectional Equity Factor Research Framework

QuantAlpha is a professional quantitative research framework built for
systematic equity factor research.

The project provides a modular architecture for market data validation,
factor computation, cross-sectional normalization and exploratory
factor analysis using real historical market data.

The framework is designed to serve as the foundation for future alpha
research, portfolio construction and quantitative trading systems.

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![Tests](https://img.shields.io/badge/Tests-145%20Passing-success)
![Status](https://img.shields.io/badge/Status-v1.0-brightgreen)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## Project Overview

QuantAlpha was developed as a reusable quantitative research engine
rather than a single trading strategy.

The framework separates data validation, factor computation,
cross-sectional transformation and pipeline execution into independent,
testable components.

This modular design allows researchers to rapidly prototype new
systematic equity factors while maintaining clean software
architecture.

## Features

- Market data validation framework
- Modular factor architecture
- Nine quantitative equity factors
- Cross-sectional factor transformations
- Winsorization and z-score normalization
- Configurable factor pipeline
- Real NIFTY 50 market data integration
- Comprehensive research notebook
- 145 automated unit tests

## System Architecture

```text
                Market Data
                     │
                     ▼
            Data Validation
                     │
                     ▼
          Factor Computation
                     │
                     ▼
     Cross-Sectional Transformations
                     │
                     ▼
            Factor Pipeline
                     │
                     ▼
          Research Factor Panel
                     │
                     ▼
       Exploratory Data Analysis
```
## Project Structure

```text
QuantAlpha/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── 01_quantalpha_factor_research.ipynb
│
├── scripts/
│   └── download_market_data.py
│
├── src/
│   └── quantalpha/
│       ├── data/
│       ├── factors/
│       ├── pipeline/
│       ├── transforms/
│       └── utils/
│
├── tests/
│
├── README.md
└── requirements.txt
```
## Why QuantAlpha?

Unlike notebooks that directly compute technical indicators,
QuantAlpha separates the research workflow into reusable software
components.

This approach makes the framework:

- Modular
- Extensible
- Testable
- Reusable
- Suitable for future alpha research

## Implemented Factors

| Category | Factor |
|----------|--------|
| Trend | 20-Day Momentum |
| Trend | 60-Day Momentum |
| Trend | 252-Day Momentum |
| Mean Reversion | 5-Day Reversal |
| Risk | Realized Volatility |
| Liquidity | Relative Volume |
| Liquidity | Volume Acceleration |
| Liquidity | Amihud Illiquidity |
| Price Location | High Proximity |
## Installation

```bash
git clone https://github.com/<your-username>/QuantAlpha.git

cd QuantAlpha

pip install -r requirements.txt
```
## Quick Start

```python
from quantalpha.pipeline import (
    FactorPipeline,
    FactorPipelineConfig,
)

pipeline = FactorPipeline(
    factors=factors,
    config=FactorPipelineConfig(),
)

factor_panel = pipeline.run(market_data)
```
## Research Notebook

The repository includes a complete research notebook demonstrating:

- Data validation
- Factor generation
- Exploratory analysis
- Correlation analysis
- Research conclusions

using historical NIFTY 50 market data.
## Testing

QuantAlpha includes a comprehensive automated test suite covering:

- Data validation
- Return calculations
- Factor computation
- Pipeline execution
- Cross-sectional transformations

**Current Status**

- 145 Passing Tests
## Roadmap

### Phase 1 — Completed

- Market Data Validation
- Factor Framework
- Cross-Sectional Pipeline
- Research Notebook

### Phase 2

- Information Coefficient (IC) Analysis
- Portfolio Construction
- Long–Short Backtesting
- Factor Neutralization

### Phase 3

- Multi-Factor Alpha Models
- Risk Model Integration
- Machine Learning Factor Selection

