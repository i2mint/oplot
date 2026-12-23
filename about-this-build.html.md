# About this build

This documentation was built on **2026-12-23 18:02 UTC** from commit 3f616d8 on branch master, for **oplot 0.1.31** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 3f616d8fb6dabe72c7db3e9b0187f0578078f16e |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/oplot          |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/oplot                                                                  |
| Run          | 51401092220                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 613d9666ce93aa7c6a4d7c23a2f661582ca3ba11 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                                         |
|---------------|-----------------------------------------|
| theme         | auto (Sphinx theme pydata_sphinx_theme) |
| accent        | #614497                                 |
| api_generator | autosummary                             |
| ignore        | tests/, scrap/, examples/               |
| agent_outputs | true                                    |
| aggregates    | md                                      |
| ai_artifacts  | true                                    |

## Package on PyPI

Latest release: 0.1.31, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/i2mint/oplot && cd oplot
git checkout 3f616d8fb6dabe72c7db3e9b0187f0578078f16e
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
