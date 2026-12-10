# Hopfield networks

A C++ implementation of Hopfield networks (Hebb and pseudoinverse rules, synchronous and asynchronous updates) with Python scripts that run pattern-recall experiments under noise and generate figures for the LaTeX report.

Requires CMake, Ninja and a C++ compiler with modules support (GCC); scripts need Python with `pip install -r requirements.txt`.

## Build

```bash
cmake --preset release
cmake --build --preset release
```

Debug build with sanitizers:

```bash
cmake --preset debug
cmake --build --preset debug
```

## Test

```bash
ctest --preset debug
```

## Run

```bash
./build/release/app/hopfield_app --patterns FILE --width W --height H --out DIR [options]
python scripts/experiments.py        # full experiment grid
python scripts/plot_results.py       # figures
```

Run `hopfield_app` without arguments to see all options.

## Report

```bash
latexmk -pdf raport.tex
```
