#!/bin/sh
# tables, figures and numbers -> PDF -> Word
cd "$(dirname "$0")/.." && python3 step7_figures.py && cd paper && for i in 1 2 3; do pdflatex -interaction=nonstopmode main.tex > build.log; done; python3 build_docx.py
