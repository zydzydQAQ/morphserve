#!/usr/bin/env bash
set -euo pipefail
export KAIROS_MAX_PERCENT="${KAIROS_MAX_PERCENT:-80}"
export KAIROS_MAX_USED_GIB="${KAIROS_MAX_USED_GIB:-805}"
source /shared/data/MORPHSERVE/scripts/morphserve_common.sh
kairos_check_shared_storage

PAPER_DIR="/shared/output/MORPHSERVE/osdi27-wave2-3cd8760/_paper_build/morphserve-writing"
RES_DIR="/shared/output/MORPHSERVE/osdi27-wave2-3cd8760/_paper_build/results"
W2_DIR="/shared/output/MORPHSERVE/osdi27-wave2-3cd8760"

echo "==== [PAPER-BUILD] START $(date -Is) ===="
mkdir -p "${RES_DIR}"
ln -sfn "${W2_DIR}" "${RES_DIR}/osdi27-wave2-3cd8760"
cd "${PAPER_DIR}"

# 1. Render all 5 data figures (fig3, fig6, fig7, fig8, fig9) from frozen 3cd8760 Wave-2 artifacts
python3 -u scripts/generate_data_figures.py \
  --render-pdfs \
  --force-mem \
  --results-dir "${RES_DIR}" \
  --suite-a "${W2_DIR}/merged/m23-suite-a-merged.json" \
  --vllm-omni-dir "${W2_DIR}/vllm_omni" \
  --vllm-omni-ps360 "${RES_DIR}/osdi27-r1-a0895d7/vllm-omni-8g/vanilla_vllm_omni_phase_shift_360s.json" \
  --suite-b "${W2_DIR}/suite_b_q080/m23-suite-b-report.json" \
  --ablation "${W2_DIR}/merged/m23-ablations-q110-merged.json" \
  --internvlu "${W2_DIR}/merged/m24-internvlu-merged.json" \
  --multinode "${W2_DIR}/multinode_2x8/m25-multinode-2x8-e2e-report.json" \
  --bagel-quota "${W2_DIR}/merged/m23-bagel-35gib-q0p80-merged.json" \
  --include-extra-ablations

# 2. Re-render all 4 Visio architecture/mechanism diagrams (fig1, fig2, fig4, fig5) if requested
python3 -u scripts/render_visio_pdfs_mpl.py --force-mem || echo "[INFO] render_visio_pdfs_mpl.py skipped or no --force-mem flag; checking CLI"

# 3. Verify pdffonts on all 9 PDFs if available
if command -v pdffonts >/dev/null 2>&1; then
  echo "==== [FONTS] Checking all 9 vector PDFs ===="
  for f in \
    figure/01-introduction/fig1_intro_paradigm.pdf \
    figure/02-background/fig2_cptg_models.pdf \
    figure/03-motivation/fig3_mot_memory_fabric.pdf \
    figure/04-design/fig4_architecture.pdf \
    figure/04-design/fig5_tripool_preempt.pdf \
    figure/06-evaluation/fig6_eval_slo_cdf.pdf \
    figure/06-evaluation/fig7_eval_skew_splits.pdf \
    figure/06-evaluation/fig8_eval_ablation.pdf \
    figure/06-evaluation/fig9_eval_scale_generality.pdf; do
    echo "--- ${f} ---"
    pdffonts "${f}"
  done
fi

# 4. Compile main.pdf inside container if pdflatex is present
if command -v pdflatex >/dev/null 2>&1; then
  echo "==== [LATEX] Compiling main.pdf inside container ===="
  pdflatex -interaction=nonstopmode main.tex
  bibtex main
  pdflatex -interaction=nonstopmode main.tex
  pdflatex -interaction=nonstopmode main.tex
  echo "==== [LATEX] Overfull/Undefined check ===="
  grep -nE "Overfull|Undefined|Warning: Citation|Warning: Reference|PENDING" main.log || true
  if command -v pdfinfo >/dev/null 2>&1; then
    pdfinfo main.pdf | grep -E "Pages:|Page size:"
  fi
else
  echo "[INFO] pdflatex not installed in container; PDFs rendered and ready for host compile"
fi
echo "==== [PAPER-BUILD] DONE $(date -Is) ===="
