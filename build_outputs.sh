#!/usr/bin/env bash
# Build submission docx + PDF from the manuscript markdown set, embed figures, rename submission figures.
set -euo pipefail
PROJ="."
cd "$PROJ/manuscript"

strip_rules () { python3 -c "import sys;print('\n'.join(l for l in open(sys.argv[1]).read().split('\n') if l.strip()!='---'))" "$1"; }

# 1) clean text docx + pdf for each document
for f in manuscript supplement cover_letter response_to_reviewers; do
  [ -f "$f.md" ] || continue
  strip_rules "$f.md" > "/tmp/$f.tmp.md"
  pandoc "/tmp/$f.tmp.md" -f gfm -o "$f.docx"
  pandoc "/tmp/$f.tmp.md" -f gfm --pdf-engine=xelatex \
    -V geometry:margin=1in -V fontsize=11pt -V mainfont="Helvetica Neue" -o "$f.pdf" \
    2>/dev/null || echo "  PDF build skipped for $f (xelatex/font issue)"
done

# 2) figure-embedded manuscript docx (Table 1 + Figures 1-5 with captions)
python3 - <<'PY'
import csv
t=open('manuscript.md').read()
t='\n'.join(l for l in t.split('\n') if l.strip()!='---')
# Table 1 from CSV
rows=list(csv.reader(open('../output/tables/table1.csv')))
hdr=rows[0]; hdr[0]='Characteristic'
tbl="\n\n## Table 1\n\n**Table 1. Cohort characteristics by acute brain-injury phenotype.** AIS, acute ischemic stroke; TBI, traumatic brain injury; ICH, intracerebral hemorrhage; SAH, subarachnoid hemorrhage; SDH, subdural hemorrhage; Anoxic, anoxic-ischemic injury.\n\n"
tbl+="| "+" | ".join(hdr)+" |\n|"+"|".join(["---"]*len(hdr))+"|\n"
for r in rows[1:]:
    tbl+="| "+" | ".join(r)+" |\n"
FIGS=[("fig1_flow","Figure 1. Study flow. Derivation of the analytic cohort and baseline non-followers, and their resolution into recovery of command-following, death or hospice, and alive discharge without command-following."),
("fig2_cif","Figure 2. Competing-risks recovery of command-following. (a) Stacked cumulative incidence of first command-following, the competing death-or-hospice pathway, alive discharge without recovery, and remaining in the ICU, over 14 days among baseline non-followers, with the bootstrap 95% confidence band; the dashed line is sustained command-following (the final following period held to discharge), and the gap between it and the top of the command-following band is relapse. (b) Command-following cumulative incidence by acute brain-injury phenotype (Gray-type permutation test across phenotypes, P = .001)."),
("fig4_determinants","Figure 3. Adjusted determinants. (a) Fine-Gray subdistribution hazard ratios for command-following, adjusted for phenotype, age, sex, baseline sedation, and mechanical ventilation (ischemic stroke reference). (b) Negative-binomial incidence-rate ratios for the number of threshold crossings. Grey denotes non-significant terms."),
("fig5_sedation","Figure 4. Sedation depth and non-following examinations. (a) Percentage of examinations that were non-following by Richmond Agitation-Sedation Scale value; deep sedation (-4/-5) is shaded. (b) Relative risk of a non-following examination for each sedation contrast, with 95% confidence intervals. (c) Three-state cumulative incidence of command-following in all baseline non-followers, in those never deeply sedated, and in those never given any continuous sedative or analgesic.")]
out=t+tbl+"\n\n## Figures\n\n"
for f,cap in FIGS:
    out+=f"![](../output/figures/{f}.png)\n\n*{cap}*\n\n"
open('/tmp/mwf.md','w').write(out)
PY
pandoc /tmp/mwf.md -f gfm -o manuscript_with_figures.docx
echo "Built: $(ls *.docx *.pdf 2>/dev/null | tr '\n' ' ')"

# 3) submission figures renamed to final numbers
cd "$PROJ/output"
mkdir -p submission_figures
declare -a MAP=( "fig1_flow:Figure1" "fig2_cif:Figure2" "fig4_determinants:Figure3" "fig5_sedation:Figure4" "efig_trajectories:eFigure1" "fig6_models:eFigure2" )
for m in "${MAP[@]}"; do
  src="${m%%:*}"; dst="${m##*:}"
  cp "figures/$src.pdf" "submission_figures/$dst.pdf"
  cp "figures/$src.png" "submission_figures/$dst.png"
done
cp figures/visual_abstract_preview.png submission_figures/VisualAbstract.png 2>/dev/null || true
echo "Submission figures: $(ls submission_figures/*.pdf 2>/dev/null | sed 's#.*/##' | tr '\n' ' ')"
