#!/bin/sh
# Runs the scripts and writes their outputs and figures. Usage: sh reproduce.sh [folder ...]   (no folder: all, about half an hour on four cores)
set -e
cd "$(dirname "$0")"
export SOURCE_DATE_EPOCH=1798243200      # fixed date inside the PDFs, so that an unchanged figure gives an unchanged file
run() { echo "$1"; python3 "$1.py" > "$1.tmp"; mv "$1.tmp" "$1_output.txt"; }      # an error leaves the stored output as it was
fig() { echo "$1"; python3 "$1.py"; }

law() {
  for s in rate_coverage_law energies_and_orders order_bound activated_and_filling heating_ramps descending_edges isoconversional_edge extreme_value_domains energy_window small_steps; do run $s; done
  for s in fig_two_limits fig_energy_order_diagram fig_extreme_value_domains; do fig $s; done
}
published_models() { run rudzinski2000; run xia2007_uniform; }
measured_data() {
  run smith2016; run tait2005_parameters; run tait2005_curves
  z="python3 zubkov2007.py"
  $z data > zubkov2007_output.txt; $z fit >> zubkov2007_output.txt
  for t in constant interaction index; do echo "zubkov2007 $t"; o=$t; [ $t = constant ] && o=constant_sticking; $z $t > zubkov2007_${o}_output.txt; done
  sh zubkov2007_controls.sh > zubkov2007_controls_output.txt
  fig fig_measured_data; fig fig_zubkov2007
}
blind_test() {
  run train; python3 2_answer.py; python3 3_open_key.py > blind_output.txt
  run requirements_sweep; run error_correlation; fig fig_blind_test
}
kinetic_mc() { run migration; run exact_exchange; run attraction; fig fig_kinetic_mc; }
robustness() { run prefactor; run tails; run partial_exchange; fig fig_robustness; }

for folder in ${@:-law published_models measured_data blind_test kinetic_mc robustness}; do echo "== $folder"; ( cd "$folder" && "$folder" ); done
