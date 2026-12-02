#!/usr/bin/env php
<?php
/**
 * ExamShift Scientific Report & LaTeX Exporter in PHP
 * 
 * Formats empirical results from JSON experiment outputs into LaTeX tables
 * for scientific papers and generates HTML summaries.
 */

$reportsDir = __DIR__ . '/../reports';

function loadJsonReport($path) {
    if (!file_exists($path)) {
        fwrite(STDERR, "Warning: Report file not found: $path\n");
        return null;
    }
    $content = file_get_contents($path);
    return json_decode($content, true);
}

// 1. Process Experiment A (Temporal Generalization)
$expAPath = $reportsDir . '/experiment_a_temporal_development.json';
$expA = loadJsonReport($expAPath);

$latexTableA = "\\begin{table}[t]\n\\centering\n\\caption{Temporal Generalization Degradation (Train: 2018--2020)}\n\\label{tab:temporal}\n";
$latexTableA .= "\\begin{tabular}{lccccc}\n\\toprule\n";
$latexTableA .= "Model & Train MAE & 2021 MAE & 2022 MAE & 2023 MAE & RPD (2023) \\\\\n\\midrule\n";

if ($expA && isset($expA['models'])) {
    foreach ($expA['models'] as $mName => $mData) {
        $trainMae = number_format($mData['in_domain_train']['mae'], 2);
        $t21 = number_format($mData['temporal_tests']['2021']['mae'] ?? 0, 2);
        $t22 = number_format($mData['temporal_tests']['2022']['mae'] ?? 0, 2);
        $t23 = number_format($mData['temporal_tests']['2023']['mae'] ?? 0, 2);
        $rpd = number_format(($mData['temporal_tests']['2023']['rpd'] ?? 0) * 100, 1) . "\\%";
        $latexTableA .= sprintf("%-15s & %s & %s & %s & %s & %s \\\\\n", $mName, $trainMae, $t21, $t22, $t23, $rpd);
    }
}
$latexTableA .= "\\bottomrule\n\\end{tabular}\n\\end{table}\n";

// 2. Process Experiment D (EARF Ablation)
$expDPath = $reportsDir . '/experiment_d_earf_ablation_development.json';
$expD = loadJsonReport($expDPath);

$latexTableD = "\\begin{table}[t]\n\\centering\n\\caption{EARF Algorithmic Ablation Study on Out-of-Domain 2023 Cohort}\n\\label{tab:earf_ablation}\n";
$latexTableD .= "\\begin{tabular}{lcccccc}\n\\toprule\n";
$latexTableD .= "Mode & Test MAE & \$R^2\$ & Worst-Group MAE & Disparity & PICP (90\\%) & MPIW \\\\\n\\midrule\n";

if ($expD && isset($expD['ablations'])) {
    foreach ($expD['ablations'] as $mode => $res) {
        $mae = number_format($res['regression']['mae'], 2);
        $r2 = number_format($res['regression']['r2'], 3);
        $wg = number_format($res['subgroup_robustness']['worst_group_mae'], 2);
        $disp = number_format($res['subgroup_robustness']['disparity_ratio'], 3);
        $picp = number_format($res['conformal_calibration']['overall_picp'], 3);
        $mpiw = number_format($res['conformal_calibration']['overall_mpiw'], 1);
        $latexTableD .= sprintf("%-12s & %s & %s & %s & %s & %s & %s \\\\\n", $mode, $mae, $r2, $wg, $disp, $picp, $mpiw);
    }
}
$latexTableD .= "\\bottomrule\n\\end{tabular}\n\\end{table}\n";

// Output tables
file_put_contents($reportsDir . '/table_temporal_exp_a.tex', $latexTableA);
file_put_contents($reportsDir . '/table_earf_ablation_exp_d.tex', $latexTableD);

echo "Successfully exported LaTeX publication tables to {$reportsDir}/\n";
echo "1. table_temporal_exp_a.tex\n";
echo "2. table_earf_ablation_exp_d.tex\n";
?>
