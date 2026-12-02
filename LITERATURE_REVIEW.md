# Literature Review — ExamShift

This review positions the project relative to four literatures: distributionally
robust optimization, covariate-shift adaptation, conformal uncertainty, and
domain generalization. The final section states the gap ExamShift actually
tests. References are listed with stable URLs; no citation is invented.

## 1. Empirical risk minimization and group robustness

Standard empirical risk minimization (ERM) minimizes the average loss over the
training distribution:

\[
\min_\theta \frac{1}{N}\sum_{i=1}^N \ell(f_\theta(x_i), y_i).
\]

ERM can have low average loss while performing poorly on under-represented
groups. Hashimoto et al. (2018) show that ERM can amplify representation
disparity in repeated loss minimization and propose a distributionally robust
alternative. Duchi and Namkoong (2018/2021) develop a general DRO framework
that seeks uniform performance across an uncertainty set of distributions.

Sagawa et al. (ICLR 2020) introduce **Group-DRO**, which minimizes the worst
group risk over a simplex of group weights and updates those weights with
exponentiated gradient ascent. Their key empirical finding is that strong
regularization is essential for worst-group generalization; DRO alone can
overfit. ExamShift adopts the Group-DRO update but treats it as one ablation
component, not as a novel contribution.

- Hashimoto, T. B., Srivastava, M., Namkoong, H., & Liang, P. (2018).
  *Fairness Without Demographics in Repeated Loss Minimization.* ICML.
  https://proceedings.mlr.press/v80/hashimoto18a.html
- Duchi, J. C., & Namkoong, H. (2021). *Learning Models with Uniform
  Performance via Distributionally Robust Optimization.* Annals of Statistics
  49(3), 1378–1406. https://doi.org/10.1214/20-AOS2004
- Sagawa, S., Koh, P. W., Hashimoto, T. B., & Liang, P. (2020).
  *Distributionally Robust Neural Networks for Group Shifts: On the Importance
  of Regularization for Worst-Case Generalization.* ICLR.
  https://arxiv.org/abs/1911.08731

## 2. Covariate shift and importance weighting

Under covariate shift, \(P_S(X) \ne P_T(X)\) while \(P(Y\mid X)\) is assumed
unchanged. Shimodaira (2000) shows that weighting the log-likelihood by the
density ratio \(p_T(x)/p_S(x)\) corrects the first-order bias of maximum
likelihood under this assumption. Sugiyama et al. (2007) and Bickel et al.
(2009) develop direct density-ratio estimation and discriminative
importance-weighting methods.

This assumption is strong. Educational cohorts can also experience **concept
shift** \(P(Y\mid X)\), for example through curriculum changes, pandemic
disruption, or test equating. ExamShift therefore reports density weighting as
an ablation component and separates source-only from transductive-unlabeled
access. It does not assume that importance weighting solves concept shift.

Kernel two-sample testing (Gretton et al., 2012) provides the maximum mean
discrepancy (MMD) used here as a multivariate shift statistic. PSI and
Wasserstein distance are used descriptively for univariate feature and target
shift.

- Shimodaira, H. (2000). *Improving Predictive Inference under Covariate Shift
  by Weighting the Log-Likelihood Function.* Journal of Statistical Planning
  and Inference 90(2), 227–244.
  https://doi.org/10.1016/S0378-3758(00)00115-4
- Sugiyama, M., Krauledat, M., & Müller, K.-R. (2007). *Covariate Shift
  Adaptation by Importance Weighted Cross Validation.* JMLR 8, 1027–1052.
- Bickel, S., Brückner, M., & Scheffer, T. (2009). *Discriminative Learning
  under Covariate Shift.* JMLR 10, 2137–2157.
- Gretton, A., Borgwardt, K., Rasch, M., Schölkopf, B., & Smola, A. (2012).
  *A Kernel Two-Sample Test.* JMLR 13, 723–773.
  https://jmlr.csail.mit.edu/papers/v13/gretton12a.html

## 3. Conformal prediction and subgroup coverage

Split conformal prediction (Vovk et al., 2005; Shafer & Vovk, 2008) constructs
prediction intervals with finite-sample marginal coverage under exchangeability:

\[
\mathbb{P}(Y \in \hat{C}(X)) \ge 1-\alpha.
\]

Marginal coverage does not imply conditional or subgroup coverage. Romano et
al. (2019) develop conformalized quantile regression for heteroscedastic
targets; Angelopoulos and Bates (2021) provide a tutorial and emphasize the
limits of distribution-free conditional guarantees. Tibshirani et al. (2019)
extend conformal prediction to covariate shift using likelihood ratios and a
weighted exchangeability assumption.

ExamShift uses split conformal calibration on a source-only held-out split,
reports marginal and income-group coverage, and implements weighted conformal
calibration as an experimental condition. Because temporal deployment violates
exchangeability, target-year coverage is described as **empirical**, not
guaranteed.

- Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a
  Random World.* Springer.
- Shafer, G., & Vovk, V. (2008). *A Tutorial on Conformal Prediction.* JMLR
  9, 371–421.
- Romano, Y., Patterson, E., & Candès, E. J. (2019). *Conformalized Quantile
  Regression.* NeurIPS. https://arxiv.org/abs/1905.03222
- Angelopoulos, A. N., & Bates, S. (2021). *A Gentle Introduction to Conformal
  Prediction and Distribution-Free Uncertainty Quantification.*
  https://arxiv.org/abs/2107.07511
- Tibshirani, R. J., Barber, R. F., Candès, E. J., & Ramdas, A. (2019).
  *Conformal Prediction Under Covariate Shift.* NeurIPS.
  https://arxiv.org/abs/1904.06019

## 4. Domain generalization

Domain generalization studies models trained on multiple source domains and
evaluated on an unseen domain. Invariant Risk Minimization (Arjovsky et al.,
2019) seeks predictors whose optimality is invariant across environments.
Risk Extrapolation (Krueger et al., 2021) penalizes differences in risk across
environments. Zhou et al. (2023) survey the field and note that many methods
have weak or inconsistent out-of-distribution gains.

WILDS (Koh et al., 2021) is a benchmark of real-world distribution shifts and
shows that models can degrade substantially outside their training
distribution. Most WILDS domains are images, molecules, or text. National
educational assessments are under-represented in this literature, and their
shift structure is different: the “domains” are years, regions, and
socioeconomic strata, and the outcomes are psychometrically scaled scores.

- Arjovsky, M., Bottou, L., Gulrajani, I., & Lopez-Paz, D. (2019). *Invariant
  Risk Minimization.* https://arxiv.org/abs/1907.02893
- Krueger, D., et al. (2021). *Out-of-Distribution Generalization via Risk
  Extrapolation (REx).* ICML.
- Zhou, K., Liu, Z., Qiao, Y., Xiang, T., & Loy, C. C. (2023). *Domain
  Generalization: A Survey.* IEEE TPAMI.
- Koh, P. W., et al. (2021). *WILDS: A Benchmark of in-the-Wild Distribution
  Shifts.* ICML. https://proceedings.mlr.press/v139/koh21a.html

## 5. ENEM microdata and educational assessment

The Brazilian National High School Exam (ENEM) is administered by INEP and
scored with item response theory. The official microdata releases contain
registration and socioeconomic questionnaire fields, school context, presence
indicators, and scores. INEP publishes data dictionaries for each edition; the
coding of some fields changes across years.

ExamShift uses the official public microdata only:

- INEP microdata page:
  https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/microdados/enem
- Brazilian General Data Protection Law (LGPD), Lei nº 13.709/2018:
  https://www.planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/l13709.htm

The 2024 and 2025 releases separate `PARTICIPANTES` and `RESULTADOS` and do not
provide a valid individual-level key. This is a privacy-preserving design
choice, not a data-quality defect. ExamShift respects it and performs only
aggregate analyses for those editions.

## 6. The gap tested by ExamShift

The literature offers mature tools for group robustness, covariate-shift
weighting, and conformal uncertainty. It offers less evidence on:

1. **Multi-year, real-world educational shift** where covariate shift, concept
   shift, and socioeconomic stratification co-occur. Most domain-generalization
   benchmarks are vision or text datasets with artificial spurious correlations.
2. **Strictly forward temporal evaluation** with all preprocessing, tuning, and
   calibration fitted on source years only. Many applied studies use random
   splits that leak future information.
3. **Subgroup-level conformal coverage** under temporal deployment, where
   exchangeability is violated and marginal coverage can hide unequal coverage.
4. **Component-level ablation** of a composite robustness framework in this
   setting, including the possibility that the combination is not better than
   its parts.

ExamShift does not claim to invent Group-DRO, importance weighting, or conformal
prediction. Its contribution is an open, reproducible benchmark and a
transparent empirical decomposition. If the ablation shows that the composite
does not help, that is the result.

## 7. What would count as a genuinely novel contribution

A future contribution would need to go beyond combining existing components.
Plausible directions include:

- environment discovery from temporal covariate structure, with a
  falsifiable guarantee or a clear failure analysis;
- a shift-aware calibration procedure with finite-sample coverage under an
  explicitly stated, testable assumption weaker than exchangeability;
- a causal or semi-synthetic benchmark that separates score-scale equating
  from genuine change in the \(Y\mid X\) relationship;
- external validation on a second national assessment with a different
  psychometric scale.

Until such a contribution is formulated and tested, EARF should be described as
an experimental composite framework.
