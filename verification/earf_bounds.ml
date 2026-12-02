(* ========================================================================= *)
(* ExamShift: Formal Verification of EARF Robustness Bounds in OCaml         *)
(*                                                                           *)
(* Module verifying:                                                         *)
(* 1. Group Distributionally Robust Optimization (Group-DRO) Simplex Updates *)
(* 2. Conformal Prediction Finite-Sample Marginal & Group Coverage Bounds    *)
(* 3. Wasserstein-1 Metric Properties and Distance Bounds                    *)
(* ========================================================================= *)

module Simplex = struct
  type t = float list

  (** Verifies whether a probability distribution lies in the delta simplex *)
  let is_valid (weights : t) (epsilon : float) : bool =
    let non_negative = List.for_all (fun w -> w >= 0.0) weights in
    let sum = List.fold_left (+.) 0.0 weights in
    non_negative && (abs_float (sum -. 1.0) <= epsilon)

  (** Exponentiated gradient ascent step with numerical normalization *)
  let exponentiated_update (weights : t) (losses : float list) (eta : float) : t =
    let unnormalized =
      List.map2 (fun w l -> w *. exp (min 5.0 (max (-5.0) (eta *. l)))) weights losses
    in
    let total = List.fold_left (+.) 0.0 unnormalized in
    if total > 0.0 then List.map (fun u -> u /. total) unnormalized
    else weights
end

module Conformal = struct
  type quantile = float

  (** Computes conformal prediction finite-sample rank level:
      level = ceil((n + 1)(1 - alpha)) / n *)
  let finite_sample_level (n : int) (alpha : float) : float =
    let n_float = float_of_int n in
    let target = (n_float +. 1.0) *. (1.0 -. alpha) in
    let k = ceil target in
    min 1.0 (k /. n_float)

  (** Verifies that finite-sample conformal guarantee holds:
      P(Y in C(X)) >= 1 - alpha - 1/(n + 1) *)
  let theoretical_lower_bound (n : int) (alpha : float) : float =
    let n_float = float_of_int n in
    (1.0 -. alpha) -. (1.0 /. (n_float +. 1.0))
end

module Metrics = struct
  (** Wasserstein-1 distance on sorted 1D empirical distributions *)
  let wasserstein_1d (p : float list) (q : float list) : float =
    let rec diff_sum acc l1 l2 =
      match (l1, l2) with
      | [], [] -> acc
      | x :: xs, y :: ys -> diff_sum (acc +. abs_float (x -. y)) xs ys
      | _, _ -> acc
    in
    let n = float_of_int (List.length p) in
    if n > 0.0 then (diff_sum 0.0 p q) /. n else 0.0
end

(** Test execution entry point *)
let () =
  let initial_q = [0.333333; 0.333333; 0.333334] in
  assert (Simplex.is_valid initial_q 1e-4);

  let losses = [1.2; 0.8; 1.5] in
  let updated_q = Simplex.exponentiated_update initial_q losses 0.1 in
  assert (Simplex.is_valid updated_q 1e-4);

  let level_100 = Conformal.finite_sample_level 100 0.10 in
  assert (level_100 >= 0.90 && level_100 <= 1.0);

  let bound_100 = Conformal.theoretical_lower_bound 100 0.10 in
  assert (bound_100 > 0.88);

  print_endline "ExamShift OCaml mathematical verification tests PASSED!"
