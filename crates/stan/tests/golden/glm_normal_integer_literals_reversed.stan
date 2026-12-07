functions {
  int flatppl_regression_finite(real x) {
    return !(is_inf(x) || is_nan(x));
  }
  int flatppl_regression_finite(vector x) {
    for (i in 1:num_elements(x))
      if (!flatppl_regression_finite(x[i])) return 0;
    return 1;
  }
  int flatppl_regression_finite(matrix x) {
    for (i in 1:rows(x))
      for (j in 1:cols(x))
        if (!flatppl_regression_finite(x[i, j])) return 0;
    return 1;
  }
  int flatppl_regression_finite(array[] matrix x) {
    for (i in 1:size(x))
      if (!flatppl_regression_finite(x[i])) return 0;
    return 1;
  }
  int flatppl_regression_finite(array[] vector x) {
    for (i in 1:size(x))
      if (!flatppl_regression_finite(x[i])) return 0;
    return 1;
  }
  int flatppl_regression_finite(array[] real x) {
    for (i in 1:size(x))
      if (!flatppl_regression_finite(x[i])) return 0;
    return 1;
  }
  int flatppl_regression_check_alpha(int finite) {
    if (!finite) reject("FlatPPL regression argument alpha must be finite");
    return 1;
  }
  int flatppl_regression_check_beta(int finite) {
    if (!finite) reject("FlatPPL regression argument beta must be finite");
    return 1;
  }
}
data {
  int<lower=0> N;
  int a;
  array[2] int beta;
  array[N] int y;
}
transformed data {
  int regression_alpha_finite = flatppl_regression_finite(a);
  int regression_beta_finite = flatppl_regression_finite(beta);
}
model {
  a ~ std_normal();
  beta ~ std_normal();
  if (flatppl_regression_check_alpha(regression_alpha_finite) && flatppl_regression_check_beta(regression_beta_finite)) {
    to_vector(y) ~ normal_id_glm(to_matrix(append_row(append_row(to_vector({1, 0})', to_vector({0, 1})'), to_vector({1, 1})')), a, to_vector(beta), 1);
  }
}
