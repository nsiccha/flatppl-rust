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
  int flatppl_regression_check_x(int finite) {
    if (!finite) reject("FlatPPL regression argument x must be finite");
    return 1;
  }
  int flatppl_regression_check_beta(int finite) {
    if (!finite) reject("FlatPPL regression argument beta must be finite");
    return 1;
  }
}
data {
  int<lower=0> N;
  int<lower=0> N_x_1;
  int<lower=0> N_x_2;
  array[N] int y;
  matrix[N_x_1, N_x_2] x;
}
transformed data {
  int regression_x_finite = flatppl_regression_finite(x);
}
parameters {
  real<lower=0, upper=1> w;
  vector[2] beta;
}
model {
  w ~ beta(2, 2);
  beta ~ std_normal();
  target += log_mix(w, (flatppl_regression_check_x(regression_x_finite) && flatppl_regression_check_beta(flatppl_regression_finite(beta)) ? normal_id_glm_lpdf(to_vector(y) | x, 0.0, beta, 1.0) : negative_infinity()), (flatppl_regression_check_x(regression_x_finite) && flatppl_regression_check_beta(flatppl_regression_finite(beta)) ? normal_id_glm_lpdf(to_vector(y) | x, 1.0, beta, 2.0) : negative_infinity()));
}
