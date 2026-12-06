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
  int flatppl_regression_check_nu(int finite) {
    if (!finite) reject("FlatPPL regression argument nu must be finite");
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
  int flatppl_regression_check_sigma(int finite) {
    if (!finite) reject("FlatPPL regression argument sigma must be finite");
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
  real<lower=0> nu;
  real alpha;
  vector[2] beta;
  real<lower=0> sigma;
}
model {
  nu ~ gamma(2.0, 0.5);
  alpha ~ std_normal();
  beta ~ std_normal();
  sigma ~ exponential(1);
  if (flatppl_regression_check_x(regression_x_finite) && flatppl_regression_check_nu(flatppl_regression_finite(nu)) && flatppl_regression_check_alpha(flatppl_regression_finite(alpha)) && flatppl_regression_check_beta(flatppl_regression_finite(beta)) && flatppl_regression_check_sigma(flatppl_regression_finite(sigma))) {
    y ~ student_t(nu, alpha + x * beta, sigma);
  }
}
