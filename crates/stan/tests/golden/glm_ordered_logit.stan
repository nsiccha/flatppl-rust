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
  int flatppl_regression_check_cutpoints(int finite) {
    if (!finite) reject("FlatPPL regression argument cutpoints must be finite");
    return 1;
  }
}
data {
  int<lower=0> N;
  int<lower=0> N_x_1;
  int<lower=0> N_x_2;
  int<lower=0> N_cutpoints;
  array[N] int y;
  matrix[N_x_1, N_x_2] x;
  vector[N_cutpoints] cutpoints;
}
transformed data {
  int regression_x_finite = flatppl_regression_finite(x);
  int regression_cutpoints_finite = flatppl_regression_finite(cutpoints);
}
parameters {
  vector[2] beta;
}
model {
  beta ~ std_normal();
  if (flatppl_regression_check_x(regression_x_finite) && flatppl_regression_check_beta(flatppl_regression_finite(beta)) && flatppl_regression_check_cutpoints(regression_cutpoints_finite)) {
    y ~ ordered_logistic_glm(x, beta, cutpoints);
  }
}
