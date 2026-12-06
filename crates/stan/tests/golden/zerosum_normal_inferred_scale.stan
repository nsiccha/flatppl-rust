data {
  real y;
}
parameters {
  real<lower=0> scale;
  sum_to_zero_vector[3] effects;
}
model {
  scale ~ exponential(1);
  effects ~ normal(0, scale);
  target += log(scale) + 0.5 * log(2 * pi() * 3);
  y ~ normal(effects[1], 1);
}
