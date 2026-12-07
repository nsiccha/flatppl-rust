functions {
  real flatppl_lphi(real z) {
    // log Phi(z) from erfc for z >= -37: Stan's normal_lcdf derivative is an approximation.
    if (z > 0) {
      return log1m(0.5 * erfc(z / sqrt2()));
    }
    if (z >= -37) {
      return log(erfc(-z / sqrt2())) - log2();
    }
    return std_normal_lcdf(z);
  }
}
data {
  real y;
}
parameters {
  real mu;
  vector<lower=0>[2] theta;
}
model {
  mu ~ normal(0, 2);
  if (min(theta) < 0) {
    target += negative_infinity();
  } else {
    for (i in 1:2) {
      target += normal_lpdf(theta[i] | ([mu, -mu]')[i], ([1.0, 2.0]')[i]) - flatppl_lphi(1.0 * ([mu, -mu]')[i] / ([1.0, 2.0]')[i]);
    }
  }
  y ~ normal(theta[1], 1);
}
