data {
  real theta;
  real scale;
}
parameters {
  vector[3] obs;
}
model {
  obs ~ normal(theta, scale);
  theta ~ std_normal();
  scale ~ lognormal(theta, 1);
}
