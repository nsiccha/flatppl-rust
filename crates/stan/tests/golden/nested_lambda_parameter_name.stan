functions {
  real lambda(real x_2) {
    return x_2 <= 0.5 ? x_2 : 2.0 * x_2;
  }
  real cell(vector x) {
    vector[4] cell_values;
    for (i in 1:4) {
      cell_values[i] = lambda(x[i]);
    }
    return sum(cell_values);
  }
}
data {
  real obs;
}
parameters {
  vector[4] u;
}
model {
  u ~ std_normal();
  obs ~ normal(cell(u), 1.0);
}
