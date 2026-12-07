functions {
  vector blocks(real i) {
    return [i - 0.5, i]';
  }
  matrix trajectory(vector initial, vector times) {
    array[rows(times)] vector[rows(initial)] solve_scan_y;
    {
      vector[rows(initial)] y_2 = initial;
      real t = times[1];
      for (i in 1:rows(times)) {
        y_2 = y_2 + (times[i] - t) * (2.0 * y_2);
        t = times[i];
        solve_scan_y[i] = y_2;
      }
    }
    matrix[rows(times), rows(initial)] stacked;
    for (i in 1:rows(times)) {
      stacked[i] = solve_scan_y[i]';
    }
    return stacked;
  }
}
data {
  int<lower=0> N;
  vector[N] y;
}
transformed data {
  array[2] vector[2] times_values;
  for (i in 1:2) {
    times_values[i] = blocks(([1.0, 2.0]')[i]);
  }
  vector[4] joined;
  for (i in 1:2) {
    joined[((i - 1) * 2 + 1):(i * 2)] = times_values[i];
  }
  vector[5] times = append_row([0.0]', joined);
}
parameters {
  real x;
}
model {
  matrix[5, 1] states = trajectory([x]', times);

  x ~ std_normal();
  y ~ normal(states[:, 1], 1);
}
