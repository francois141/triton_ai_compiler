dim T;
dim D;
dim R;
array q[R, D];
array k[T, D];
array v[T, D];
array log_lambda[T];
array l[R];
array o[R, D];

// The archived Triton launch sets IS_CAUSAL to false.
l[r] = log(sum(j in 0..T,
    exp(0.125 * sum(i in 0..D, q[r, i] * k[j, i]) + log_lambda[r] - log_lambda[j])));
o[r, d] =
    sum(j in 0..T, exp(0.125 * sum(i in 0..D, q[r, i] * k[j, i]) +
        log_lambda[r] - log_lambda[j]) * v[j, d]) /
    sum(j in 0..T, exp(0.125 * sum(i in 0..D, q[r, i] * k[j, i]) +
        log_lambda[r] - log_lambda[j]));
