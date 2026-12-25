dim R;
dim N;
dim D;
array x[R, D];
array y[N, D];
array f_hat[R];
array g_hat[N];
array log_b[N];
array f_out[R];

// Workgroup 0 updates the first source rows.
f_out[i] = 0.5 * (f_hat[i] - log(sum(j in 0..N,
    exp(2.0 * sum(k in 0..D, x[i, k] * y[j, k]) + g_hat[j] + log_b[j]))));
