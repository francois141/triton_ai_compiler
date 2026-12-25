dim R;
dim N;
dim TARGET;
array logits[N];
array bias[N];
array logprobs[R];
array log_z[R];

// TARGET is one-based. N + 1 represents the ignored label.
log_z[r] = where(TARGET <= N,
    log(sum(j in 0..N, exp(1.25 * (logits[j] + bias[j])))), 0.0);
logprobs[r] = where(TARGET <= N,
    1.25 * (logits[TARGET - 1] + bias[TARGET - 1]) -
    log(sum(j in 0..N, exp(1.25 * (logits[j] + bias[j])))), 0.0);
