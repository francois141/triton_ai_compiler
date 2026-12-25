dim N;
array p[N];
array grad[N];
array avg[N];

// Exact FP32 values for the learning rate, beta1, decay factor and beta2.
p[i] = let(lr, 13743895.0 / 137438953472.0,
    let(update, (avg[i] - grad[i]) * (7549747.0 / 8388608.0) + grad[i],
        p[i] * (16777199.0 / 16777216.0) +
        where(update != 0, where(update > 0, -lr, lr), 0)));
avg[i] = (avg[i] - grad[i]) * (4152361.0 / 4194304.0) + grad[i];
