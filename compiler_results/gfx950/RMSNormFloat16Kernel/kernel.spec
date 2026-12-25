dim D;
array x[D];
array weight[D];
array output[D];

// Exact value of 1e-6 rounded to FP32 (0x358637bd).
output[i] = let(eps, 8796093.0 / 8796093022208.0,
    x[i] * weight[i] / sqrt(sum(k in 0..D, x[k] * x[k]) / D + eps));
