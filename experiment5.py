# STEP 5: PREPARE ARTIFICIAL NOISE

noise_levels = [0, 0.1, 0.25, 0.5, 1.0]

rng_noise = np.random.default_rng(42)

base_noise = rng_noise.normal(
    0,
    1,
    size=X_test_scaled.shape
)

print("Noise levels:", noise_levels)
print("Noise prepared!")
