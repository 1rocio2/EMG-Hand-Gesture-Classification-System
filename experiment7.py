# STEP 7: VISUALISE THE RESULTS

x = np.arange(len(noise_levels))
width = 0.35

plt.figure(figsize=(10, 6))

plt.bar(
    x - width/2,
    results_df["SVM accuracy (%)"],
    width,
    label="SVM"
)

plt.bar(
    x + width/2,
    results_df["Random Forest accuracy (%)"],
    width,
    label="Random Forest"
)

plt.title("Effect of Artificial Feature Noise on Gesture Classification")
plt.xlabel("Artificial noise level (standardised feature units)")
plt.ylabel("Accuracy (%)")

plt.xticks(x, noise_levels)
plt.ylim(85, 105)

plt.legend()
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("noise_experiment_results.png", dpi=300)
plt.show()
