# ============================================================
# Program 6: Sampling Distributions, Z-Test and Confidence Intervals
# ============================================================
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import pandas as pd

np.random.seed(42)

# ============================================================
# SECTION A: SAMPLING DISTRIBUTION & STANDARD ERROR
# ============================================================
print("=" * 60)
print("SAMPLING DISTRIBUTION & STANDARD ERROR")
print("=" * 60)

population = np.random.normal(mu := 50, sigma := 10, 100000)
print(f"\nPopulation: N(μ={mu}, σ={sigma})")
print(f"Population Mean: {np.mean(population):.4f}")
print(f"Population Std : {np.std(population):.4f}")

sample_sizes = [5, 10, 30, 50, 100]
print(f"\n{'n':<8} {'Theoretical SE':<18} {'Simulated SE':<18} {'Sim.Mean':<12}")
print("-" * 56)

for n in sample_sizes:
    means = [np.mean(np.random.choice(population, n)) for _ in range(3000)]
    theoretical_se = sigma / np.sqrt(n)
    simulated_se = np.std(means)
    print(f"{n:<8} {theoretical_se:<18.6f} {simulated_se:<18.6f} {np.mean(means):<12.4f}")

# ============================================================
# SECTION B: CONFIDENCE INTERVALS
# ============================================================
print("\n" + "=" * 60)
print("CONFIDENCE INTERVALS")
print("=" * 60)

sample_data = np.random.normal(mu, sigma, 100)
x_bar = np.mean(sample_data)
se = sigma / np.sqrt(len(sample_data))
print(f"\nSample (n=100): x̄ = {x_bar:.4f}, σ = {sigma}, SE = {se:.4f}")

print("\nConfidence Intervals (known σ):")
for conf, z_crit in [(90, 1.645), (95, 1.960), (99, 2.576)]:
    lower = x_bar - z_crit * se
    upper = x_bar + z_crit * se
    print(f" {conf}% CI: ({lower:.4f}, {upper:.4f}) [z={z_crit}, width={upper-lower:.4f}]")
    print(f" Contains μ={mu}? {lower <= mu <= upper}")

# Coverage Verification
print("\nCI Coverage Verification (1000 samples, 95% CI):")
coverage_count = 0
for _ in range(1000):
    s = np.random.normal(mu, sigma, 100)
    xb = np.mean(s)
    lo, hi = xb - 1.96 * se, xb + 1.96 * se
    if lo <= mu <= hi:
        coverage_count += 1
print(f" Actual coverage: {coverage_count/1000*100:.1f}% (expected 95%)")

# ============================================================
# SECTION C: ONE-SAMPLE Z-TEST (Large Sample)
# ============================================================
print("\n" + "=" * 60)
print("ONE-SAMPLE Z-TEST (Large Sample, Known σ)")
print("=" * 60)

sample = np.random.normal(52, 10, 50)
mu0 = 50
sigma_known = 10
n = len(sample)
x_bar = np.mean(sample)
z_stat = (x_bar - mu0) / (sigma_known / np.sqrt(n))
p_two = 2 * (1 - stats.norm.cdf(abs(z_stat)))
p_right = 1 - stats.norm.cdf(z_stat)

print(f"\nH₀: μ = {mu0} vs H₁: μ ≠ {mu0}")
print(f" n = {n}, x̄ = {x_bar:.4f}, σ = {sigma_known}")
print(f" Z = (x̄ - μ₀) / (σ/√n) = {z_stat:.4f}")
print(f" p-value (two-tailed) = {p_two:.4f}")
print(f" p-value (right-tailed)= {p_right:.4f}")
print(f" Decision (α=0.05, two): {'REJECT H₀' if p_two < 0.05 else 'FAIL TO REJECT H₀'}")

# ============================================================
# SECTION D: TWO-SAMPLE Z-TEST
# ============================================================
print("\n" + "=" * 60)
print("TWO-SAMPLE Z-TEST (Large Samples)")
print("=" * 60)

g1 = np.random.normal(75, 12, 80)
g2 = np.random.normal(70, 10, 75)
z_two = (np.mean(g1) - np.mean(g2)) / np.sqrt(np.var(g1) / len(g1) + np.var(g2) / len(g2))
p_two_samp = 2 * (1 - stats.norm.cdf(abs(z_two)))

print(f"\nH₀: μ₁ = μ₂ vs H₁: μ₁ ≠ μ₂")
print(f" Group 1: n={len(g1)}, x̄={np.mean(g1):.4f}, s={np.std(g1):.4f}")
print(f" Group 2: n={len(g2)}, x̄={np.mean(g2):.4f}, s={np.std(g2):.4f}")
print(f" Z = {z_two:.4f}")
print(f" p-value = {p_two_samp:.4f}")
print(f" Decision: {'REJECT H₀' if p_two_samp < 0.05 else 'FAIL TO REJECT H₀'}")

# ============================================================
# SECTION E: Z-TEST FOR PROPORTION (Test of Attributes)
# ============================================================
print("\n" + "=" * 60)
print("Z-TEST FOR PROPORTION")
print("=" * 60)

# Single Proportion Test
n_prop, x_prop = 200, 90
p0 = 0.40
p_hat = x_prop / n_prop
z_prop = (p_hat - p0) / np.sqrt(p0 * (1 - p0) / n_prop)
p_val_prop = 2 * (1 - stats.norm.cdf(abs(z_prop)))

print(f"\nSingle Proportion Test:")
print(f" H₀: p = {p0} vs H₁: p ≠ {p0}")
print(f" n={n_prop}, x={x_prop}, p̂={p_hat:.4f}")
print(f" Z = {z_prop:.4f}, p-value = {p_val_prop:.4f}")
print(f" Decision: {'REJECT H₀' if p_val_prop < 0.05 else 'FAIL TO REJECT H₀'}")

# 95% CI for proportion
ci_lo = p_hat - 1.96 * np.sqrt(p_hat * (1 - p_hat) / n_prop)
ci_hi = p_hat + 1.96 * np.sqrt(p_hat * (1 - p_hat) / n_prop)
print(f" 95% CI for p: ({ci_lo:.4f}, {ci_hi:.4f})")

# ============================================================
# VISUALIZATION
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('Sampling Distributions, Z-Tests & Confidence Intervals', fontsize=16, fontweight='bold')

# 1. Sampling Distribution
colors = ['steelblue', 'green', 'orange', 'red', 'purple']
for n, color in zip(sample_sizes, colors):
    means = [np.mean(np.random.choice(population, n)) for _ in range(3000)]
    axes[0, 0].hist(means, bins=50, density=True, alpha=0.5, label=f'n={n}', color=color)
axes[0, 0].axvline(mu, color='black', linestyle='--', linewidth=2, label=f'μ={mu}')
axes[0, 0].set_title('Sampling Distributions of X̄')
axes[0, 0].set_xlabel('Sample Mean')
axes[0, 0].legend(fontsize=8)

# 2. CI Coverage
np.random.seed(0)
fig_ci, ax_ci = plt.subplots(figsize=(5, 8))
for i in range(50):
    s = np.random.normal(mu, sigma, 100)
    xb = np.mean(s)
    lo, hi = xb - 1.96 * se, xb + 1.96 * se
    color = 'green' if lo <= mu <= hi else 'red'
    ax_ci.plot([lo, hi], [i, i], color=color, linewidth=1.5, alpha=0.8)
ax_ci.axvline(mu, color='black', linewidth=2, linestyle='--')
ax_ci.set_title('95% Confidence Intervals\n(50 samples)')
ax_ci.set_xlabel('Value')
plt.tight_layout()
plt.savefig('ci_coverage.png', dpi=100, bbox_inches='tight')
plt.close(fig_ci)

axes[0, 1].imshow(plt.imread('ci_coverage.png'))
axes[0, 1].axis('off')
axes[0, 1].set_title('CI Coverage Simulation')

# 3. Z-Test Distribution
x_z = np.linspace(-4, 4, 300)
axes[0, 2].plot(x_z, stats.norm.pdf(x_z), 'b-', linewidth=2)
z_crit_val = 1.96
axes[0, 2].fill_between(x_z, stats.norm.pdf(x_z), where=(x_z >= z_crit_val), alpha=0.4, color='red', label='Rejection Region')
axes[0, 2].fill_between(x_z, stats.norm.pdf(x_z), where=(x_z <= -z_crit_val), alpha=0.4, color='red')
axes[0, 2].axvline(z_stat, color='green', linestyle='--', linewidth=2, label=f'Z={z_stat:.2f}')
axes[0, 2].set_title('One-Sample Z-Test Distribution')
axes[0, 2].legend()

# 4. SE vs Sample Size
n_vals = np.arange(5, 201, 5)
se_vals = sigma / np.sqrt(n_vals)
axes[1, 0].plot(n_vals, se_vals, 'b-o', markersize=4, linewidth=2)
axes[1, 0].set_title('Standard Error vs Sample Size')
axes[1, 0].set_xlabel('Sample Size (n)')
axes[1, 0].set_ylabel('Standard Error (SE)')
axes[1, 0].grid(True, alpha=0.3)

# 5. CI Width vs Confidence Level
z_crits = [1.282, 1.645, 1.960, 2.326, 2.576]
conf_levels = [80, 90, 95, 98, 99]
ci_widths = [2 * z * se for z in z_crits]
axes[1, 1].bar([f'{c}%' for c in conf_levels], ci_widths, color='steelblue', edgecolor='black', alpha=0.8)
axes[1, 1].set_title('CI Width vs Confidence Level')
axes[1, 1].set_xlabel('Confidence Level')
axes[1, 1].set_ylabel('CI Width')

# 6. Proportion CI
p_vals = np.linspace(0.01, 0.99, 200)
ci_width_p = [2 * 1.96 * np.sqrt(p * (1 - p) / 200) for p in p_vals]
axes[1, 2].plot(p_vals, ci_width_p, 'purple', linewidth=2)
axes[1, 2].axvline(0.5, color='red', linestyle='--', label='Widest at p=0.5')
axes[1, 2].axvline(p_hat, color='green', linestyle='--', label=f'p̂={p_hat:.2f}')
axes[1, 2].set_title('CI Width for Proportions (n=200)')
axes[1, 2].set_xlabel('Proportion p')
axes[1, 2].set_ylabel('95% CI Width')
axes[1, 2].legend()

plt.tight_layout()
plt.savefig('P6_sampling_ztest.png', dpi=150, bbox_inches='tight')
plt.show()
print("\nProgram 6 Completed Successfully.")
