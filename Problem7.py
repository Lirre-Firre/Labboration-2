import tools
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt


# Se lydelse för detta

# Temp
w = 1
X = 1
beta_hat = 1

## Problem 6: Regression
# Bilda residualerna.
res = w - X @ beta_hat
# Skapa figur.
plt.figure(figsize=(4, 8))
# Plotta kvantil-kvantil-plot för residualerna.
plt.subplot(2, 1, 1)
_ = stats.probplot(res, plot=plt)
# Plotta histogram för residualerna.
plt.subplot(2, 1, 2)
plt.hist(res, density=True)
plt.show()