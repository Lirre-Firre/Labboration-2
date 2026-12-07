import tools
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

# Ladda data 
# Kolonn 0 är årtal (x) och kolonn 1 är antalet transistorer per ytenhet (y)
data = np.loadtxt('data/moore.dat')
x = data[:, 0]
y = data[:, 1]

# Logaritmera y för att få en linjär modell: w = beta_0 + beta_1 * x
w = np.log(y)

# Bilda matrisen X med en ettkolonn och x-värdena
n = len(x)
X = np.column_stack((np.ones(n), x))

# Skatta parametrarna beta_list = (beta_0, beta_1) 
beta_list, _ = tools.regress(X, w)

res = w - X @ beta_list

# Skapa figur.
plt.figure(figsize=(4, 8))

# Plotta kvantil-kvantil-plot för residualerna.
plt.subplot(2, 1, 1)

_ = stats.probplot(res, plot=plt)

# Plotta histogram för residualerna.
plt.subplot(2, 1, 2)
plt.hist(res, density=True)
plt.show()

# Prediktion för år 2025
x_2025 = 2025
w_2025 = beta_list[0] + beta_list[1] * x_2025
y_2025 = np.exp(w_2025)  # Transformera tillbaka

print(f"Predikterat log(antal transistorer) år 2025: {w_2025:.4f}")
print(f"Predikterat antal transistorer per ytenhet år 2025: {y_2025:.4e}")