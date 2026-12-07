import tools
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

# 1. Ladda data 
birth = np.loadtxt('data/birth.dat')

non_smokers = (birth[:, 19] < 3)
smokers = (birth[:, 19] == 3)

# Extrahera födelsevikten (kolonn 3) och filtrera bort eventuella NaN
x = birth[non_smokers, 2]
y = birth[smokers, 2]
x = x[~np.isnan(x)]
y = y[~np.isnan(y)]

# 2. Punktskattning av skillnaden i väntevärde
diff = np.mean(x) - np.mean(y)

# 3. Stickprovsstorlekar och stickprovsvarianser 
nx = len(x) 
ny = len(y) 

# ddof = 1 eftersom det är ett stickprov, en frihetsgrad förloras vid räkning av standardavvikelse
sx = np.std(x, ddof = 1)
sy = np.std(y, ddof = 1)

# 4. Standardfel (medelfel) och normalfördelningskvantil för 95% konfidensgrad
se = np.sqrt(sx**2 / nx + sy**2 / ny)
alpha = 0.05
lambda_alpha_2 = stats.norm.ppf(1 - alpha / 2)

# 5. Beräkna undre och övre gräns för konfidensintervallet
lower_bound = diff - lambda_alpha_2 * se
upper_bound = diff + lambda_alpha_2 * se

print(f"\nSkattad skillnad: {diff:.2f}")
print(f"95% konfidensintervall: [{lower_bound:.2f}, {upper_bound:.2f}]\n")