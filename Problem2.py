import tools
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

## Problem 2: Maximum likelihood, minsta kvadrat

M = 10000
b = 4

# Simulera M utfall med parameter b.
x = stats.rayleigh.rvs(scale=b, size=M)

# Skapa figur och plotta histogrammet.
plt.figure()
plt.hist(x, 40, density=True)
est_ml = np.sqrt(np.mean(x**2) / 2) # Skriv din ML-skattning här från förberedelsuppgiften
est_mk = np.mean(x) * np.sqrt(2 / np.pi) # Skriv din MK-skattning här från förberedelsuppgiften

# Plotta de två skattningarna.
plt.plot(est_ml, 0.2, 'r*', markersize=10)
plt.plot(est_mk, 0.2, 'g*', markersize=10)
plt.plot(b, 0.2, 'bo')
plt.show()

## Problem 2: Maximum likelihood, minsta kvadrat (forts.)

plt.figure()                        # Skapa figur.

plt.hist(x, 40, density=True)       # Visa histogrammet.

# Plotta täthetsfunktionen för den skattade parametern.
x_grid = np.linspace(np.min(x), np.max(x), 60)
pdf = stats.rayleigh.pdf(x_grid, scale=est_ml)
plt.plot(x_grid, pdf, 'r')


plt.show()                          # Visa plotten

## Slutsats:

# Skattningen ser bra ut, och max värdet ligger kring x = 4 vilket är rimligt 
# eftersom det är parametern för Rayleigh-fördelningen