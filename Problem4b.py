import tools
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

## Problem 4: Fördelningar av givna data'
# Test med komplikationer eller ej

# Ladda datafilen.
birth = np.loadtxt('data/birth.dat')

# Definiera filter beroende på om modern röker (kolonn 20
# är 3) eller inte (kolonn 20 är 1 eller 2). Notera att
# eftersom indexering i Python börjar med noll så betecknas
# kolonn 20 med indexet 19.


frisk = (birth[:, 5] == 0)
komplikationer = (birth[:, 5] == 1)


# Extrahera födelsevikten (kolonn 3) för de två kategorierna.
x = birth[frisk, 2]
y = birth[komplikationer, 2]

## Problem 4: Fördelningar av givna data (forts.)
# Skapa en stor figur.
plt.figure(figsize=(8, 8))
# Plotta ett låddiagram över x.
plt.subplot(2, 2, 1)
plt.boxplot(x)
plt.axis([0, 2, 500, 5000])

# Plotta ett låddiagram över y.
plt.subplot(2, 2, 2)
plt.boxplot(y)
plt.axis([0, 2, 500, 5000])

# Beräkna kärnestimator för x och y. Funktionen
# gaussian_kde returnerar ett funktionsobjekt som sedan
# kan evalueras i godtyckliga punkter.
kde_x = stats.gaussian_kde(x)
kde_y = stats.gaussian_kde(y)

# Skapa ett rutnät för vikterna som vi kan använda för att
# beräkna kärnestimatorernas värden.
min_val = np.min(birth[:, 2])
max_val = np.max(birth[:, 2])
grid = np.linspace(min_val, max_val, 60)

# Plotta kärnestimatorerna.
plt.subplot(2, 2, (3, 4))
plt.plot(grid, kde_x(grid), 'b')
plt.plot(grid, kde_y(grid), 'r')
plt.show()


## Slutsats


# Medianen ligger samma för båda grupperna (komplikationer eller ej)
# Lådan för gruppen med komplikationer är större, vilket betyder att 
# det är större spridning inom intervallet.
# 
# Toppen ligger vid 3400g för båda grupperna, däremot är röda kurvan (komplikationer)
# lägre och bredare med tjockare svansar åt båda hållen. Vilket betyder att födelsevikterna
# varierar mer och har större standardavvikelse.

# Komplikationer vid graviditet verkar ej påverka medelvikt men ökar spridningen. 
# Större andel barn som föds under viktiga (< 2500g) samtidigt som fler föds överviktiga (>4500)







