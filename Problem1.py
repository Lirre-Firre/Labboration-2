import tools
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

## Problem 1: Simulering av konfidensintervall

# Parametrar
n = 25             # Antal mätningar
mu = 2              # Väntevärdet
sigma = 1           # Standardavvikelsen
alpha = 0.05        # Ett minus konfidensgraden
m = 100             # Antal intervall


x = stats.norm.rvs(loc=mu, scale=sigma, size=(m, n))  # Simulera n observationer för varje intervall.

xbar = np.mean(x, axis=-1)                            # Skatta mu med medelvärdet.

lambda_alpha_2 = stats.norm.ppf(1 - alpha / 2)        # Beräkna kvantilerna och standardavvikelsen för
                                                      # medelvärdet.
D = sigma / np.sqrt(n)                                # Standardavvikelsen

# Beräkna undre och övre gränserna.
undre = xbar - lambda_alpha_2 * D
övre = xbar + lambda_alpha_2 * D

## Problem 1: Simulering av konfidensintervall (forts.)
# Skapa en figur med storlek 4 Ö 8 tum.

plt.figure(figsize=(4, 8))
# Rita upp alla intervall
for k in range(m):
    # Rödmarkera alla intervall som missar mu.
    if övre[k] < mu or undre[k] > mu:
        color = 'r'
    else:
        color = 'b'

    plt.plot([undre[k], övre[k]], [k, k], color)
    # Fixa till gränserna så att figuren ser lite bättre ut.

b_min = np.min(undre)
b_max = np.max(övre)
plt.axis([b_min, b_max, -1, m])
# Rita ut det sanna värdet.
plt.plot([mu, mu], [-1, m], 'g')
# Visa plotten.

plt.show()


## Slutsats:
# Horisontella strecken visar konfidensintervallen och de tal mu som innehålls från de 25 körningar som gjorts
# Det gröna vertikala strecket visar väntevärdet mu = 2

# Antalet intervall som missar mu varierar från 3 - 9 st ungefär av de 100 körningar. 
# Men i snitt verkar ungefär 95 av intervallen innehålla mu = 2 vilket är förväntat

# Varierad parameter:       Resultat:
# mu                        Ändrar vart intervallen befinner sig, resultatet verkar vara samma,
#                           med avseende på konfidensgrad

# sigma                     Ändrar längden (avvikelsen) på intervallen med mu som mittpunkt. Lägre standaardavvikelse
#                           ger tätare intervall

# n                         Om den minskas så ökar variationen, intervallen blir längre och varierar mer
#                           om n sätts till exempelvis 100 ligger de flesta värden vid mu +- sigma/2
#                           större n -> mindre standardavvikelse 

# alpha                     Avgör i snitt hur många körningar i procent som missar väntevärdet 
#                           Ökad alpha -> Minskad konfidensgrad              