import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

# 1. Ladda data 
birth = np.loadtxt('data/birth.dat')

# 2. Plocka ut de fyra variablerna 

fodelsevikt = birth[:, 2]
moderns_ålder = birth[:, 3]   
moderns_längd = birth[:, 15]  
moderns_vikt  = birth[:, 14]   

variabler = [fodelsevikt, moderns_ålder, moderns_längd, moderns_vikt]
namn = ["Barnets födelsevikt", "Moderns ålder", "Moderns längd", "Moderns vikt"]

# 3. Rita 4 sannolikhetsplottar i en 2x2-figur
plt.figure(figsize=(10, 8))

for i in range(4):
    plt.subplot(2, 2, i + 1)
    
    # Filtrera ut NaN-värden så att den röda linjen syns
    x_clean = variabler[i][~np.isnan(variabler[i])]
    
    # Fånga returvärdet med _ och skicka med plt enligt instruktionen
    _ = stats.probplot(x_clean, plot=plt)
    plt.title(namn[i])

plt.tight_layout()
plt.show()

print("Resultat från Jarque-Beras test (signifikansnivå 5%):\n")

for i in range(4):
    x_clean = variabler[i][~np.isnan(variabler[i])]
    
    # Kör Jarque-Beras test
    jb_stat, p_val = stats.jarque_bera(x_clean)
    
    print(f"--- {namn[i]} ---")
    print(f"Testvariabel JB = {jb_stat:.4f}, p-värde = {p_val:.4e}")
    
    if p_val < 0.05:            # Avgör signifikansnivån
        print("Slutsats: Datan är INTE normalfördelat.\n")
    else:
        print("Slutsats: Datan kan antas vara normalfördelat.\n")



## Slutsats

# Moderns längd kan antas vara normalfördelad, följer grafen väl samt ges av Jaque-Bera testet

# Prickar på röd linje = normalfördelat.
# Över linjen = värden större än normalt (toppen: tjock högersvans, botten: tunn vänstersvans).
# Under linjen = värden mindre än normalt (toppen: tunn högersvans, botten: tjock vänstersvans).
# U-form = högerskevt. S-form = tunga svansar.

# JARQUE-BERA (H0: normalfördelat):
# Högt JB = stor avvikelse från normalfördelning. Då S och K är stora.
# p < 0.05 = INTE normalfördelat.
# p >= 0.05 = Kan antas normalfördelat.
        
        