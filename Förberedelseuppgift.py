import tools
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

### Uppgift 1

    ## (a) ML-skattning (maximum-likelihood) för b

    # Vi ställer upp likelihood funktionen med f = x/(b^2) * e^(-x^2/(2b^2)), x >= 0.
    # Man utvecklar uttrycket och tar logaritmen för att få uttryck för l(b)
    # Derivera och sätt l'(b) = 0

    # Från detta kan man lösa ut:

    # bml = sqrt(1/(2n) * sum(x^2)), där summan går över k = [1, n]

    ## (a) MK-skattning (minsta-kvadrat) för b

    # Först beräknar vi väntevärdet E[X] för fördelningen, vilket görs 
    # med E[X] = integral(x*f(x)) = integral(x*(x/(b^2) * e^(-x^2/(2b^2))))   (Där integralen går [0, inf)

    # Detta ger E[X] = b*sqrt(pi/2)

    # Vi sätter uttrycket för väntevärdet lika med medelvärdet för stickprovet och löser ut b:
    # bmk = 1/n * sqrt(2/pi) * sum(x)          där summan går över k = [1, n]

    # Svar: 
    # bml = sqrt(1/(2n) * sum(x^2)), där summan går över k = [1, n]
    # bmk = 1/n * sqrt(2/pi) * sum(x)          där summan går över k = [1, n]


### Uppgift 2

    # Om vi utgår från MK-skattningen från ovan säger centrala gränsvärdessatsen (CGS)
    # att, eftersom Xk är ett medelvärde av n oberoende och likafördelade stokastiska variabler med 
    # ändlig varians, är Xmedel (och bmk) approximativt normalfördelad om n är tillräckligt stor.

    # Eftersom det är en Rayleigh fördelning blir variansen:
    # V(X) = (2-pi/2)*b^2
    # V(bmk) = ((4/pi -1)*bmk^2)/n

    # Standardavvikelsen blir då
    # D(bmk) = bmk*(sqrt((4/pi -1)*bmk^2)/n)

    # Konfidensintervallet kan då uppskattas med approximativa metoden (grad: 1 - alpha):
    # lb = (bmk - lambda * bmk*(sqrt((4/pi -1)*bmk^2)/n), bmk + lambda * bmk*(sqrt((4/pi -1)*bmk^2)/n))
    # Där lambda är kvantilen ur standardnormalfördelningen N(0,1)

### Uppgift 3

# Idén bakom linjär regression:
    # Vi antar ett linjärt samband w_k = beta_0 + beta_1 * x_k + epsilon_k (kan liknas med y = kx + m)
    # mellan den förklarande variabeln x och responsvariabeln w, där epsilon_k är en slumpmässig
    # felterm med väntevärde 0.

    # För att skatta parametrarna beta_0 (skärning) och beta_1 (lutning) används
    # minstakvadratmetoden. Den väljer den räta linje som minimerar summan av de
    # kvadrerade lodräta avstånden (residualerna) mellan värdena
    # w_k och linjens värden: sum((w_k - (beta_0 + beta_1 * x_k))^2).

import numpy as np
import tools

# Placeholders, ersätt med relevant data när regression ska användas
x = np.array([1, 2, 3, 4, 5])
y = np.array([5, 6, 7, 8, 9])

# 1. Transformera data till en linjär modell:
#    Ursprungsmodellen är w_k = log(y_k) = beta_0 + beta_1 * x_k + epsilon_k.
#    Eftersom modellen är linjär i w_k = log(y_k) tar vi naturliga logaritmen av y.
w = np.log(y)

# 2. Skapa matrisen X med dimension (n, 2) på formen w = X * beta + epsilon:
#    - Kolumn 1 består av ettor och multipliceras med beta_0 (skärningen).
#    - Kolumn 2 består av x-värdena och multipliceras med beta_1 (lutningen).
X = np.column_stack((np.ones_like(x), x))

# 3. Skatta parametrarna med tools.regress:
#    Funktionen utför minstakvadratanpassningen och returnerar både de skattade
#    parametrarna (beta) och tillhörande konfidensintervall (beta_int).
beta, beta_int = tools.regress(X, w)

# Plocka ut de enskilda parameterskattningarna för uttrycket w_k
beta_0 = beta[0]  # Skattning av interceptet
beta_1 = beta[1]  # Skattning av lutningen

print(f"Skattad modell: w_k = {beta_0:.4f} + {beta_1:.4f} * x_k") 

#hej

