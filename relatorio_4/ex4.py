# relatório 4 - exercício 4: concentração plasmática de um medicamento (modelo de 1 compartimento), Euler e RK4
# usa as funções de methods/4_euler.py e methods/4_rk4.py,
# copiadas aqui pra esse arquivo rodar sozinho

import numpy as np
import sympy as sp
import matplotlib.pyplot as plt

# imprime uma tabela simples: colunas = lista de nomes, linhas = lista de listas
def imprimir_tabela(colunas, linhas):
    print(" | ".join(f"{c:>12}" for c in colunas))
    print("-" * (15 * len(colunas)))
    for linha in linhas:
        print(" | ".join(f"{'-':>12}" if v is None else f"{v:>12.6g}" for v in linha))

# erro relativo percentual: 100 * |valor - referência| / |referência|
def erro_rel(valor, ref):
    return 100 * abs(valor - ref) / abs(ref)

def euler(f, a, b, y0, m):

    if m < 1 or b <= a:
        print("m precisa ser >= 1 e b > a")
        return np.array([]), np.array([]), 1

    h = (b - a) / m
    x = a
    y = y0

    vet_x = np.zeros(m + 1)
    vet_y = np.zeros(m + 1)
    vet_x[0] = x
    vet_y[0] = y

    fxy = f(x, y)

    # até m+1 pq o python exclui o limite superior
    for i in range(1, m + 1):
        x = a + i * h
        y = y + h * fxy

        fxy = f(x, y)
        vet_x[i] = x # aqui fica i pq python é 0-based e o pseudoalg é 1-based
        vet_y[i] = y

    # return vet_x, vet_y, info(0 deu certo, 1 deu errado)
    return vet_x, vet_y, 0

def rk4(f, a, b, y0, m):
    if m < 1 or b <= a:
        print("m precisa ser >= 1 e b > a")
        return np.array([]), np.array([]), 1

    h = (b - a) / m
    xt = a
    yt = y0

    vet_x = np.zeros(m + 1)
    vet_y = np.zeros(m + 1)
    vet_x[0] = xt
    vet_y[0] = yt

    for i in range(1, m + 1):
        # k1: inclinação no começo do passo
        x = xt
        y = yt
        k1 = f(x, y)

        # k2: inclinação no meio, usando o k1 pra andar meio passo
        x = xt + h / 2
        y = yt + h / 2 * k1
        k2 = f(x, y)

        # k3: inclinação no meio de novo, mas andando meio passo com o k2 (o x continua xt + h/2)
        y = yt + h / 2 * k2
        k3 = f(x, y)

        # k4: inclinação no fim do passo, andando o passo inteiro com o k3
        x = xt + h
        y = yt + h * k3
        k4 = f(x, y)

        # média ponderada das 4 inclinações (o meio pesa o dobro)
        xt = a + i * h # recalcula em vez de xt + h, pra n acumular erro de arredondamento
        yt = yt + h / 6 * (k1 + 2 * (k2 + k3) + k4)

        vet_x[i] = xt
        vet_y[i] = yt

    return vet_x, vet_y, 0

# main
R = 2.0         # mg/(L·h)
k_el = 0.25     # 1/h
C0 = 0.0        # mg/L
a4, b4 = 0, 12  # h
h4 = 1          # h
m4 = int((b4 - a4) / h4)   # 12 passos

# lado direito da EDO, f(t, C). Também não depende de t explicitamente
def f_conc(t, C):
    return R - k_el * C

# solução analítica (só pra medir o erro)
def C_exata(t):
    return R / k_el * (1 - np.exp(-k_el * t))

# ---------------------------------------------------------------- letra a) Euler com h = 1 h
t_e4, C_e4, info = euler(f_conc, a4, b4, C0, m4)

# tabela (o erro relativo em t = 0 não existe, pq C exata(0) = 0)
linhas = []
for i in range(m4 + 1):
    Cx = C_exata(t_e4[i])
    linhas.append([t_e4[i], C_e4[i], Cx, C_e4[i] - Cx, None if i == 0 else erro_rel(C_e4[i], Cx)])
print("a) Euler, h = 1 h | info =", info)
imprimir_tabela(["t (h)", "C Euler", "C exata", "Euler - exata", "erro rel (%)"], linhas)

print()
for tt in (4, 8, 12):
    print(f"C({tt}) = {C_e4[tt]:.6f} mg/L (Euler)")

# 1os passos à mão: C1 = C0 + h (R - k C0) = 2, C2 = C1 + h (R - k C1) = 3,5
print("\n1os passos à mão: C1 =", C0 + h4 * (R - k_el * C0), "| C2 =", 2 + h4 * (R - k_el * 2))

# forma fechada do Euler (EDO linear): C_i = (R/k) [1 - (1 - h k)^i]
fechada = R / k_el * (1 - (1 - h4 * k_el) ** np.arange(m4 + 1))
print("max|euler() - forma fechada| =", np.max(np.abs(C_e4 - fechada)))

# Resposta da letra a:
#
# Euler com h = 1 h (12 passos), onde cada passo é C_(i+1) = C_i + h (R - k C_i) = 0,75 C_i + 2. Primeiros passos à mão: C1 = 0 + 1 · (2 - 0) = 2 e C2 = 2 + (2 - 0,5) = 3,5 (bate com a função). Resultados pedidos:
#
# - C(4) ≈ 5,4688 mg/L (exata: 5,0570)
# - C(8) ≈ 7,1991 mg/L (exata: 6,9173)
# - C(12) ≈ 7,7466 mg/L (exata: 7,6017)
#
# O Euler fica acima da exata em todos os instantes: a curva é côncava (C'' < 0), então a tangente de cada passo passa por cima dela. O erro absoluto sobe até 0,412 mg/L em t = 4 h e depois cai (0,282 em t = 8 e 0,145 em t = 12), pq as duas soluções vão pro mesmo estado estacionário R/k = 8 mg/L (o ponto fixo de C -> 0,75 C + 2 também é 8). O erro relativo vai de 13,0 % (t = 1) pra 8,1 % (t = 4), 4,1 % (t = 8) e 1,9 % (t = 12). A forma fechada do Euler, C_i = 8 (1 - 0,75^i), reproduz a função, e o que erra é o fator por passo: 0,75 contra e^(-0,25) = 0,7788 da solução exata.

# ---------------------------------------------------------------- letra b) RK4 com h = 1 h
t_r4, C_r4, info = rk4(f_conc, a4, b4, C0, m4)

linhas = []
for i in range(m4 + 1):
    Cx = C_exata(t_r4[i])
    linhas.append([t_r4[i], C_r4[i], Cx, C_r4[i] - Cx, None if i == 0 else erro_rel(C_r4[i], Cx)])
print("b) RK4, h = 1 h | info =", info)
imprimir_tabela(["t (h)", "C RK4", "C exata", "RK4 - exata", "erro rel (%)"], linhas)

print()
for tt in (4, 8, 12):
    print(f"C({tt}) = {C_r4[tt]:.6f} mg/L (RK4)")

# forma fechada do RK4: cada passo multiplica (C - R/k) por P(z), z = h k
z = h4 * k_el
P = 1 - z + z**2 / 2 - z**3 / 6 + z**4 / 24
fechada = R / k_el * (1 - P ** np.arange(m4 + 1))
print("\nmax|rk4() - forma fechada| =", np.max(np.abs(C_r4 - fechada)))
print(f"fator por passo: Euler 1 - hk = {1 - z:.7f} | RK4 P(hk) = {P:.7f} | exato exp(-hk) = {np.exp(-z):.7f}")

# Resposta da letra b:
#
# RK4 com h = 1 h (12 passos, 48 avaliações de f):
#
# - C(4) ≈ 5,05685 mg/L (exata: 5,05696)
# - C(8) ≈ 6,91723 mg/L (exata: 6,91732)
# - C(12) ≈ 7,60166 mg/L (exata: 7,60170)
#
# O erro absoluto em todos os instantes é menor que 1,2e-4 mg/L (máximo de 1,18e-4 em t = 4 h), e o erro relativo máximo é de 0,0035 % (em t = 1 h). O RK4 fica levemente abaixo da exata (o contrário do Euler). Na forma fechada, cada passo multiplica (C - R/k) por P(0,25) = 0,7788086, contra 0,7788008 do exato, a diferença é o termo de grau 5 do Taylor de e^(-0,25), que o RK4 não inclui. A função bate com essa forma fechada (~1e-15).

# ---------------------------------------------------------------- letra c) erros relativos em t = 12 h
Cx12 = C_exata(12)
print(f"c) C exata(12) = {Cx12:.6f} mg/L\n")

erro_e12 = erro_rel(C_e4[12], Cx12)
erro_r12 = erro_rel(C_r4[12], Cx12)
print(f"{'método':<8}{'C(12) (mg/L)':>16}{'erro abs (mg/L)':>18}{'erro relativo (%)':>20}")
print("-" * 62)
print(f"{'Euler':<8}{C_e4[12]:>16.6f}{abs(C_e4[12] - Cx12):>18.6f}{erro_e12:>20.6f}")
print(f"{'RK4':<8}{C_r4[12]:>16.6f}{abs(C_r4[12] - Cx12):>18.6f}{erro_r12:>20.6f}")
print(f"\nerro(Euler) / erro(RK4) = {erro_e12 / erro_r12:.0f}")

# contexto: o estado estacionário é R/k, e em t = 12 h (3 constantes de tempo 1/k = 4 h) já chegou em 1 - exp(-3)
print(f"\nestado estacionário R/k = {R / k_el} mg/L | exata(12) / (R/k) = {100 * Cx12 / (R / k_el):.2f} % | Euler(12) / (R/k) = {100 * C_e4[12] / (R / k_el):.2f} %")

# onde o erro absoluto do Euler é máximo
err_e4 = np.abs(C_e4 - C_exata(t_e4))
print(f"erro absoluto máximo do Euler: {err_e4.max():.4f} mg/L em t = {t_e4[err_e4.argmax()]:.0f} h")
print(f"erro absoluto máximo do RK4: {np.max(np.abs(C_r4 - C_exata(t_r4))):.2e} mg/L")

# Resposta da letra c:
#
# erros relativos em t = 12 h (exata: C = 7,6017 mg/L):
#
# - Euler: 7,7466 mg/L, erro de 0,1449 mg/L, 1,906 %.
# - RK4: 7,6017 mg/L, erro de 4,8e-5 mg/L, 0,000631 %.
#
# O erro do Euler é ~3 000 vezes maior que o do RK4, com o mesmo h = 1 h. Pra contexto, t = 12 h são 3 constantes de tempo (1/k = 4 h), então a concentração real já está em 1 - e^(-3) = 95,0 % do estado estacionário (8 mg/L), enquanto o Euler dá 96,8 %: ele superestima a concentração em ~0,14 mg/L.

# ---------------------------------------------------------------- letra d) gráfico com as três curvas
ts = np.linspace(a4, b4, 400)

fig, ax = plt.subplots(figsize=(9, 5.5))
ax.plot(ts, C_exata(ts), "k-", linewidth=2, label="exata")
ax.plot(t_e4, C_e4, "o--", color="tab:red", label="Euler (h = 1 h)")
ax.plot(t_r4, C_r4, "s", color="tab:blue", markerfacecolor="none", markersize=8, label="RK4 (h = 1 h)")
ax.axhline(R / k_el, color="gray", linestyle=":", label="estado estacionário R/k = 8 mg/L")
ax.set_xlabel("t (h)")
ax.set_ylabel("C (mg/L)")
ax.set_title("Infusão intravenosa: concentração plasmática")
ax.legend(loc="lower right")
ax.grid(True)
plt.show()

# Resposta da letra d:
#
# no gráfico, a curva exata (preta) sobe rápido no começo e achata em direção ao estado estacionário R/k = 8 mg/L (linha pontilhada), sem passar dele. A curva do Euler (vermelha) fica sempre acima da exata, com a maior distância entre t = 3 e t = 5 h (até 0,41 mg/L), e vai fechando a diferença quando as duas se aproximam dos 8 mg/L. Os pontos do RK4 (azul) caem em cima da curva exata: o erro de ~1e-4 mg/L é ~1e-5 da escala do gráfico, então não dá pra distinguir os dois visualmente.
#
# Conclusão: com o mesmo passo h = 1 h, o RK4 acompanha a concentração com erro desprezível e o Euler só dá a forma geral da curva, com erro relativo de 13 % em t = 1 h e 8 % em t = 4 h, superestimando a concentração o tempo todo. O Euler só serviria aqui com um h bem menor (o erro dele é O(h)).
