# relatório 4 - exercício 2: volume acumulado num reservatório, integração numérica vs integral analítica
# usa as funções de methods/4_trapezoid.py e methods/4_simpson.py (+ simp38m, a 3/8 composta, adaptada),
# copiadas aqui pra esse arquivo rodar sozinho

import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from scipy.integrate import simpson as simpson_scipy, quad   # só pra conferir

# imprime uma tabela simples: colunas = lista de nomes, linhas = lista de listas
def imprimir_tabela(colunas, linhas):
    print(" | ".join(f"{c:>12}" for c in colunas))
    print("-" * (15 * len(colunas)))
    for linha in linhas:
        print(" | ".join(f"{'-':>12}" if v is None else f"{v:>12.6g}" for v in linha))

# erro relativo percentual: 100 * |valor - referência| / |referência|
def erro_rel(valor, ref):
    return 100 * abs(valor - ref) / abs(ref)

# (a) um único segmento
def trap(h, f0, f1):
    return h * (f0 + f1) / 2

# (b) múltiplos segmentos
def trapm(h, n, f):
    # copia pra n estragar o vetor original
    f = np.array(f, dtype=float)

    # n segmentos precisam de n + 1 pontos
    if len(f) != n + 1:
        print("o vetor f precisa ter n + 1 valores (n segmentos = n + 1 pontos)")
        return np.nan

    # as pontas entram 1x e os pontos de dentro 2x
    soma = f[0]
    for i in range(1, n):
        soma = soma + 2 * f[i]
    soma = soma + f[n]

    return h * soma / 2

# usa a trap do bloco dos trapézios (só no caso n = 1 da simpint)
# (1/3) 1 aplicação (2 segmentos)
def simp13(h, f0, f1, f2):
    return 2 * h * (f0 + 4 * f1 + f2) / 6

# (3/8) 1 aplicação (3 segmentos)
def simp38(h, f0, f1, f2, f3):
    return 3 * h * (f0 + 3 * (f1 + f2) + f3) / 8

# (1/3) múltipla (n par)
def simp13m(h, n, f):
    # copia pra n estragar o vetor original
    f = np.array(f, dtype=float)

    # cada parábola gasta 2 segmentos, então n ímpar n fecha. A simpint já cuida disso, aqui é só uma proteção
    if n % 2 != 0:
        print("a 1/3 de Simpson múltipla precisa de n par (use a simpint pra n ímpar)")
        return np.nan

    if len(f) < n + 1:
        print("o vetor f precisa ter pelo menos n + 1 valores")
        return np.nan

    # o i anda de 2 em 2 pelos pontos de índice ímpar (meio de cada parábola), f_{i+1} é o ponto de índice par logo depois
    soma = f[0]
    for i in range(1, n - 1, 2):
        soma = soma + 4 * f[i] + 2 * f[i + 1]

    # o último par é diferente: o f_{n-1} é meio (peso 4) mas o f_n é a ponta final (peso 1, e não 2)
    soma = soma + 4 * f[n - 1] + f[n]

    return h * soma / 3

# versão geral, qualquer n (par ou ímpar)
def simpint(a, b, n, f):
    f = np.array(f, dtype=float)

    if len(f) != n + 1:
        print("o vetor f precisa ter n + 1 valores (n segmentos = n + 1 pontos)")
        return np.nan

    h = (b - a) / n
    soma = 0.0

    if n == 1:
        # só 1 segmento: não cabe nenhuma das duas, usa o trapézio
        soma = trap(h, f[n - 1], f[n])
    else:
        m = n

        # n ímpar: guarda os 3 últimos segmentos (4 últimos pontos) pra 3/8, e o resto (m = n - 3, que é par) vai pra 1/3 múltipla
        if n % 2 != 0 and n > 1:
            soma = soma + simp38(h, f[n - 3], f[n - 2], f[n - 1], f[n])
            m = n - 3

        # m > 1 pq com n = 3, m = 0 e a 3/8 já cobriu tudo
        if m > 1:
            soma = soma + simp13m(h, m, f)

    return soma

# (3/8) composta: aplica a simp38 em cada GRUPO de 3 segmentos e soma. n precisa ser múltiplo de 3
def simp38m(h, n, f):
    # copia pra n estragar o vetor original
    f = np.array(f, dtype=float)

    # cada cúbica gasta 3 segmentos, então n que não é múltiplo de 3 n fecha
    if n % 3 != 0:
        print("a 3/8 de Simpson composta precisa de n múltiplo de 3")
        return np.nan

    if len(f) != n + 1:
        print("o vetor f precisa ter n + 1 valores (n segmentos = n + 1 pontos)")
        return np.nan

    # cada grupo usa 4 pontos (i, i+1, i+2, i+3) e o último ponto de um grupo é o primeiro do próximo
    soma = 0.0
    for i in range(0, n, 3):
        soma = soma + simp38(h, f[i], f[i + 1], f[i + 2], f[i + 3])

    return soma

# main
a, b = 0, 12      # h
fator = 3600      # h -> s (converte m³/s · h em m³)

def Q(t):
    return 10 + 12 * np.sin(np.pi * t / 12)   # m³/s

# n+1 pontos igualmente espaçados em [a, b] e os valores de Q neles (é o vetor f que as regras recebem)
def valores(n):
    ts = np.linspace(a, b, n + 1)
    return ts, Q(ts)

# ---------------------------------------------------------------- letra a) valor exato (analítico)
# primitiva e integral definida, com o sympy (frações exatas)
st = sp.symbols('t')
Q_sym = 10 + 12 * sp.sin(sp.pi * st / 12)

prim = sp.integrate(Q_sym, st)
print("a) primitiva: ∫ Q dt =", prim)

I_exata = sp.integrate(Q_sym, (st, 0, 12))
print("∫ Q dt de 0 a 12 =", I_exata, "=", float(I_exata), "m³/s · h")

V_sym = sp.simplify(3600 * I_exata)
V_exato = float(V_sym)
print("V_exato = 3600 * ∫ =", V_sym, "=", V_exato, "m³")

# confere com a integração numérica adaptativa do scipy
print("scipy quad (V) =", fator * quad(Q, a, b)[0])

# Resposta da letra a:
#
# a primitiva é ∫ Q dt = 10 t - (144/π) cos(π t / 12), e entre 0 e 12 h
#
# ∫ Q dt = 120 + 288/π ≈ 211,673 m³/s · h
#
# V_exato = 3600 (120 + 288/π) = 432000 + 1036800/π ≈ 762 023,69 m³
#
# O scipy.quad dá o mesmo valor. A vazão média no período é 211,673/12 ≈ 17,64 m³/s: os 10 m³/s fixos mais a parte senoidal, que vale 12 · 2/π ≈ 7,64 na média (meio período do seno, sempre positivo).

# ---------------------------------------------------------------- letra b) Trapézio composta, n = 6 e n = 12
resultados = {}   # (método, n) -> (h, V)

print("b) Trapézio composta")
for n in (6, 12):
    h = (b - a) / n
    _, f = valores(n)
    V = fator * trapm(h, n, f)
    resultados[("Trapézio", n)] = (h, V)
    print(f"n = {n:2d} | h = {h} h | V = {V:.2f} m³ | V - V_exato = {V - V_exato:.2f} m³ | erro relativo = {erro_rel(V, V_exato):.4f} %")

# Resposta da letra b:
#
# Regra do Trapézio composta:
#
# - n = 6 (h = 2 h): V ≈ 754 449,19 m³, erro de -7 574,50 m³, 0,9940 %.
# - n = 12 (h = 1 h): V ≈ 760 136,58 m³, erro de -1 887,11 m³, 0,2476 %.
#
# O sinal é negativo nos dois: o trapézio subestima o volume, porque Q(t) é côncava em [0, 12] (o seno entre 0 e π), então as retas ficam abaixo da curva.

# ---------------------------------------------------------------- letra c) Simpson 1/3 composta, n = 6 e n = 12
print("c) Simpson 1/3 composta")
for n in (6, 12):
    h = (b - a) / n
    _, f = valores(n)
    V = fator * simp13m(h, n, f)
    resultados[("Simpson 1/3", n)] = (h, V)
    print(f"n = {n:2d} | h = {h} h | V = {V:.2f} m³ | V - V_exato = {V - V_exato:.2f} m³ | erro relativo = {erro_rel(V, V_exato):.5f} %")

    # confere com a lib
    print(f"       scipy.integrate.simpson: V = {fator * simpson_scipy(f, x=np.linspace(a, b, n + 1)):.2f} m³")

# Resposta da letra c:
#
# Simpson 1/3 composta (n par nos dois casos):
#
# - n = 6 (h = 2 h): V ≈ 762 166,13 m³, erro de +142,44 m³, 0,01869 %.
# - n = 12 (h = 1 h): V ≈ 762 032,37 m³, erro de +8,68 m³, 0,00114 %.
#
# Bate com o scipy.integrate.simpson nos dois casos. O sinal agora é positivo (a Simpson sobrestima um pouco, pq o erro dela depende da 4ª derivada de Q, que aqui é positiva), e já é bem mais preciso que o trapézio com o mesmo n.

# ---------------------------------------------------------------- letra d) Simpson 3/8 composta, n = 6 e n = 12
print("d) Simpson 3/8 composta")
for n in (6, 12):
    h = (b - a) / n
    _, f = valores(n)
    V = fator * simp38m(h, n, f)
    resultados[("Simpson 3/8", n)] = (h, V)
    print(f"n = {n:2d} ({n // 3} grupos de 3 segmentos) | h = {h} h | V = {V:.2f} m³ | V - V_exato = {V - V_exato:.2f} m³ | erro relativo = {erro_rel(V, V_exato):.5f} %")

# Resposta da letra d:
#
# Simpson 3/8 composta (n = 6 é 2 grupos de 3 segmentos e n = 12 são 4 grupos):
#
# - n = 6 (h = 2 h): V ≈ 762 355,34 m³, erro de +331,65 m³, 0,04352 %.
# - n = 12 (h = 1 h): V ≈ 762 043,39 m³, erro de +19,70 m³, 0,00259 %.
#
# Os dois valores de n (6 e 12) são pares e múltiplos de 3 ao mesmo tempo, por isso as duas versões de Simpson se aplicam nas duas malhas.

# ---------------------------------------------------------------- letra e) tabela e discussão
print("e) tabela de resultados (V_exato = %.2f m³)\n" % V_exato)
print(f"{'método':<13}{'n':>4}{'h (h)':>8}{'V (m³)':>14}{'V - V_exato (m³)':>20}{'erro relativo (%)':>20}")
print("-" * 79)
for nome in ("Trapézio", "Simpson 1/3", "Simpson 3/8"):
    for n in (6, 12):
        h, V = resultados[(nome, n)]
        print(f"{nome:<13}{n:>4}{h:>8.1f}{V:>14.2f}{V - V_exato:>20.2f}{erro_rel(V, V_exato):>20.5f}")

# erro relativo de cada regra e a razão quando o h cai pela metade (n = 6 -> n = 12)
erros_ex2 = {nome: (erro_rel(resultados[(nome, 6)][1], V_exato), erro_rel(resultados[(nome, 12)][1], V_exato)) for nome in ("Trapézio", "Simpson 1/3", "Simpson 3/8")}
print("\nregra         | erro (n=6) | erro (n=12) | razão | ordem observada log2(razão)")
for nome, (e6, e12) in erros_ex2.items():
    print(f"{nome:<13} | {e6:10.5f} | {e12:11.6f} | {e6 / e12:5.1f} | {np.log2(e6 / e12):.2f}")

# Simpson 3/8 e 1/3 têm a mesma ordem (h^4), mas constantes de erro diferentes: erro(3/8) / erro(1/3) no mesmo n
print("\nerro(3/8) / erro(1/3): n = 6 ->", erros_ex2["Simpson 3/8"][0] / erros_ex2["Simpson 1/3"][0], "| n = 12 ->", erros_ex2["Simpson 3/8"][1] / erros_ex2["Simpson 1/3"][1])

# quantos pontos cada um gasta: Simpson 1/3 com n = 6 (7 pontos) já ganha do trapézio com n = 12 (13 pontos)?
print(f"\nSimpson 1/3 (n = 6, 7 pontos): {erros_ex2['Simpson 1/3'][0]:.4f} % | Trapézio (n = 12, 13 pontos): {erros_ex2['Trapézio'][1]:.4f} %")

# Resposta da letra e:
#
# a tabela está acima (V_exato = 762 023,69 m³). Discussão:
#
# - Os 3 métodos convergem e o erro cai com o h, cada um na sua ordem. Quando o h cai pela metade (n de 6 pra 12), o erro do trapézio cai ~4 vezes (razão 4,0, ordem observada 2,00, ou seja O(h²)) e os das duas Simpson caem ~16 vezes (razões 16,4 e 16,8, ordens 4,04 e 4,07, O(h⁴)). É exatamente o que a teoria prevê.
# - Simpson ganha muito do trapézio. Com n = 12 o trapézio erra 1 887 m³ e a 1/3 erra 8,7 m³ (~217 vezes menos). A 1/3 com n = 6 (7 pontos, 0,0187 %) já é ~13 vezes mais precisa que o trapézio com n = 12 (13 pontos, 0,2476 %): metade das avaliações e erro bem menor.
# - 1/3 contra 3/8: as duas têm a mesma ordem (h⁴), mas a 3/8 erra ~2,3 vezes mais que a 1/3 no mesmo n (2,33 com n = 6 e 2,27 com n = 12), perto de 2,25, que é a razão das constantes do erro (1/80 da 3/8 contra 1/180 da 1/3). Por isso, quando n é par, a 1/3 é a melhor escolha, e a 3/8 serve mais pra cobrir o caso de n ímpar (é o que a simpint faz com os 3 últimos segmentos).
# - Sinais: o trapézio erra pra baixo (curva côncava) e as duas Simpson pra cima, como visto nas letras anteriores.
# - Na prática: mesmo o pior caso (trapézio, n = 6) fica abaixo de 1 % (7,6 mil m³ de 762 mil), então qualquer um dos métodos já dá uma ordem de grandeza útil pro volume do reservatório, e a Simpson 1/3 com n = 12 erra menos de 9 m³, provavelmente bem abaixo da incerteza real da medição de vazão.
