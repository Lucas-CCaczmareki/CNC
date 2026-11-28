# relatório 4 - exercício 1: distância percorrida pelo veículo, integração numérica de dados tabelados
# usa as funções de methods/4_trapezoid.py e methods/4_simpson.py (+ simp38m, a 3/8 composta, adaptada),
# copiadas aqui pra esse arquivo rodar sozinho

import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from scipy.integrate import simpson as simpson_scipy   # só pra conferir
from scipy.interpolate import CubicSpline                  # só pra conferir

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
t = [0, 10, 20, 30, 40, 50, 60]                  # s
v = [0.0, 5.2, 11.8, 17.6, 21.9, 24.2, 25.0]     # m/s
n = len(t) - 1                                   # número de segmentos (7 pontos -> 6 segmentos)
h = t[1] - t[0]                                  # passo, igual pra todos (10 s)

# ---------------------------------------------------------------- letra a) Regra do Trapézio composta
s_trap = trapm(h, n, v)
print("a) Trapézio composta")
print(f"n = {n} | h = {h} s | s = {s_trap:.4f} m")

# área de cada trapézio (1 por segmento), a soma é a composta
areas = [trap(h, v[i], v[i + 1]) for i in range(n)]
print("área de cada trapézio (m) =", areas, "| soma =", sum(areas))

# confere com a lib
print("np.trapezoid =", np.trapezoid(v, t))

# Resposta da letra a:
#
# com n = 6 segmentos e h = 10 s, a Regra do Trapézio composta dá
#
# s ≈ 932,0 m
#
# Os 6 trapézios valem 26, 85, 147, 197,5, 230,5 e 246 m (a soma bate com a composta e com o np.trapezoid). Dá uma velocidade média de 932/60 ≈ 15,5 m/s, coerente com um veículo que parte do repouso e chega a 25 m/s. Como a velocidade sobe rápido no começo e depois achata (as variações de v a cada 10 s são 5,2, 6,6, 5,8, 4,3, 2,3 e 0,8 m/s), a curva fica quase toda côncava, então as retas do trapézio ficam por baixo dela e este valor tende a subestimar a distância.

# ---------------------------------------------------------------- letra b) Regra de Simpson 1/3 composta
s_s13 = simp13m(h, n, v)
print("b) Simpson 1/3 composta")
print(f"n = {n} (par, ok) | h = {h} s | s = {s_s13:.4f} m")

# confere com a lib e com a simpint (que pra n par cai na 1/3 múltipla)
print("scipy.integrate.simpson =", simpson_scipy(v, x=t))
print("simpint =", simpint(t[0], t[-1], n, v))

# referência independente só pra ter noção de ordem de grandeza (n é a resposta): integral da spline cúbica natural pelos 7 pontos
spl = CubicSpline(t, v, bc_type="natural")
print("integral da spline cúbica natural =", spl.integrate(0, 60))

# Resposta da letra b:
#
# n = 6 é par, então a 1/3 de Simpson composta se aplica direto (3 parábolas, pesos 1 4 2 4 2 4 1):
#
# s ≈ 934,667 m
#
# Bate com o scipy.integrate.simpson e com a simpint (que pra n par cai na 1/3 múltipla). É 2,67 m maior que o trapézio, na direção esperada: as parábolas acompanham a curvatura que as retas perdem. Como referência independente, a integral de uma spline cúbica natural pelos mesmos 7 pontos dá 935,56 m, na mesma vizinhança (não é o valor exato, que não temos, só serve de ordem de grandeza).

# ---------------------------------------------------------------- letra c) Regra de Simpson 3/8 composta
s_s38 = simp38m(h, n, v)
print("c) Simpson 3/8 composta")
print(f"n = {n} (múltiplo de 3, ok) | h = {h} s | s = {s_s38:.4f} m")

# n = 6 = 2 grupos de 3 segmentos (4 pontos cada): 0-30 s e 30-60 s
s_g1 = simp38(h, *v[0:4])
s_g2 = simp38(h, *v[3:7])
print(f"grupo 0-30 s: {s_g1:.4f} m | grupo 30-60 s: {s_g2:.4f} m | soma = {s_g1 + s_g2:.4f} m")

# comparação das 3 regras, todas com os 7 pontos. A diferença é em relação à 1/3 (n é o valor exato, que a gente n tem)
print("\nregra         |  s (m)    | s - s(1/3) (m) | diferença (%)")
for nome, s in (("Trapézio", s_trap), ("Simpson 1/3", s_s13), ("Simpson 3/8", s_s38)):
    print(f"{nome:<13} | {s:9.4f} | {s - s_s13:14.4f} | {100 * (s - s_s13) / s_s13:12.3f}")

# Resposta da letra c:
#
# com n = 6 = 2 × 3, a 3/8 composta aplica a 3/8 simples duas vezes, em 0-30 s (257,25 m) e em 30-60 s (678,375 m):
#
# s ≈ 935,625 m
#
# Comparando as três regras com os mesmos 7 pontos:
#
# - Trapézio: 932,000 m (-2,67 m em relação à 1/3, -0,29 %).
# - Simpson 1/3: 934,667 m.
# - Simpson 3/8: 935,625 m (+0,96 m em relação à 1/3, +0,10 %).
#
# As três ficam dentro de 3,6 m entre si (0,4 % de 935 m). As duas de Simpson quase coincidem (as duas são de ordem h⁴, só mudam o grau do polinômio e a constante do erro) e o trapézio fica abaixo, como previsto pela concavidade. Sem o valor exato não dá pra dizer qual está mais perto, só que as de Simpson são as mais confiáveis (a spline independente, 935,56 m, fica mais perto da 3/8, mas isso não prova nada).

# ---------------------------------------------------------------- letra d) Só com t = 0, 20, 40, 60 s
# pega 1 ponto a cada 2: t = 0, 20, 40, 60
t2 = t[::2]
v2 = v[::2]
n2 = len(t2) - 1     # 4 pontos -> 3 segmentos
h2 = t2[1] - t2[0]   # 20 s
print("d) pontos usados: t =", t2, "| v =", v2, f"| n = {n2} | h = {h2} s\n")

# Trapézio: serve pra qualquer n
s2_trap = trapm(h2, n2, v2)

# Simpson 1/3: n = 3 é ímpar, n fecha parábolas de 2 em 2 segmentos. A simp13m recusa (imprime o aviso e devolve nan)
print("Simpson 1/3 composta com n = 3:")
s2_s13 = simp13m(h2, n2, v2)

# Simpson 3/8: n = 3 é 1 grupo só, aplicável (1 cúbica pelos 4 pontos)
s2_s38 = simp38m(h2, n2, v2)

# a simpint (n ímpar -> 3/8 nos 3 últimos segmentos) cai na mesma coisa quando n = 3
print("simpint com n = 3 =", simpint(t2[0], t2[-1], n2, v2), "\n")

# comparação. Referência de trabalho = Simpson 1/3 com os 7 pontos (a de menor h e de ordem alta). Não é o valor exato
ref = s_s13
print(f"referência (Simpson 1/3, 7 pontos) = {ref:.4f} m\n")
print("regra         | pontos |  h (s) |  s (m)    | s - ref (m) | erro vs ref (%)")
for nome, pts, hh, s in (("Trapézio", 7, h, s_trap), ("Trapézio", 4, h2, s2_trap),
                         ("Simpson 1/3", 7, h, s_s13), ("Simpson 1/3", 4, h2, s2_s13),
                         ("Simpson 3/8", 7, h, s_s38), ("Simpson 3/8", 4, h2, s2_s38)):
    if np.isnan(s):
        print(f"{nome:<13} | {pts:6d} | {hh:6.0f} | {'não aplicável':>13}")
    else:
        print(f"{nome:<13} | {pts:6d} | {hh:6.0f} | {s:9.4f} | {s - ref:11.4f} | {erro_rel(s, ref):14.3f}")

# o erro do trapézio é proporcional a h², então dobrar o h (10 -> 20) devia multiplicar o erro por ~4
print("\nerro do trapézio com h = 20 / erro com h = 10 =", (ref - s2_trap) / (ref - s_trap))

# Resposta da letra d:
#
# com t = 0, 20, 40, 60 s sobram 4 pontos, n = 3 segmentos e h = 20 s.
#
# - Trapézio: s ≈ 924,0 m. Aplica-se a qualquer n.
# - Simpson 1/3: não é aplicável. Cada parábola gasta 2 segmentos, então n precisa ser par, e n = 3 é ímpar (a simp13m recusa e devolve nan).
# - Simpson 3/8: s ≈ 945,75 m. n = 3 é exatamente 1 grupo de 3 segmentos, uma cúbica pelos 4 pontos. A simpint com n = 3 cai na mesma conta.
#
# Pegando como referência de trabalho a 1/3 com os 7 pontos (934,667 m, que não é o valor exato): o trapézio erra por -10,67 m (1,14 %) e a 3/8 por +11,08 m (1,19 %).
#
# Efeito de usar menos pontos:
#
# - O erro do trapézio foi de 2,67 m pra 10,67 m, exatamente 4 vezes maior, o previsto pra O(h²) quando o h dobra (10 -> 20 s).
# - A diferença da 3/8 pra referência foi de 0,96 m pra 11,08 m (~12 vezes), compatível com a queda de 16 vezes esperada de O(h⁴). Como a própria referência tem erro, vale só como ordem de grandeza.
# - Com h = 20 s a Simpson 3/8 deixa de ser melhor que o trapézio: os dois erram em torno de 1,1 a 1,2 %, só com sinais opostos (o trapézio por baixo, a cúbica por cima). Uma cúbica só descreve bem uma curva se os pontos forem próximos o suficiente, e aqui uma única cúbica tem que cobrir os 60 s inteiros.
# - Os pontos de 10, 30 e 50 s foram descartados, e com eles a informação de como a velocidade evolui entre as amostras. Além disso, com 3 segmentos só o trapézio e a 3/8 fecham (a 1/3 não), então sobra menos escolha de método.
#
# Conclusão: mais pontos (menor h) valem mais que trocar de método. Os 7 pontos originais, com qualquer regra, ficam a menos de 0,4 % entre si, e com 4 pontos o erro sobe pra mais de 1 %. Os 6 segmentos originais são o menor n que serve pras duas regras de Simpson ao mesmo tempo (par e múltiplo de 3).
