# relatório 4 - exercício 3: lei de resfriamento de Newton, métodos de Euler e Runge-Kutta de 4a ordem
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
k_res = 0.08    # 1/min
Ta = 25         # °C (ambiente)
T0 = 180        # °C (peça saindo do forno)
a3, b3 = 0, 40  # min

# lado direito da EDO, f(t, T). Não depende de t explicitamente, mas as funções euler e rk4 esperam f(x, y)
def f_res(t, T):
    return -k_res * (T - Ta)

# solução analítica (só pra medir o erro)
def T_exata(t):
    return Ta + (T0 - Ta) * np.exp(-k_res * t)

# h = 5 min -> m = 8 passos | h = 2.5 min -> m = 16 passos
malhas = ((5, 8), (2.5, 16))

# ---------------------------------------------------------------- letra a) Método de Euler
# o Euler está na biblioteca (methods/4_euler.py). Aqui a conferência: o 1o passo à mão, com h = 5
h = 5
T1 = T0 + h * (-k_res * (T0 - Ta))
print(f"a) 1o passo à mão (h = 5): T1 = {T0} + {h} * [-{k_res} * ({T0} - {Ta})] = {T1}")

# como a EDO é linear, cada passo de Euler multiplica (T - Ta) por (1 - h k), então tem forma fechada: T_i = Ta + (T0 - Ta) (1 - h k)^i
for h, m in malhas:
    t_e, T_e, info = euler(f_res, a3, b3, T0, m)
    fechada = Ta + (T0 - Ta) * (1 - h * k_res) ** np.arange(m + 1)
    print(f"h = {h}: euler()[1] = {T_e[1]} | max|euler() - forma fechada| = {np.max(np.abs(T_e - fechada)):.2e} | info = {info}")

# o exato multiplica (T - Ta) por exp(-h k) a cada passo. O Euler usa o 1 - h k, que é o Taylor de grau 1 desse exp
for h, m in malhas:
    print(f"h = {h}: fator por passo do Euler (1 - hk) = {1 - h * k_res:.5f} | do exato exp(-hk) = {np.exp(-h * k_res):.5f}")

# Resposta da letra a:
#
# o Euler está implementado em euler(f, a, b, y0, m) (methods/4_euler.py): em cada passo T_(i+1) = T_i + h [-k (T_i - Ta)]. O 1º passo à mão com h = 5 é
#
# T1 = 180 + 5 · [-0,08 · (180 - 25)] = 180 - 62 = 118 °C
#
# e a função devolve exatamente 118 (com h = 2,5 o 1º passo é 149). Como a EDO é linear, cada passo do Euler multiplica (T - Ta) por (1 - hk), o que dá a forma fechada T_i = Ta + (T0 - Ta)(1 - hk)^i, e a função bate com ela (diferença ~1e-14).
#
# Isso já mostra o erro do método: a solução exata multiplica por e^(-hk) a cada passo, e o Euler usa só o Taylor de grau 1 dele, 1 - hk. Com h = 5 são 0,6000 contra 0,6703, e com h = 2,5 são 0,8000 contra 0,8187. O Euler esfria rápido demais. Ele continua estável porque |1 - hk| < 1 (isso só falharia com h > 2/k = 25 min).

# ---------------------------------------------------------------- letra b) Euler com h = 5 min e h = 2,5 min
euler_res = {}
for h, m in malhas:
    euler_res[h] = euler(f_res, a3, b3, T0, m)[:2]

t5, T_e5 = euler_res[5]
t25, T_e25 = euler_res[2.5]

# tabela nos tempos múltiplos de 5 min, que existem nas duas malhas (a de h = 2,5 tem o dobro de pontos: índice 2i)
linhas = []
for i in range(len(t5)):
    Tx = T_exata(t5[i])
    linhas.append([t5[i], Tx, T_e5[i], erro_rel(T_e5[i], Tx), T_e25[2 * i], erro_rel(T_e25[2 * i], Tx)])
print("b) Euler")
imprimir_tabela(["t (min)", "T exata", "Euler h=5", "erro (%)", "Euler h=2,5", "erro (%)"], linhas)

# onde o erro absoluto é máximo
err5 = np.abs(T_e5 - T_exata(t5))
err25 = np.abs(T_e25 - T_exata(t25))
print(f"\nerro absoluto máximo: h = 5 -> {err5.max():.3f} °C em t = {t5[err5.argmax()]} min | h = 2,5 -> {err25.max():.3f} °C em t = {t25[err25.argmax()]} min")
print("sinal do erro (Euler - exato) em todos os pontos < 0?", np.all(T_e5[1:] < T_exata(t5[1:])) and np.all(T_e25[1:] < T_exata(t25[1:])))

# Resposta da letra b:
#
# Euler em t = 40 min: h = 5 dá T ≈ 27,603 °C e h = 2,5 dá T ≈ 29,363 °C (a solução exata é 31,318 °C). A tabela acima compara as duas malhas com a exata nos tempos múltiplos de 5 min.
#
# - O Euler fica abaixo da solução exata em todos os pontos. Faz sentido: a curva de resfriamento é convexa (T'' > 0), então a reta tangente em cada passo fica por baixo dela, e o erro se acumula.
# - O erro absoluto é máximo no começo, na parte mais rápida do transiente: 13,85 °C em t = 10 min (h = 5) e 6,23 °C em t = 12,5 min (h = 2,5). Depois ele cai, pq a temperatura vai se aproximando do ambiente. Já o erro relativo em T chega ao máximo perto de t = 20 a 25 min (19,9 % com h = 5 e 9,4 % com h = 2,5).
# - Cortar o h pela metade corta o erro por ~2 (em t = 40: 3,715 -> 1,955 °C, razão 1,90), o comportamento O(h) do método.

# ---------------------------------------------------------------- letra c) Método RK4
# o RK4 está na biblioteca (methods/4_rk4.py). Conferência: o 1o passo à mão, com h = 5, mostrando k1..k4
h = 5
k1 = f_res(0, T0)
k2 = f_res(h / 2, T0 + h / 2 * k1)
k3 = f_res(h / 2, T0 + h / 2 * k2)
k4 = f_res(h, T0 + h * k3)
T1 = T0 + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
print("c) 1o passo à mão (h = 5)")
print(f"k1 = {k1:.4f} | k2 = {k2:.4f} | k3 = {k3:.4f} | k4 = {k4:.4f}")
print(f"T1 = {T0} + {h}/6 * (k1 + 2 k2 + 2 k3 + k4) = {T1:.6f}")

# na EDO linear, cada passo de RK4 multiplica (T - Ta) por P(z) = 1 - z + z²/2 - z³/6 + z⁴/24, com z = h k (o Taylor de grau 4 do exp(-z))
for h, m in malhas:
    z = h * k_res
    P = 1 - z + z**2 / 2 - z**3 / 6 + z**4 / 24
    t_r, T_r, info = rk4(f_res, a3, b3, T0, m)
    fechada = Ta + (T0 - Ta) * P ** np.arange(m + 1)
    print(f"\nh = {h}: rk4()[1] = {T_r[1]:.6f} | max|rk4() - forma fechada| = {np.max(np.abs(T_r - fechada)):.2e} | info = {info}")
    print(f"        fator por passo do RK4 P(hk) = {P:.7f} | do exato exp(-hk) = {np.exp(-z):.7f}")

# Resposta da letra c:
#
# o RK4 está implementado em rk4(f, a, b, y0, m) (methods/4_rk4.py). Nota sobre o enunciado: ele escreve os argumentos de t de k2, k3 e k4 meio embaralhados (f(t_i, + h/2 ...)), e eu usei o RK4 clássico, com t_i + h/2 em k2 e k3 e t_i + h em k4. Como a f aqui não depende de t, isso nem muda a conta.
#
# O 1º passo à mão com h = 5:
#
# k1 = -12,4, k2 = -9,92, k3 = -10,416, k4 = -8,2336 e T1 = 180 + 5/6 (k1 + 2 k2 + 2 k3 + k4) = 128,912 °C
#
# (o valor exato em t = 5 é 128,8996, então o 1º passo já erra só 0,012 °C, contra 10,9 °C do Euler). A função devolve o mesmo valor. Na EDO linear, cada passo do RK4 multiplica (T - Ta) por P(z) = 1 - z + z²/2 - z³/6 + z⁴/24, com z = hk, e a função bate com essa forma fechada (~1e-14). O RK4 é basicamente o Taylor de grau 4 de e^(-z): com h = 5 o fator é 0,67040 contra 0,67032 do exato (o Euler dava 0,6), e com h = 2,5 é 0,818733 contra 0,818731.

# ---------------------------------------------------------------- letra d) RK4 com h = 5 min e h = 2,5 min
rk4_res = {}
for h, m in malhas:
    rk4_res[h] = rk4(f_res, a3, b3, T0, m)[:2]

t5, T_r5 = rk4_res[5]
t25, T_r25 = rk4_res[2.5]

linhas = []
for i in range(len(t5)):
    Tx = T_exata(t5[i])
    linhas.append([t5[i], Tx, T_r5[i], erro_rel(T_r5[i], Tx), T_r25[2 * i], erro_rel(T_r25[2 * i], Tx)])
print("d) RK4")
imprimir_tabela(["t (min)", "T exata", "RK4 h=5", "erro (%)", "RK4 h=2,5", "erro (%)"], linhas)

err5r = np.abs(T_r5 - T_exata(t5))
err25r = np.abs(T_r25 - T_exata(t25))
print(f"\nerro absoluto máximo: h = 5 -> {err5r.max():.4f} °C em t = {t5[err5r.argmax()]} min | h = 2,5 -> {err25r.max():.5f} °C em t = {t25[err25r.argmax()]} min")

# Resposta da letra d:
#
# RK4 em t = 40 min: h = 5 dá T ≈ 31,3242 °C e h = 2,5 dá T ≈ 31,3185 °C (exata 31,3181 °C). A tabela acima mostra os erros relativos pontuais: no máximo 0,027 % com h = 5 e 0,0014 % com h = 2,5.
#
# O erro absoluto máximo é de 0,0167 °C (h = 5, em t = 15 min) e 0,0009 °C (h = 2,5). Aqui o RK4 fica ligeiramente acima da exata (o erro tem o sinal contrário ao do Euler) e é pequeno o bastante pra ficar invisível num gráfico de temperatura.

# ---------------------------------------------------------------- letra e) Euler vs RK4 vs analítica em t = 40 min
Tx40 = T_exata(40)
print(f"e) T exata(40) = {Tx40:.6f} °C\n")

# (nome, h, T(40), avaliações de f). Euler gasta 1 f por passo, RK4 gasta 4
cmp40 = [("Euler", 5, T_e5[-1], 8), ("Euler", 2.5, T_e25[-1], 16), ("RK4", 5, T_r5[-1], 32), ("RK4", 2.5, T_r25[-1], 64)]
print(f"{'método':<8}{'h (min)':>9}{'T(40) (°C)':>14}{'erro abs (°C)':>16}{'erro rel (%)':>15}{'avaliações de f':>17}")
print("-" * 79)
for nome, hh, T40, nf in cmp40:
    print(f"{nome:<8}{hh:>9}{T40:>14.6f}{abs(T40 - Tx40):>16.6f}{erro_rel(T40, Tx40):>15.5f}{nf:>17}")

# ordem observada: o erro cai por quanto quando o h cai pela metade?
erro_ex3 = {nome: (erro_rel(T1_, Tx40), erro_rel(T2_, Tx40)) for nome, T1_, T2_ in (("Euler", T_e5[-1], T_e25[-1]), ("RK4", T_r5[-1], T_r25[-1]))}
print("\nmétodo | erro (h=5) | erro (h=2,5) | razão | ordem observada")
for nome, (e1, e2) in erro_ex3.items():
    print(f"{nome:<6} | {e1:10.5f} | {e2:12.6f} | {e1 / e2:5.1f} | {np.log2(e1 / e2):.2f}")

# custo: quanto o Euler precisaria diminuir o h pra igualar o erro do RK4 com h = 5? (erro do Euler ~ proporcional a h)
e_euler_25 = abs(T_e25[-1] - Tx40)
e_rk4_5 = abs(T_r5[-1] - Tx40)
h_eq = 2.5 * e_rk4_5 / e_euler_25
print(f"\npra Euler igualar o erro do RK4 (h = 5): h ~ {h_eq:.4f} min ~ {40 / h_eq:.0f} passos (contra 8 passos / 32 avaliações do RK4)")

# o erro relativo em T engana, pq T já parte de Ta = 25. Em termos do excesso de temperatura (T - Ta):
exc_x = Tx40 - Ta
exc_e = T_e5[-1] - Ta
print(f"\nexcesso T - Ta em t = 40: exato = {exc_x:.4f} | Euler (h = 5) = {exc_e:.4f} | erro = {erro_rel(exc_e, exc_x):.1f} %")

ts = np.linspace(a3, b3, 400)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

# curvas
ax1.plot(ts, T_exata(ts), "k-", label="exata")
ax1.plot(t5, T_e5, "o--", color="tab:red", label="Euler h = 5")
ax1.plot(t25, T_e25, ".--", color="tab:orange", label="Euler h = 2,5")
ax1.plot(t5, T_r5, "s", color="tab:blue", markerfacecolor="none", label="RK4 h = 5")
ax1.plot(t25, T_r25, "x", color="tab:green", label="RK4 h = 2,5")
ax1.axhline(Ta, color="gray", linestyle=":", label="Ta = 25 °C")
ax1.set_xlabel("t (min)")
ax1.set_ylabel("T (°C)")
ax1.set_title("Resfriamento: exata, Euler e RK4")
ax1.legend()
ax1.grid(True)

# erro absoluto (escala log, sem o t = 0 onde o erro é 0)
ax2.semilogy(t5[1:], err5[1:], "o-", color="tab:red", label="Euler h = 5")
ax2.semilogy(t25[1:], err25[1:], ".-", color="tab:orange", label="Euler h = 2,5")
ax2.semilogy(t5[1:], err5r[1:], "s-", color="tab:blue", markerfacecolor="none", label="RK4 h = 5")
ax2.semilogy(t25[1:], err25r[1:], "x-", color="tab:green", label="RK4 h = 2,5")
ax2.set_xlabel("t (min)")
ax2.set_ylabel("|T - T exata| (°C)")
ax2.set_title("Erro absoluto (escala log)")
ax2.legend()
ax2.grid(True, which="both")

plt.tight_layout()
plt.show()

# Resposta da letra e:
#
# comparação em t = 40 min (exata: T = 31,3181 °C):
#
# - Euler, h = 5: 27,6034 °C (erro de 3,715 °C, 11,86 %).
# - Euler, h = 2,5: 29,3629 °C (erro de 1,955 °C, 6,24 %).
# - RK4, h = 5: 31,3242 °C (erro de 0,00603 °C, 0,0193 %).
# - RK4, h = 2,5: 31,3185 °C (erro de 0,00032 °C, 0,00102 %).
#
# Discussão:
#
# - Com o mesmo h = 5, o RK4 é ~616 vezes mais preciso que o Euler. O RK4 com h = 5 ainda é ~324 vezes mais preciso que o Euler com metade do passo.
# - Ordem do método: quando o h cai pela metade, o erro do Euler cai por 1,90 (ordem observada 0,93, ou seja O(h)) e o do RK4 por 18,9 (ordem observada 4,24, perto do O(h⁴) previsto).
# - Custo: o RK4 avalia a f 4 vezes por passo (32 avaliações com h = 5, contra 16 do Euler com h = 2,5), ou seja, 2 vezes mais caro pra um erro 324 vezes menor. Pra o Euler igualar o erro do RK4 com h = 5, ele precisaria de h ≈ 0,008 min, cerca de 5 200 passos (~160 vezes mais avaliações do que os 32 do RK4). Mesmo sendo 4 vezes mais caro por passo, o RK4 é muito mais barato pra uma dada precisão.
# - Os 11,9 % de erro do Euler parecem pouco só pq a peça já está perto do ambiente (25 °C) em t = 40. Medido no excesso de temperatura T - Ta, o Euler com h = 5 dá 2,60 °C contra 6,32 °C reais, um erro de 58,8 %.
# - Gráficos: na esquerda, as curvas do Euler ficam abaixo da exata e a de h = 2,5 fica no meio entre a de h = 5 e a exata, enquanto os pontos do RK4 caem em cima da curva exata. Na direita (erro absoluto em escala log), o RK4 está de 2 a 4 ordens de grandeza abaixo do Euler, e a diferença entre h = 5 e h = 2,5 é muito maior no RK4 (os ~19 vezes acima) do que no Euler (~2 vezes).
