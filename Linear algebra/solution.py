"""Студенческий скелет. Условие и формулы — в main.pdf (исходник main.tex).

Заполните 11 функций; не изменяйте входные данные.
Размеры корректны, массивы конечны; особые случаи описаны в контрактах.
В определителе и методе Крамера используйте списки и арифметику.
В TF-IDF разрешён NumPy; numpy.linalg запрещён в решении. Раздел II выполняется вручную.
Готовые TF-IDF-векторизаторы запрещены.
"""
import math
import re
import numpy as np



# Часть 1. Определитель произвольного размера.
def determinant(matrix):
    """Квадратная непустая матрица n×n (список строк) -> float.

    Используйте исключение Гаусса с выбором максимального по модулю
    ведущего элемента в столбце. Вход не изменять. Нулевой pivot -> 0.
    Не использовать np.linalg, рекурсивный перебор перестановок или миноров.
    """
    n = len(matrix)
    m = [[float(i) for i in matrix[j]] for j in range(n)]
    maxx = -np.inf
    j = []
    sign = 1.0
    for s in range(n):
        p = s
        for row in range(s+1, n):
            if abs(m[row][s]) > abs(m[p][s]):
                p = row
        if abs(m[p][s]) < 1e-12:
            return 0.0
        if p != s:
            m[s], m[p] = m[p], m[s]
            sign = -sign
        for row in range(s+1, n):
            f = m[row][s] / m[s][s]
            for col in range(s, n):
                m[row][col] -= f * m[s][col]
    det = sign
    for i in range(n):
        det *= m[i][i]
    return det



# Часть 2. Решение СЛАУ методом Крамера.
def solve_cramer(matrix, rhs, tol=1e-10):
    """A(n,n), b(n) как списки -> список решения по правилу Крамера.

    При abs(det(A)) <= tol выбросить ValueError (нет единственного
    надёжно вычислимого решения по учебному критерию). tol >= 0.
    """

    if abs(determinant(matrix)) <= tol:
        raise ValueError
    n = len(matrix)
    m = [[float(i) for i in matrix[j]] for j in range(n)]
    sols = []
    det = determinant(m)
    for col in range(n):
        for row in range(n):
            m[row][col] = rhs[row]
        sols.append(determinant(m) / det)
        m = [[float(i) for i in matrix[j]] for j in range(n)]
    return list(sols)

# Задание 2А. Смена базиса; используйте списки и свой solve_cramer.
def change_coordinates(vector, basis):
    """x(n), P(n,n) как списки -> список c(n): P c = x.

    Столбцы P — векторы нового базиса в исходных координатах.
    Использовать solve_cramer с его стандартным tol и ValueError.
    Входы не изменять; обратную матрицу не вычислять.
    """
    return solve_cramer(basis, vector)

# Раздел III. TF-IDF и косинусный поиск.
def tokenize(text):
    """Строка -> список слов: casefold(), regex [a-z]+.

    Только английские буквы a-z; без стемминга и удаления стоп-слов.
    """
    t = text.casefold()
    t = re.findall(r'[a-z]+', t)
    return t

def build_vocabulary(documents):
    """Список строк -> dict {слово: индекс}, слова в sorted-порядке.

    Пустой список документов -> ValueError. Пустой словарь допустим.
    """
    if not documents:
        raise ValueError
    s = {}
    d = set()
    for i in documents:
        d.update(tokenize(i))

    return {word: idx for idx, word in enumerate(sorted(d))}

def term_frequency(tokens, vocabulary):
    """Список токенов, словарь -> ndarray(V,): count / len(tokens).

    В знаменателе ВСЕ токены, включая неизвестные. Пустой текст -> нули.
    """
    v_size = len(vocabulary)
    t_total = len(tokens)
    vector = np.zeros(v_size, dtype=float)
    if t_total == 0:
        return vector
    for i in tokens:
        if i in vocabulary:
            vector[vocabulary[i]] += 1
    return vector / t_total


def inverse_document_frequency(documents, vocabulary):
    """Строки, словарь -> ndarray(V,): ln((N+1)/(df+1)) + 1.

    df считает документы, а не вхождения. N > 0, иначе ValueError.
    """
    d_size = len(documents)
    tokenized_docs = [set(tokenize(doc)) for doc in documents]
    if d_size == 0:
        raise ValueError
    idf = np.zeros(len(vocabulary), dtype=float)
    for word, idx in vocabulary.items():
        df = sum(1 for doc_tokens in tokenized_docs if word in doc_tokens)
        idf[idx] = np.log((d_size + 1) / (df + 1)) + 1.0
    return idf


def tfidf_transform(documents, vocabulary, idf):
    """Строки -> ndarray(N,V), TF * IDF. Без L2-нормировки.

    Словарь и idf не переобучать. Пустой список -> массив (0,V).
    """
    if len(documents) == 0:
        return np.zeros((0, len(vocabulary)), dtype=float)
    idf_arr = np.asarray(idf, dtype=float)
    tf_matrix = np.array(
        [term_frequency(tokenize(doc), vocabulary) for doc in documents],
        dtype=float
    )
    return  tf_matrix * idf_arr
    

def tfidf_fit(documents):
    """Строки -> (vocabulary, idf, matrix); обучить словарь и IDF."""
    v = build_vocabulary(documents)
    idf = inverse_document_frequency(documents, v)
    matrix = tfidf_transform(documents, v, idf)
    return v, idf, matrix


def cosine_similarity(a, b):
    """Два ndarray(V,) -> float; для нулевого вектора вернуть 0.

    Это соглашение поиска, математически угол нулевого вектора не задан.
    """
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    # Евклидовы нормы без numpy.linalg (он запрещён условием).
    norm_a = np.sqrt(np.sum(a_arr * a_arr))
    norm_b = np.sqrt(np.sum(b_arr * b_arr))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.sum(a_arr * b_arr) / (norm_a * norm_b))



def rank_documents(query, matrix, vocabulary, idf, top_k=3):
    """Строка запроса -> [(индекс документа, float score), ...].

    Убывание cosine; при равенстве меньший индекс первым. top_k >= 0.
    Вернуть min(top_k, N) результатов, включая нулевые оценки.
    """
    n = len(matrix)
    if n == 0 or top_k == 0:
        return []
    q = tfidf_transform([query], vocabulary, idf)[0]
    scores = [
        (idx, float(cosine_similarity(q, matrix[idx])))
        for idx in range(n)
    ]

    return sorted(scores, key=lambda x: (-x[1], x[0]))[:min(top_k, n)]
