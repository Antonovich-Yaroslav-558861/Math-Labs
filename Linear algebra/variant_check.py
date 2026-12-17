from solution import *
import numpy as np
def scalar_error(num, exact):
    D = abs(num - exact)
    d = D / abs(exact) if exact != 0 else None
    return D, d
def array_error(num, exact):
    num = np.asarray(num, dtype=float)
    exact = np.asarray(exact, dtype=float)
    D = np.max(abs(num - exact))
    d = D / (np.max(np.abs(exact))) if np.max(exact) != 0 else None
    return D, d
def nevyazka(a, x, b):
    return np.asarray(a) @ np.asarray(x) - np.asarray(b), float(np.max(np.abs(np.asarray(a) @ np.asarray(x) - np.asarray(b))))

#раздел 1

print("======================================================= РАЗДЕЛ 1 =======================================================")
print("Determinant ", determinant([[0,5,1], [1,2,0], [2,1,6]]))
print("Cramer ", solve_cramer([[7,1,0], [1,8,1], [0,1,9]], [8,8,-8]))
print(array_error(solve_cramer([[7,1,0], [1,8,1], [0,1,9]], [8,8,-8]), [1.0, 1.0, -1.0]))
B5 = [[7, 1, 0], [1, 8, 1], [0, 1, 9]]
b5 = [8, 8, -8]
print("Невязка Крамера r:", nevyazka(B5, solve_cramer(B5, b5), b5))
P5 = [[1,5], [1,6]]
X5 = [14, 17]
print("Невязка базиса ", nevyazka(P5, change_coordinates(X5, P5), X5))
print()
#раздел 3

print("======================================================= РАЗДЕЛ 3 =======================================================")
docs5 = [
    "A matrix contains rows and columns.",
    "A vector contains coordinates of a point.",
    "Students compare matrix rows and vector coordinates.",
    "Students write columns of a small matrix.",
]
q5 = "matrix vector coordinates"
tdocs5 = [tokenize(i) for i in docs5]
tq5 = tokenize(q5)
print(tdocs5)
print(tq5)
vocab = build_vocabulary(docs5)
print("Словарь ",vocab, len(vocab))
tfdocs5 = np.array([term_frequency(i, vocab) for i in tdocs5])
tfq5 = np.array(term_frequency(tq5, vocab))
tf_docs_exact = np.array([
    [1/6, 1/6, 1/6, 0,   1/6, 0,   1/6, 0,   0,   1/6, 0,   0,   0,   0  ],
    [2/7, 0,   0,   0,   1/7, 1/7, 0,   1/7, 1/7, 0,   0,   0,   1/7, 0  ],
    [0,   1/7, 0,   1/7, 0,   1/7, 1/7, 0,   0,   1/7, 0,   1/7, 1/7, 0  ],
    [1/7, 0,   1/7, 0,   0,   0,   1/7, 1/7, 0,   0,   1/7, 1/7, 0,   1/7],
])
tf_q_exact = np.array([0, 0, 0, 0, 0, 1/3, 1/3, 0, 0, 0, 0, 0, 1/3, 0])

print("3.2 Ошибки TF документов (D, d):", array_error(tfdocs5, tf_docs_exact))
print("    Ошибки TF запроса (D, d):", array_error(tfq5, tf_q_exact))

idfn = inverse_document_frequency(docs5, vocab)
w3 = np.log(5/4) + 1.0
w2 = np.log(5/3) + 1.0
w1 = np.log(5/2) + 1.0
idf_exact = np.array([w3, w2, w2, w1, w2, w2, w3, w2, w1, w2, w1, w2, w2, w1])
print("3.3 IDF:", idfn)
print("    Ошибки IDF (D, d):", array_error(idfn, idf_exact))

vocab_fit, idf_fit, tfidf_docs = tfidf_fit(docs5)
tfidf_q = tfidf_transform([q5], vocab_fit, idf_fit)
print("3.4 Формы матриц:", tfidf_docs.shape, tfidf_q.shape)
print("    Ошибки матрицы TF-IDF:", array_error(tfidf_docs, tf_docs_exact * idf_exact))
print("    Ошибки вектора запроса:", array_error(tfidf_q[0], tf_q_exact * idf_exact))

a5 = np.array([2.0, 0.0, 1.0])
b5_vec = np.array([1.0, 0.0, 2.0])
cos_num = cosine_similarity(a5, b5_vec)
cos_exact = 4.0 / 5.0
print("3.5 cos(a, b):", cos_num, "| Абс. ошибка:", abs(cos_num - cos_exact), "| Отн. ошибка:", abs(cos_num - cos_exact) / cos_exact)
print("    cos(2a, b):", cosine_similarity(2 * a5, b5_vec))
print("    cos(0, b):", cosine_similarity(np.zeros_like(b5_vec), b5_vec))

scores_num = rank_documents(q5, tfidf_docs, vocab_fit, idf_fit, top_k=4)
print("3.6 Ранжирование (top_k=4):", scores_num)
# Точные оценки: A = ln(5/4)+1, B = ln(5/3)+1, C = ln(5/2)+1, Q = A^2 + 2B^2
A, B, C = w3, w2, w1
Q = A**2 + 2 * B**2
s_exact = np.array([
    A**2 / (np.sqrt(2) * Q),
    2 * B**2 / np.sqrt(Q * (4*A**2 + 4*B**2 + C**2)),
    np.sqrt(Q / (A**2 + 5*B**2 + C**2)),
    A**2 / np.sqrt(Q * (2*A**2 + 3*B**2 + 2*C**2)),
])
s_prog = np.array([dict(scores_num)[i] for i in range(4)])
print("    Аналитические оценки:", s_exact)
print("    Программные оценки:  ", s_prog)
print("    Ошибки оценок (D, d):", array_error(s_prog, s_exact))
order_exact = sorted(range(4), key=lambda i: (-s_exact[i], i))
print("    Порядок совпадает:", order_exact == [i for i, _ in scores_num], order_exact)
q5_double = "matrix vector coordinates matrix vector coordinates"
print("    Эксперимент 1 (повтор слов):", rank_documents(q5_double, tfidf_docs, vocab_fit, idf_fit, top_k=4))
print("    Эксперимент 2 (zzzzunknown):", rank_documents("zzzzunknown", tfidf_docs, vocab_fit, idf_fit, top_k=4))
docs5_dup = docs5 + [docs5[0]]
v_dup, idf_dup, mat_dup = tfidf_fit(docs5_dup)
print("    Эксперимент 3 (дубликат d1):", rank_documents(q5, mat_dup, v_dup, idf_dup, top_k=5))
