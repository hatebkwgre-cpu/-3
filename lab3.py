"""Лабораторна робота №3, варіант 10.
Векторні представлення слів української мови (Word2Vec, lang-uk), аналогії на
розділі «supperlative» файлу test_vocabulary.txt (прикметник -> найвищий ступінь).

Запуск:  python lab3.py <файл_моделі>  [test_vocabulary.txt]
Файл моделі: текстовий формат word2vec (.txt або .bz2).
"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gensim.models import KeyedVectors

SECTION = 'supperlative'          # саме так написано у файлі test_vocabulary.txt


# ---------- 1. Дані тестового набору ----------
def load_section(path, section=SECTION):
    """Повертає список четвірок (a, a_sup, b, b_sup) із заданого розділу."""
    quads, inside = [], False
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line.startswith(':'):
                inside = line[1:].strip() == section
                continue
            if inside and line:
                parts = line.split()
                if len(parts) == 4:
                    quads.append(tuple(parts))
    return quads


# ---------- 2. Векторні представлення ----------
def load_vectors(path):
    return KeyedVectors.load_word2vec_format(path, binary=False, unicode_errors='ignore')


# ---------- 3. Подібність і відстань ----------
def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def euclidean_distance(a, b):
    return float(np.linalg.norm(a - b))


# ---------- 4. Аналогія a : a_sup = b : ? ----------
class AnalogySolver:
    def __init__(self, kv):
        self.kv = kv
        self.words = kv.index_to_key
        self.matrix = kv.vectors / np.linalg.norm(kv.vectors, axis=1, keepdims=True)

    def predict(self, a, a_sup, b, topn=1):
        """Шукає слово b_sup: вектор a_sup - a + b, найближче за косинусною подібністю.
        Слова a, a_sup, b з відповіді виключаються."""
        kv = self.kv
        target = kv[a_sup] - kv[a] + kv[b]
        target = target / np.linalg.norm(target)
        sims = self.matrix @ target
        for w in (a, a_sup, b):
            sims[kv.key_to_index[w]] = -np.inf
        best = np.argsort(-sims)[:topn]
        return [(self.words[i], float(sims[i])) for i in best]


# ---------- 5. Точність ----------
def evaluate(solver, quads, topn=4):
    kv = solver.kv
    present = [q for q in quads if all(w in kv.key_to_index for w in q)]
    top1 = top_n = 0
    errors = []
    for a, a_sup, b, b_sup in present:
        preds = [w for w, _ in solver.predict(a, a_sup, b, topn=topn)]
        if preds[0] == b_sup:
            top1 += 1
        if b_sup in preds:
            top_n += 1
        else:
            errors.append((a, a_sup, b, b_sup, preds[0]))
    return {'total': len(quads), 'present': len(present),
            'top1': top1, 'topn': top_n, 'errors': errors}


# ---------- 6. PCA ----------
def pca_2d(X):
    Xc = X - X.mean(axis=0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:2].T, (S ** 2) / np.sum(S ** 2)


def plot_pca(kv, quads, out='pca.png', n_pairs=8):
    words, pairs = [], []
    for a, a_sup, b, b_sup in quads:
        if a in kv.key_to_index and a_sup in kv.key_to_index and a not in words:
            words += [a, a_sup]
            pairs.append((a, a_sup))
        if len(pairs) >= n_pairs:
            break
    X = np.array([kv[w] for w in words])
    P, var = pca_2d(X)
    pos = {w: P[i] for i, w in enumerate(words)}
    plt.figure(figsize=(9, 6))
    for a, a_sup in pairs:
        plt.annotate('', xy=pos[a_sup], xytext=pos[a], arrowprops=dict(arrowstyle='->', color='gray'))
        plt.scatter(*pos[a], color='tab:blue')
        plt.scatter(*pos[a_sup], color='tab:red')
        plt.text(*pos[a], a, fontsize=10)
        plt.text(*pos[a_sup], a_sup, fontsize=10)
    plt.title(f'PCA: прикметник (синій) → найвищий ступінь (червоний), пояснена дисперсія {var[0]+var[1]:.0%}')
    plt.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(out, dpi=140)
    return var[:2]


if __name__ == '__main__':
    model_path = sys.argv[1]
    vocab_path = sys.argv[2] if len(sys.argv) > 2 else 'test_vocabulary.txt'
    quads = load_section(vocab_path)
    print('Четвірок у розділі:', len(quads))
    kv = load_vectors(model_path)
    print('Слів у моделі:', len(kv.index_to_key), 'розмірність:', kv.vector_size)

    a, a_sup = quads[0][0], quads[0][1]
    if a in kv.key_to_index and a_sup in kv.key_to_index:
        print(f'cos({a}, {a_sup}) = {cosine_similarity(kv[a], kv[a_sup]):.4f}')
        print(f'dist({a}, {a_sup}) = {euclidean_distance(kv[a], kv[a_sup]):.4f}')

    solver = AnalogySolver(kv)
    q = next((q for q in quads if all(w in kv.key_to_index for w in q)), None)
    if q:
        print('Приклад:', q, '->', solver.predict(q[0], q[1], q[2], topn=4))

    r = evaluate(solver, quads)
    print(f"Знайдено у словнику моделі: {r['present']} з {r['total']}")
    print(f"Accuracy (top-1) серед присутніх: {r['top1'] / max(r['present'], 1):.4f}")
    print(f"Accuracy (top-4) серед присутніх: {r['topn'] / max(r['present'], 1):.4f}")
    print(f"Accuracy (top-1) серед усіх запитань: {r['top1'] / r['total']:.4f}")
    print('Приклади помилок (a, a_sup, b, очікувано, отримано):')
    for e in r['errors'][:10]:
        print(' ', e)
    print('Пояснена дисперсія PC1, PC2:', plot_pca(kv, quads))
