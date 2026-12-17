# Лабораторна робота №3. Векторні представлення слів (варіант 10)

Тестовий набір: розділ `supperlative` файлу `test_vocabulary.txt` (lang-uk/vecs), 1089 четвірок
(прикметник, найвищий ступінь, прикметник, найвищий ступінь), наприклад
`поганий найгірший великий найбільший`.
Модель: Word2Vec, 98 МБ (за варіантом).

Аналогія: `a : a_sup = b : ?`, шукаємо слово з найбільшою косинусною подібністю до `a_sup - a + b`
(слова a, a_sup, b з відповіді виключаються).

## Файли
- `lab3.py`: завантаження даних і моделі, `cosine_similarity`, `euclidean_distance`, `AnalogySolver`, `evaluate`, PCA
- `test_vocabulary.txt`: тестовий набір

## Запуск
```
pip install gensim numpy matplotlib
python lab3.py <файл_моделі.txt або .bz2> test_vocabulary.txt
```
Модель має бути в текстовому форматі word2vec. Результат PCA зберігається у `pca.png`.
