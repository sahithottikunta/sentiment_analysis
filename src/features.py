import numpy as np
from sklearn.decomposition import TruncatedSVD


def get_vacab(corpus):
    all_words = []
    for review in corpus:
        for word in review:
            all_words.append(word)
    corpus_words = sorted(list(set(all_words)))
    return corpus_words


def compute_co_occurrence_matrix(corpus, vocabulary, window_size=4):
    vocab_size = len(vocabulary)
    word2index = {word: i for i, word in enumerate(vocabulary)}
    M = np.zeros((vocab_size, vocab_size))

    for review in corpus:
        for i, center_word in enumerate(review):
            start_index = max(0, i - window_size)
            end_index = min(len(review), i + window_size + 1)
            for j in range(start_index, end_index):
                if i == j:
                    continue
                context_word = review[j]
                center_word_idx = word2index[center_word]
                context_word_idx = word2index[context_word]
                M[center_word_idx, context_word_idx] += 1
    return M, word2index


def reduce_to_k_dim(M, k):
    n_iters = 10
    svd = TruncatedSVD(n_components=k, n_iter=n_iters, random_state=42)
    M_reduced = svd.fit_transform(M)
    return M_reduced


def load_embedding_model():
    import gensim.downloader as api
    wv_from_bin = api.load("glove-wiki-gigaword-200")
    print("Loaded vocab size %i" % len(list(wv_from_bin.index_to_key)))
    return wv_from_bin


def get_matrix_of_vectors(wv_from_bin, required_words):
    import random
    words = list(wv_from_bin.index_to_key)
    print("Shuffling words ...")
    random.seed(225)
    random.shuffle(words)
    words = words[:10000]

    print("Putting %i words into word2ind and matrix M..." % len(words))
    word2ind = {}
    M = []
    curInd = 0
    for w in words:
        try:
            M.append(wv_from_bin.get_vector(w))
            word2ind[w] = curInd
            curInd += 1
        except KeyError:
            continue

    for w in required_words:
        if w in words:
            continue
        try:
            M.append(wv_from_bin.get_vector(w))
            word2ind[w] = curInd
            curInd += 1
        except KeyError:
            continue

    M = np.stack(M)
    print("Done.")
    return M, word2ind


def get_review_embedding(review, M_embeddings, word2index):
    embedding_dim = M_embeddings.shape[1]
    word_vectors = []
    for word in review:
        if word in word2index:
            word_idx = word2index[word]
            word_vectors.append(M_embeddings[word_idx])
    if not word_vectors:
        return np.zeros(embedding_dim)
    review_embedding = np.mean(word_vectors, axis=0)
    return review_embedding
