import re

import gensim
import scipy.sparse
import nltk
import numpy as np
from numpy import dot
from numpy.linalg import norm
from gensim.models import Word2Vec
from nltk import word_tokenize
import gensim.downloader


class Sentence2Vec:
    def __init__(self, model_file):
        self.load(model_file)

    def load(self, model_file):
        self.model_file = model_file
        if model_file == None:
            self.model = gensim.downloader.load('word2vec-google-news-300')
        else:
            self.model = Word2Vec.load(model_file)

    def get_vector(self, sentence):
        # convert to lowercase, ignore all special characters - keep only
        # alpha-numericals and spaces
        sentence = re.sub(r'[^A-Za-z0-9\s]', r'', str(sentence).lower())

        if self.model_file == None:
            vectors = [self.model[w] for w in word_tokenize(sentence)
                       if w in self.model]
        else:
            vectors = [self.model.wv[w] for w in word_tokenize(sentence)
                   if w in self.model.wv]

        v = np.zeros(self.model.vector_size)

        if (len(vectors) > 0):
            v = (np.array([sum(x) for x in zip(*vectors)])) / v.size

        return v

    def similarity(self, x, y):
        xv = self.get_vector(x)
        yv = self.get_vector(y)

        score = 0

        if xv.size > 0 and yv.size > 0:
            score = dot(xv, yv) / (norm(xv) * norm(yv))

        return score


class Label_Embedding:
    def __init__(self, model_file):
        self.model = Sentence2Vec(model_file)

    def label_Embedding(self, sentence_list):
        label_Embedding = np.empty((0, 300))
        for sentence in sentence_list:
            sen2vec = self.model.get_vector(sentence).reshape(1, -1)
            label_Embedding = np.concatenate((label_Embedding, sen2vec), axis=0)

        return label_Embedding



