import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# initialize
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    # 1. lowercase
    text = text.lower()

    # 2. remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # 3. remove punctuation & numbers
    text = re.sub(r"[^a-z\s]", "", text)

    # 4. tokenize
    tokens = word_tokenize(text)

    # 5. remove stopwords
    tokens = [word for word in tokens if word not in stop_words]

    # 6. lemmatization
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    # 7. join back
    return " ".join(tokens)