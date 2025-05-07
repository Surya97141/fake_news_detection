import pandas as pd
from sklearn.model_selection import train_test_split
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download necessary NLP resources
nltk.download('stopwords')
nltk.download('wordnet')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def load_and_preprocess():
    true_news = pd.read_csv('./data/True.csv').dropna(subset=['text'])
    fake_news = pd.read_csv('./data/Fake.csv').dropna(subset=['text'])

    # Add labels
    true_news['label'] = 1
    fake_news['label'] = 0

    # Remove duplicates
    true_news = true_news.drop_duplicates(subset=['text'])
    fake_news = fake_news.drop_duplicates(subset=['text'])

    # Ensure class balance
    min_size = min(len(true_news), len(fake_news))
    true_news = true_news.sample(min_size, random_state=42)
    fake_news = fake_news.sample(min_size, random_state=42)

    # Shuffle dataset to avoid order bias
    data = pd.concat([true_news, fake_news], axis=0).sample(frac=1, random_state=42).reset_index(drop=True)

    # Ensure 'text' column exists
    if 'text' not in data.columns:
        raise KeyError("Column 'text' not found in dataset")

    # Improved text cleaning with lemmatization
    def clean_text(text):
        text = re.sub(r'http\S+', '', text)  # Remove URLs
        text = re.sub(r'[^a-zA-Z\s]', '', text)  # Remove special characters & numbers
        text = text.lower()
        text = ' '.join([lemmatizer.lemmatize(word) for word in text.split() if word.isalpha() and word not in stop_words])
        return text

    data['text'] = data['text'].apply(clean_text)

    # Split the data using stratified sampling to maintain label distribution
    X = data['text']
    y = data['label']
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)