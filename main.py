import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# loading the dataset
data=pd.read_csv("Resume_dataset.csv")

# cleaning the dataset
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"\S+@\S+", "", text)   
    text = re.sub(r"\d+", "", text)       
    text = re.sub(r"[^a-z\s]", "", text)  
    text = re.sub(r"\s+", " ", text).strip()
    return text

data["cleaned_text"] = data["Resume_Text"].apply(clean_text)

# tokenization
def tokenize_text(text):
    return str(text).split()
data["tokens"] = data["cleaned_text"].apply(tokenize_text)

stop_words = set(stopwords.words("english"))
# stop words removal
def remove_stopwords(tokens):
    return [w for w in tokens if w not in stop_words]

data["tokens_after_stopwords"] = data["tokens"].apply(remove_stopwords)

# lemmatization
lemmatizer = WordNetLemmatizer()
def lemmatize_tokens(tokens):
    return [lemmatizer.lemmatize(word) for word in tokens]
data["lemmatize_tokens"] = data["tokens_after_stopwords"].apply(lemmatize_tokens)
data["final_text"] = data["lemmatize_tokens"].apply(lambda x: " ".join(x))

# vectorization
tfidf = TfidfVectorizer(
    max_features=3000,
    min_df=1,
    max_df=1.0,
    ngram_range=(1,2)
)

X = tfidf.fit_transform(data["final_text"])
y = data["Category"]

# splitting the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# training the model 
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# generating the classication report
print(f"Classification Report:\n{classification_report(y_test, y_pred)}")

# predict resume category function 
def predict_resume_category(text, model, vectorizer):
    # cleaning
    text = clean_text(text)
    # tokenization
    tokens = tokenize_text(text)
    # stopword removal
    tokens = remove_stopwords(tokens)
    # lemmatization
    tokens = lemmatize_tokens(tokens)
    final_text = " ".join(tokens)
    #TF-IDF transform
    text_vector = vectorizer.transform([final_text])
    #prediction
    prediction = model.predict(text_vector)[0]
    return prediction

# taking resume text from the user
sample_text=input("Enter the resume text:")
predicted_category = predict_resume_category(sample_text, model, tfidf)
print("Predicted category:",predicted_category)

print("\nTop important keywords per category:")
feature_names = tfidf.get_feature_names_out()
categories = model.classes_
for i, category in enumerate(categories):
    print(f"\n{category}:")
    
    top_indices = np.argsort(model.coef_[i])[-5:][::-1]
    
    for idx in top_indices:
        print(feature_names[idx])
        
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(7,6))
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")
plt.colorbar()

# category labels
plt.xticks(range(len(model.classes_)), model.classes_, rotation=45)
plt.yticks(range(len(model.classes_)), model.classes_)

# numbers inside boxes
for i in range(len(cm)):
    for j in range(len(cm)):
        plt.text(j, i, cm[i][j], ha="center", va="center")

plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()
